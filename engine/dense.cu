#include "kernels.h"

namespace glimmer {
namespace {
struct Projection {
  Matrix weight;
  BF* out;
};
struct Bundle {
  Projection first, second, third, fourth;
};
// All projections in a launch share an input. Each warp writes to just
// one matrix. Keeping the two small KV projections with Q and the gate
// avoids launching nearly empty grids for every decoder layer.
template <int Count>
__device__ __forceinline__ Projection select(const Bundle& b, int& row) {
  if constexpr (Count == 1) return b.first;
  if (row < b.first.weight.rows) return b.first;
  row -= b.first.weight.rows;
  if constexpr (Count == 2) return b.second;
  if (row < b.second.weight.rows) return b.second;
  row -= b.second.weight.rows;
  if (row < b.third.weight.rows) return b.third;
  row -= b.third.weight.rows;
  return b.fourth;
}
// Decode is bandwidth-bound. One warp streams 256 codes at a time, carrying the
// nonintegral zero point all the way through the FP32 group accumulation.
template <int Count>
__global__ void decode(Bundle bundle, Activations a) {
  // Computing adjacent output rows together reuses each INT8 activation
  // load on the two narrow projections out of attention and the MLP.
  constexpr int R = Count == 1 ? 2 : 1;
  int lane = threadIdx.x % 32, row = (blockIdx.x * blockDim.x + threadIdx.x) / 32 * R;
  auto [w, out] = select<Count>(bundle, row);
  if (row >= w.rows) return;
  int groups = w.width / 256;
  float y[R] = {};
#pragma unroll 2
  for (int g = 0; g < groups; ++g) {
    int2 x = a.codes[g * 32 + lane];
    int tile = (row / 8 * groups + g) * 256 + (lane / 16) * 128 + (row % 8) * 16 + lane % 16;
#pragma unroll
    for (int i = 0; i < R; ++i) {
      unsigned pair = w.codes[tile + i * 16];
      int dot = __dp4a(int((pair >> 4) & 0x0f0f0f0f), x.y, __dp4a(int(pair & 0x0f0f0f0f), x.x, 0));
      dot = __reduce_add_sync(0xffffffff, dot);
      if (!lane) {
        int idx = (row + i) * groups + g;
        y[i] += (dot + float(w.offset[idx]) * a.sums[g]) * float(w.scale[idx]);
      }
    }
  }
  if (!lane)
    for (int i = 0; i < R; ++i) out[row + i] = y[i] * a.scale[0];
}

__device__ __forceinline__ void mma(int* c, unsigned a0, unsigned a1, int2 b) {
  int lo0 = a0 & 0x0f0f0f0f, lo1 = a1 & 0x0f0f0f0f;
  int hi0 = (a0 >> 4) & 0x0f0f0f0f, hi1 = (a1 >> 4) & 0x0f0f0f0f;
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
      : "r"(lo0), "r"(lo1), "r"(hi0), "r"(hi1), "r"(b.x), "r"(b.y));
}

// A signed byte equals 16 times its signed high nibble plus its
// unsigned low nibble. Two native INT4 passes avoid expanding the
// weights in short batches. All eight activation bits contribute.
__device__ __forceinline__ void mma4hi(int* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                       int2 b) {
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.s32.u4.s4.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b.x), "r"(b.y));
}
__device__ __forceinline__ void mma4lo(int* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                       int2 b) {
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.s32.u4.u4.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b.x), "r"(b.y));
}

// Keep two blocks of weights hot while processing successive token tiles.
// The wide MLP matrices are individually almost as large as the 4090's L2.
template <int Count, int N>
inline constexpr bool PairRows = Count == 1 && N >= 48;

// Adjacent lanes read consecutive 16-byte chunks. K is permuted in both
// operands within a 256-channel group. Group accumulation stays in order.
template <int Count, int M, int N, bool Full, bool Split, bool Large = false>
__global__ void prefill(Bundle bundle, Activations a, int n) {
  int lane = threadIdx.x % 32, r = lane / 4, c = lane % 4;
  int row, t;
  if constexpr (Large) {
    static_assert(Full && !Split && N == 64 && M == 32);
    // Keep a band of weights in L2 while sweeping the token dimension.
    int group = blockIdx.z * gridDim.x + blockIdx.x;
    row = (group * (blockDim.x / 32) + threadIdx.x / 32) * M;
    t = blockIdx.y * N;
  } else if constexpr (PairRows<Count, N>) {
    int rows = blockIdx.y * 2 + blockIdx.x % 2;
    int tokens = blockIdx.x / 2;
    row = (rows * (blockDim.x / 32) + threadIdx.x / 32) * M;
    t = tokens * N;
  } else {
    row = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * M;
    t = blockIdx.y * N;
  }
  auto [w, out] = select<Count>(bundle, row);
  if (row >= w.rows) return;
  const int groups = w.width / 256;
  float y[M / 16][N / 8][4] = {};
#pragma unroll 1
  for (int g = 0; g < groups; ++g) {
    int d[M / 16][N / 8][4] = {};
    if constexpr (Large) {
      // Every group dot lies in [-491520,491520]. Biasing the integer
      // accumulator into [2^23,2^24) makes its bits an exact FP32 integer
      // plus 3*2^22. Subtraction recovers the dot without a conversion.
#pragma unroll
      for (int i = 0; i < M / 16; ++i)
#pragma unroll
        for (int j = 0; j < N / 8; ++j)
#pragma unroll
          for (int k = 0; k < 4; ++k) d[i][j][k] = 0x4b400000;
    }

#pragma unroll
    for (int pass = 0; pass < (Split ? 2 : 1); ++pass) {
      if (pass) {
#pragma unroll
        for (int i = 0; i < M / 16; ++i)
#pragma unroll
          for (int j = 0; j < N / 8; ++j)
#pragma unroll
            for (int h = 0; h < 4; ++h) d[i][j][h] *= 16;
      }
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        uint4 code[M / 8];
#pragma unroll
        for (int i = 0; i < M / 8; ++i)
          code[i] = reinterpret_cast<const uint4*>(
              w.codes)[((row / 8 + i) * groups + g) * 64 + half * 32 + lane];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
#pragma unroll
          for (int j = 0; j < N / 8; ++j) {
            // A partially occupied tile can either repeat the last valid
            // token or zero-fill masked lanes. Both avoid reading padding.
            constexpr bool Mask = !Full && !Split && N != 48;
            int tok = t + j * 8 + r;
            int safe = Full || Mask ? tok : min(n - 1, tok);
            int chunk = (Full || Mask ? t / 8 + j : safe / 8) * groups + g;
            int column = Full || Mask ? lane : safe % 8 * 4 + c;
            int index = chunk * 128 + half * 64 + k * 32 + column;
            int4 v =
                Mask && tok >= n ? make_int4(0, 0, 0, 0) : reinterpret_cast<const int4*>(a.codes)[index];
            if constexpr (Split) {
#pragma unroll
              for (int i = 0; i < M / 16; ++i) {
                auto a0 = reinterpret_cast<uint2*>(&code[2 * i])[k];
                auto a1 = reinterpret_cast<uint2*>(&code[2 * i + 1])[k];
                if (!pass)
                  mma4hi(d[i][j], a0.x, a1.x, a0.y, a1.y, make_int2(v.x, v.y));
                else
                  mma4lo(d[i][j], a0.x, a1.x, a0.y, a1.y, make_int2(v.z, v.w));
              }
            } else {
#pragma unroll
              for (int h = 0; h < 2; ++h) {
#pragma unroll
                for (int i = 0; i < M / 16; ++i) {
                  auto p0 = reinterpret_cast<unsigned*>(&code[2 * i])[2 * k + h];
                  auto p1 = reinterpret_cast<unsigned*>(&code[2 * i + 1])[2 * k + h];
                  mma(d[i][j], p0, p1, reinterpret_cast<int2*>(&v)[h]);
                }
              }
            }
          }
        }
      }
    }
#pragma unroll
    for (int index = 0; index < M / 8; ++index) {
      int i = Large && Count == 4 ? M / 8 - 1 - index : index;
      int idx = (row + r + i * 8) * groups + g;
      float offset = w.offset[idx], scale = w.scale[idx];
#pragma unroll
      for (int j = 0; j < N / 8; ++j) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          int tok = t + j * 8 + 2 * c + h;
          int sx;
          if constexpr (Large) {
            int2 pair = reinterpret_cast<const int2*>(a.sums)[(g * n + t + j * 8 + 2 * c) / 2];
            sx = h ? pair.y : pair.x;
          } else
            sx = a.sums[g * n + (Full ? tok : min(n - 1, tok))];
          int item = (i & 1) * 2 + h;
          int acc = d[i / 2][j][item];
          float dot = Large ? __int_as_float(acc) - 12582912.f : float(acc);
          y[i / 2][j][item] += (dot + offset * sx) * scale;
        }
      }
    }
  }
#pragma unroll
  for (int j = 0; j < N / 8; ++j) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      int tok = t + j * 8 + 2 * c + h;
      if (Full || tok < n) {
        float s = a.scale[tok];
#pragma unroll
        for (int i = 0; i < M / 8; ++i)
          out[tok * w.rows + row + r + 8 * i] = y[i / 2][j][(i & 1) * 2 + h] * s;
      }
    }
  }
}

// The checkpoint is row-major. Convert eight rows at a time, in place,
// before any graph is captured. Offsets and scales retain their layout.
__global__ void tile_rows(uint4* data, int groups) {
  extern __shared__ uint4 tmp[];
  int size = groups * 64;
  auto* p = data + blockIdx.x * size;
  for (int i = threadIdx.x; i < size; i += blockDim.x) tmp[i] = p[i];
  __syncthreads();
  for (int i = threadIdx.x; i < size; i += blockDim.x) {
    int row = i / 4 % 8, chunk = i / 32;
    p[i] = tmp[row * groups * 8 + chunk * 4 + i % 4];
  }
}
// The DFlash feature projection spans five residual streams. Eight rows
// exceed per-block shared memory, so tile the largest matrix out of place.
__global__ void tile_features(uint4* out, const uint4* in, int groups) {
  int size = groups * 64;
  int base = blockIdx.x * size;
  for (int i = threadIdx.x; i < size; i += blockDim.x) {
    int row = i / 4 % 8, chunk = i / 32;
    out[base + i] = in[base + row * groups * 8 + chunk * 4 + i % 4];
  }
}

template <int M, int N, int Warps, bool Full, int Count, bool Split = false>
void launch(cudaStream_t s, Bundle b, int rows, Activations a, int n) {
  dim3 grid((rows + M * Warps - 1) / (M * Warps), (n + N - 1) / N);
  if constexpr (PairRows<Count, N>) grid = dim3(grid.y * 2, (grid.x + 1) / 2);
  prefill<Count, M, N, Full, Split><<<grid, Warps * 32, 0, s>>>(b, a, n);
}
template <int Count>
void project(cudaStream_t s, Bundle b, int rows, Activations a, int n) {
  if (n == 1) {
    constexpr int rows_per_block = Count == 1 ? 8 : 4;
    decode<Count><<<(rows + rows_per_block - 1) / rows_per_block, 128, 0, s>>>(b, a);
  } else if (Count == 1 && rows == Vocab && n > MaxVerify && n <= 96) {
    // A packed verification can score more rows than any one tree. Sweep
    // the token tiles together so the 202K-row head stays hot in L2.
    if (split_bytes(n))
      launch<16, 64, 4, false, Count, true>(s, b, rows, a, n);
    else
      launch<32, 48, 4, false, Count>(s, b, rows, a, n);
  } else if (split_bytes(n)) {
    // Short appended turns and packed trees often just cross 32 rows.
    // Two 24-token tiles avoid rereading a large fraction of each MLP.
    if (n > 32 && n <= 48) {
      if (Count == 1 && rows == FF)
        launch<32, 24, 4, false, Count, true>(s, b, rows, a, n);
      else if (b.first.weight.width == FF)
        launch<32, 16, 4, false, Count, true>(s, b, rows, a, n);
      else
        launch<16, 24, 4, false, Count, true>(s, b, rows, a, n);
      return;
    }
    if (n > 48 && Count == 1 && rows == FF)
      return launch<16, 48, 4, false, Count, true>(s, b, rows, a, n);
    // Short follow-ups and partial verification batches benefit from the
    // same pair of INT4 products. Repeat valid rows in the last tile and
    // discard their outputs, even when n is not a multiple of eight.
    if (n != 8 && n != 16 && n != 32) {
      if (n < 16 || (n <= 24 && b.first.weight.width == FF))
        launch<16, 8, 4, false, Count, true>(s, b, rows, a, n);
      else if (Count == 4)
        launch<16, 16, 4, false, Count, true>(s, b, rows, a, n);
      else if (n < 32 && b.first.weight.width == FF)
        launch<32, 16, 4, false, Count, true>(s, b, rows, a, n);
      else
        launch<16, 32, 4, false, Count, true>(s, b, rows, a, n);
      return;
    }
    // Keep the head in one pass even for the widest verification tree.
    // The smaller reductions need more independent warps to fill the GPU.
    if (n == 8 || (n == 16 && (b.first.weight.width == FF || Count == 4)))
      launch<16, 8, 4, true, Count, true>(s, b, rows, a, n);
    else if (n == 32 && Count == 1 && b.first.weight.width == Hidden)
      launch<16, 32, 4, true, Count, true>(s, b, rows, a, n);
    else if (n == 32 && b.first.weight.width == FF)
      launch<32, 16, 4, true, Count, true>(s, b, rows, a, n);
    else
      launch<16, 16, 4, true, Count, true>(s, b, rows, a, n);
  } else if (n <= 96 && n % 32 == 0) {
    if (Count == 1 && rows == FF)
      launch<64, 32, 8, true, Count>(s, b, rows, a, n);
    else
      launch<16, 32, 8, true, Count>(s, b, rows, a, n);
  } else if (n <= 96 && rows == FF) {
    launch<16, 48, 4, false, Count>(s, b, rows, a, n);
  } else if (n <= 96 || (rows == Hidden && (n <= 128 || (n > 256 && n <= 288)))) {
    launch<32, 32, 8, false, Count>(s, b, rows, a, n);
  } else if (rows == Hidden && n <= 192) {
    launch<32, 48, 8, false, Count>(s, b, rows, a, n);
  } else if (n % 64 == 0 &&
             ((Count == 1 && b.first.weight.width == FF && n >= 512) || (Count == 4 && n >= 1536))) {
    constexpr int band = Count == 4 ? 8 : 4;
    dim3 grid(band, n / 64, (rows + band * 256 - 1) / (band * 256));
    prefill<Count, 32, 64, true, false, true><<<grid, 256, 0, s>>>(b, a, n);
  } else if (n % 64 == 0 && Count == 1) {
    launch<32, 64, 4, true, Count>(s, b, rows, a, n);
  } else if ((n > 144 && n <= 168) || (Count == 1 && n > 192 && n <= 224) ||
             (rows == Hidden && n > 448 && n <= 504)) {
    // For short chats the final partial tile can add an entire wave
    // of blocks. Cover common lengths with three or four token tiles.
    launch<32, 56, 8, false, Count>(s, b, rows, a, n);
  } else if ((n > 168 && n <= 192) || (rows == Hidden && n > 224 && n <= 256)) {
    launch<32, 64, 8, false, Count>(s, b, rows, a, n);
  } else {
    // Four fused projections put more pressure on the register file.
    launch<32, 48, 8, false, Count>(s, b, rows, a, n);
  }
}
}  // namespace
void tile_matrix(cudaStream_t s, Matrix w) {
  check(w.width % 256 == 0 && w.rows % 32 == 0, "Unsupported projection matrix");
  const int bytes = 4 * w.width;
  auto ptr = reinterpret_cast<uint4*>(const_cast<unsigned*>(w.codes));
  if (w.width > FF) {
    Buffer<uint4> tmp(size_t(w.rows) * w.width / 32);
    tile_features<<<w.rows / 8, 256, 0, s>>>(tmp.get(), ptr, w.width / 256);
    GPU(cudaMemcpyAsync(ptr, tmp.get(), tmp.bytes(), cudaMemcpyDeviceToDevice, s));
    GPU(cudaStreamSynchronize(s));
    return;
  }
  if (bytes > 48 * 1024)
    GPU(cudaFuncSetAttribute(tile_rows, cudaFuncAttributeMaxDynamicSharedMemorySize, 4 * FF));
  tile_rows<<<w.rows / 8, 256, bytes, s>>>(ptr, w.width / 256);
  GPU(cudaGetLastError());
}

void linear(cudaStream_t s, Matrix w, Activations a, BF* out, int n) {
  project<1>(s, {{w, out}, {}, {}, {}}, w.rows, a, n);
}
void project_heads(cudaStream_t s, const DecoderLayer& l, Activations a, BF* q, BF* k, BF* v, BF* gate,
                   int n) {
  project<4>(s, {{l.query, q}, {l.gate, gate}, {l.key, k}, {l.value, v}}, 2 * Q + 2 * KV, a, n);
}
void project_cache(cudaStream_t s, const DecoderLayer& l, Activations a, BF* k, BF* v, int n) {
  project<2>(s, {{l.key, k}, {l.value, v}, {}, {}}, 2 * KV, a, n);
}
void project_mlp(cudaStream_t s, const DecoderLayer& l, Activations a, BF* up, BF* swish, int n) {
  if (n == 1)
    project<2>(s, {{l.up, up}, {l.swish, swish}, {}, {}}, 2 * FF, a, n);
  else {
    linear(s, l.up, a, up, n);
    linear(s, l.swish, a, swish, n);
  }
}
}  // namespace glimmer
