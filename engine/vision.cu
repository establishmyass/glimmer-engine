#include <algorithm>

#include "tensor.cuh"
#include "vision.h"
namespace glimmer::vision {
namespace {
__global__ void patchify(const unsigned char* pixels, BF* dst, int w, int n) {
  int t = blockIdx.x;
  int x = (t % w) * Pixel, y = (t / w) * Pixel;
  for (int i = threadIdx.x; i < PatchWidth; i += blockDim.x) {
    int dy = (i / Pixel) % Pixel, dx = i % Pixel, channel = (i / (Pixel * Pixel)) % 3,
        frame = i / (3 * Pixel * Pixel);
    int p = frame * n * Pixel * Pixel + (y + dy) * w * Pixel + x + dx;
    dst[t * PatchWidth + i] = float(pixels[p * 3 + channel]) * (2.f / 255) - 1.f;
  }
}
// 1.5 samples the learned table in row-major (i,j) order. Out-of-range
// neighbors have zero weight, as in bilinear grid_sample with zero padding.
__global__ void add_position(BF* x, const BF* table, int w, int h) {
  int t = blockIdx.x;
  float u = (t % w + .5f) * 32.f / w - .5f, v = (t / w + .5f) * 32.f / h - .5f;
  int col = __float2int_rd(u), row = __float2int_rd(v);
  for (int i = threadIdx.x; i < Width; i += blockDim.x) {
    float value = 0;
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        int yy = row + j, xx = col + k;
        if (yy >= 0 && yy < 32 && xx >= 0 && xx < 32)
          value +=
              float(table[(yy * 32 + xx) * Width + i]) * ((1.f - fabsf(yy - v)) * (1.f - fabsf(xx - u)));
      }
    x[t * Width + i] = float(x[t * Width + i]) + bf(value);
  }
}
__global__ void layernorm(const BF* x, BF* dst, LayerNorm norm) {
  x += blockIdx.x * Width;
  dst += blockIdx.x * Width;
  float v[6], sum = 0;
#pragma unroll
  for (int j = 0; j < 6; ++j) {
    v[j] = x[threadIdx.x + 256 * j];
    sum += v[j];
  }
  float mean = block_reduce(sum) / Width;
  __syncthreads();
  float sq = 0;
#pragma unroll
  for (int j = 0; j < 6; ++j) {
    v[j] -= mean;
    sq += v[j] * v[j];
  }
  float inv = rsqrtf(block_reduce(sq) / Width + 1.e-5f);
#pragma unroll
  for (int j = 0; j < 6; ++j) {
    int i = threadIdx.x + 256 * j;
    dst[i] = (v[j] * inv) * float(norm.weight[i]) + float(norm.bias[i]);
  }
}
template <bool Q4>
__global__ void unpack(Affine w, BF* dst) {
  // One lane reads eight codes from one group and writes one aligned
  // 16-byte vector. All vision affine matrices have a multiple of 2048 entries.
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float scale = w.scale[i / 4], base = Q4 ? float(w.minimum[i / 4]) : 0.f;
  using Input = std::conditional_t<Q4, unsigned, uint2>;
  Input packed = Q4 ? reinterpret_cast<const Input*>(w.u4)[i] : reinterpret_cast<const Input*>(w.i8)[i];
  auto value = [&](int j) {
    if constexpr (Q4)
      return ((packed >> (4 * j)) & 15) * scale + base;
    else
      return reinterpret_cast<const signed char*>(&packed)[j] * scale;
  };
  uint4 result;
#pragma unroll
  for (int j = 0; j < 4; ++j)
    reinterpret_cast<unsigned*>(&result)[j] = pack_bf(value(2 * j), value(2 * j + 1));
  reinterpret_cast<uint4*>(dst)[i] = result;
}
enum Activation { Plain, Residual, Gelu };
// Each lane handles eight consecutive K elements. Use the same MMA order
// for the compact projection and the multi-warp path so all BF16 outputs,
// including residuals accumulated through 50 layers, stay reproducible.
template <int Tokens>
__device__ __forceinline__ void multiply(float (&d)[Tokens / 16][4][4], const uint4* a, const uint4* b) {
#pragma unroll
  for (int i = 0; i < Tokens / 16; ++i) {
    auto x = a[2 * i], y = a[2 * i + 1];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      mma16(d[i][j], x.x, y.x, x.y, y.y, b[j].x, b[j].y);
      mma16(d[i][j], x.z, y.z, x.w, y.w, b[j].z, b[j].w);
    }
  }
}
template <Activation Op, int Tokens>
__device__ __forceinline__ void save_linear(float (&d)[Tokens / 16][4][4], const BF* bias, BF* out,
                                            int first, int row, int n, int m) {
  int r = threadIdx.x % 32 / 4, c = threadIdx.x % 4;
#pragma unroll
  for (int i = 0; i < Tokens / 8; ++i) {
    int t = first + r + i * 8;
    if (t < n) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          int col = row + j * 8 + c * 2 + h, idx = t * m + col;
          float z = bf(d[i / 2][j][(i % 2) * 2 + h] + (bias ? float(bias[col]) : 0.f));
          if constexpr (Op == Residual) z += float(out[idx]);
          if constexpr (Op == Gelu) z = .5f * z * (1.f + erff(z * .70710678118f));
          out[idx] = z;
        }
      }
    }
  }
}
template <Activation Op>
__global__ void bf_linear(const BF* in, const BF* weights, const BF* bias, BF* out, int n, int m,
                          int width) {
  int lane = threadIdx.x % 32, r = lane / 4, c = lane % 4;
  int first = blockIdx.y * 32;
  int row = (blockIdx.x * 4 + threadIdx.x / 32) * 32;
  if (row >= m) return;
  float d[2][4][4] = {};
  for (int k = 0; k < width; k += 32) {
    int p = k + 8 * c;
    uint4 a[4], b[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int t = min(n - 1, first + r + i * 8);
      a[i] = p < width ? *reinterpret_cast<const uint4*>(in + t * width + p) : make_uint4(0, 0, 0, 0);
      b[i] = p < width ? *reinterpret_cast<const uint4*>(weights + (row + r + 8 * i) * width + p)
                       : make_uint4(0, 0, 0, 0);
    }
    multiply<32>(d, a, b);
  }
  save_linear<Op, 32>(d, bias, out, first, row, n, m);
}

__device__ __forceinline__ void copy_bf16(uint4* dst, const uint4* src) {
  unsigned address = __cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0],[%1],16;" ::"r"(address), "l"(src) : "memory");
}

// Eight warps share tiles of 128 channels and 64 or 128 patches. Pipeline
// successive K tiles through 48 KiB of shared memory while the tensor
// cores use the current tile. A partial last patch tile repeats a valid
// input, and save_linear discards those extra rows.
template <Activation Op, int Tokens>
__global__ void tiled_linear(const BF* in, const BF* weights, const BF* bias, BF* out, int n, int m,
                             int width) {
  constexpr int Rows = 128, Patches = 2 * Tokens, Vectors = (Rows + Patches) * 4;
  constexpr int Stages = 48 * 1024 / (Vectors * sizeof(uint4));
  static_assert(Stages == 3 || Stages == 4);
  int warp = threadIdx.x / 32, r = threadIdx.x % 32 / 4, c = threadIdx.x % 4;
  int first = blockIdx.y * Patches, row = blockIdx.x * Rows;
  int rt = (warp / 4) * Tokens, rm = (warp % 4) * 32;
  __shared__ uint4 stage[Stages][Vectors];
  auto fetch = [&](int idx) {
    auto dst = stage[idx % Stages];
    if (idx < width / 32) {
      int offset = idx * 4 + c;
#pragma unroll
      for (int j = 0; j < Patches / 64; ++j) {
        int v = threadIdx.x + j * 256;
        int src = min(n - 1, first + v / 4);
        copy_bf16(dst + v, reinterpret_cast<const uint4*>(in) + src * (width / 8) + offset);
      }
#pragma unroll
      for (int j = 0; j < Rows / 64; ++j) {
        int v = threadIdx.x + j * 256;
        copy_bf16(dst + Patches * 4 + v,
                  reinterpret_cast<const uint4*>(weights) + (row + v / 4) * (width / 8) + offset);
      }
    }
    // Commit even the empty groups at the end to drain the pipeline.
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
#pragma unroll
  for (int i = 0; i < Stages - 1; ++i) fetch(i);
  float d[Tokens / 16][4][4] = {};
#pragma unroll 1
  for (int k = 0; k < width / 32; ++k) {
    asm volatile("cp.async.wait_group %0;" ::"n"(Stages - 2) : "memory");
    __syncthreads();
    fetch(k + Stages - 1);
    const auto* src = stage[k % Stages];
    uint4 a[Tokens / 8], b[4];
#pragma unroll
    for (int i = 0; i < Tokens / 8; ++i) a[i] = src[(rt + 8 * i + r) * 4 + c];
#pragma unroll
    for (int i = 0; i < 4; ++i) b[i] = src[(Patches + rm + 8 * i + r) * 4 + c];
    multiply<Tokens>(d, a, b);
  }
  save_linear<Op, Tokens>(d, bias, out, first + rt, row + rm, n, m);
}

template <Activation Op = Plain>
void project(cudaStream_t s, const BF* x, const BF* w, BF* out, int n, int rows, int width,
             const BF* bias = nullptr) {
  if (n < 192 || width % 32 || rows % 128)
    bf_linear<Op>
        <<<dim3((rows + 127) / 128, (n + 31) / 32), 128, 0, s>>>(x, w, bias, out, n, rows, width);
  else if (n < 640)
    tiled_linear<Op, 32>
        <<<dim3(rows / 128, (n + 63) / 64), 256, 0, s>>>(x, w, bias, out, n, rows, width);
  else
    tiled_linear<Op, 64>
        <<<dim3(rows / 128, (n + 127) / 128), 256, 0, s>>>(x, w, bias, out, n, rows, width);
}
template <Activation Op = Plain>
void affine(cudaStream_t s, const BF* x, Affine w, BF* out, int n, BF* temp) {
  static_assert(Width * Width % 2048 == 0 && Width * Inner % 2048 == 0);
  if (w.u4)
    unpack<true><<<w.rows * w.width / 2048, 256, 0, s>>>(w, temp);
  else
    unpack<false><<<w.rows * w.width / 2048, 256, 0, s>>>(w, temp);
  project<Op>(s, x, temp, out, n, w.rows, w.width, w.bias);
}
// Both axes, all heads and all 50 blocks use the same rounded angles.
__global__ void angles(float2* table, int axis) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= axis * 24) return;
  float freq = (i / 24 + 1) * powf(10000.f, -float(i % 24) / 24.f);
  table[i] = make_float2(bf(cosf(freq)), bf(sinf(freq)));
}
__global__ void rotate(BF* q, BF* k, int w, const float2* table) {
  static_assert(HeadDim == 96 && Width == 16 * HeadDim);
  int t = blockIdx.x, lane = threadIdx.x % 12, head = threadIdx.x / 12;
  int axis = lane < 6 ? t % w : t / w;
  int index = axis * 24 + 4 * (lane % 6);
  float2 trig[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) trig[j] = table[index + j];
#pragma unroll
  for (int m = 0; m < 2; ++m) {
    auto* p = reinterpret_cast<uint2*>(m ? k : q) + (t * Width + head * HeadDim) / 4 + lane;
    uint2 lo = p[0], hi = p[12];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float a = reinterpret_cast<BF*>(&lo)[j], b = reinterpret_cast<BF*>(&hi)[j];
      reinterpret_cast<BF*>(&lo)[j] = a * trig[j].x - b * trig[j].y;
      reinterpret_cast<BF*>(&hi)[j] = b * trig[j].x + a * trig[j].y;
    }
    p[0] = lo;
    p[12] = hi;
  }
}

// Sparse layers tile the raster in 32x32 windows. No N*N mask or score
// allocation is needed for the dense layers or for ragged right/bottom edges.
struct WindowTile {
  int origin, width, image_width, count, first;
  __device__ __forceinline__ int index(int i) const {
    return origin + (i / width) * image_width + (i % width);
  }
};
constexpr int SpatialWarps = 4;
// A block of four warps reads the same keys and values for 64 queries.
// The first pass finds the normalizer. The second rounds each probability
// to BF16 before the product with V. Keeping this order matters after 50
// layers. Transpose values directly into registers with ldmatrix.
template <bool Dense>
__global__ void spatial_attention(const BF* q, const BF* k, const BF* v, BF* out,
                                  const WindowTile* tiles) {
  constexpr int W = SpatialWarps, Stages = 4;
  int warp = threadIdx.x / 32;
  auto area = tiles[blockIdx.x];
  int first = area.first + warp * 16;
  int r = threadIdx.x % 32 / 4, c = threadIdx.x % 4, base = blockIdx.y * HeadDim;
  uint4 query[2][3];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    int tok = area.index(min(area.count - 1, first + r + i * 8));
#pragma unroll
    for (int g = 0; g < 3; ++g)
      query[i][g] = *reinterpret_cast<const uint4*>(q + tok * Width + base + g * 32 + c * 8);
  }
  float peak[2] = {-1e30f, -1e30f}, mass[2] = {}, accum[12][4] = {};
  // The XOR permutes each group of four vectors to avoid bank conflicts.
  struct Stage {
    uint4 key[16][12], value[16][12];
  };
  __shared__ Stage stage[Stages];
  const int length = (area.count + 15) / 16;
  auto fetch = [&](int i, bool value) {
    Stage& dst = stage[i % Stages];
    if (i < length) {
#pragma unroll
      for (int j = 0; j < (16 * 12 + W * 32 - 1) / (W * 32); ++j) {
        int off = threadIdx.x + j * W * 32;
        if (off < 16 * 12) {
          int key = off / 12, d = off % 12;
          int index = min(i * 16 + key, area.count - 1);
          int t = Dense ? index : area.index(index);
          int col = t * Width + base + d * 8;
          copy_bf16(&dst.key[key][d], reinterpret_cast<const uint4*>(k + col));
          if (value)
            copy_bf16(&dst.value[key][d ^ ((key >> 1) & 3)], reinterpret_cast<const uint4*>(v + col));
        }
      }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
#pragma unroll
    for (int i = 0; i < Stages - 1; ++i) fetch(i, pass);
#pragma unroll 1
    for (int i = 0; i < length; ++i) {
      asm volatile("cp.async.wait_group %0;" ::"n"(Stages - 2) : "memory");
      __syncthreads();
      fetch(i + Stages - 1, pass);
      Stage& src = stage[i % Stages];
      int start = i * 16;
      float scores[2][4] = {};
#pragma unroll
      for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int g = 0; g < 3; ++g) {
          auto key = src.key[r + j * 8][g * 4 + c];
          auto a = query[0][g], b = query[1][g];
          mma16(scores[j], a.x, b.x, a.y, b.y, key.x, key.y);
          mma16(scores[j], a.z, b.z, a.w, b.w, key.z, key.w);
        }
      }
      unsigned p[2][2];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float best = peak[h];
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
          for (int u = 0; u < 2; ++u) {
            auto& z = scores[j][2 * h + u];
            z = (start + 8 * j + 2 * c + u < area.count) ? bf(bf(z) * .10206207261596575f) : -1e30f;
            if (pass == 0) best = fmaxf(best, z);
          }
        if (pass == 0) best = max4(best);
        float total = 0;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          float a = __expf(scores[j][2 * h] - best), b = __expf(scores[j][2 * h + 1] - best);
          if (pass == 0)
            total += a + b;
          else
            p[h][j] = pack_bf(a / mass[h], b / mass[h]);
        }
        if (pass == 0) {
          mass[h] = mass[h] * __expf(peak[h] - best) + sum4(total);
          peak[h] = best;
        }
      }
      if (pass == 0) continue;
#pragma unroll
      for (int g = 0; g < 6; ++g) {
        int t = threadIdx.x % 16, d = 2 * g + threadIdx.x % 32 / 16;
        unsigned ptr = __cvta_generic_to_shared(&src.value[t][d ^ ((t >> 1) & 3)]);
        unsigned u[4];
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                     : "=r"(u[0]), "=r"(u[1]), "=r"(u[2]), "=r"(u[3])
                     : "r"(ptr));
#pragma unroll
        for (int j = 0; j < 2; ++j)
          mma16(accum[2 * g + j], p[0][0], p[1][0], p[0][1], p[1][1], u[2 * j], u[2 * j + 1]);
      }
    }
    // The second pass starts writing stage zero again.
    if (pass == 0) __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    int offset = first + i * 8 + r;
    if (offset < area.count) {
      int tok = area.index(offset);
#pragma unroll
      for (int j = 0; j < 12; ++j)
#pragma unroll
        for (int h = 0; h < 2; ++h) out[tok * Width + base + j * 8 + 2 * c + h] = accum[j][2 * i + h];
    }
  }
}

template <int Pool>
__global__ void shuffle(const BF* x, BF* y, int w) {
  int token = blockIdx.x;
  int out_w = w / (2 * Pool);
  int x0 = token % out_w * 2 * Pool, y0 = token / out_w * 2 * Pool;
  for (int i = threadIdx.x; i < Width * 4; i += blockDim.x) {
    int col = x0 + (i % 2) * Pool, row = y0 + (i / 2 % 2) * Pool;
    float sum = 0;
#pragma unroll
    for (int v = 0; v < Pool; ++v)
#pragma unroll
      for (int u = 0; u < Pool; ++u) sum += float(x[((row + v) * w + col + u) * Width + i / 4]);
    y[token * Width * 4 + i] = sum / (Pool * Pool);
  }
}
__global__ void normalize(BF* features) {
  BF* x = features + blockIdx.x * Hidden;
  float sum = 0;
  for (int i = threadIdx.x; i < Hidden; i += blockDim.x) {
    float v = x[i];
    sum += v * v;
  }
  float inv = rsqrtf(block_reduce(sum) / Hidden + 1.e-5f);
  for (int i = threadIdx.x; i < Hidden; i += blockDim.x) x[i] = float(x[i]) * inv;
}
std::vector<WindowTile> make_tiles(int w, int h, int window) {
  std::vector<WindowTile> result;
  for (int y = 0; y < h; y += window)
    for (int x = 0; x < w; x += window) {
      int width = std::min(window, w - x);
      int length = width * std::min(window, h - y);
      for (int i = 0; i < length; i += 16 * SpatialWarps)
        result.push_back({y * w + x, width, w, length, i});
    }
  return result;
}
}  // namespace

void encode(cudaStream_t s, const Model& net, const Frames& frames, BF* features,
            const std::function<bool()>& cancel, const Trace& trace) {
  int cell = frames.video ? 56 : 28;
  check(frames.width > 0 && frames.height > 0 && frames.width % cell == 0 && frames.height % cell == 0 &&
            size_t(frames.width) * frames.height <= 4096 * 28 * 28,
        "Invalid vision frame size");
  int w = frames.width / Pixel, h = frames.height / Pixel, n = w * h, count = frames.count();
  size_t frame_bytes = frames.width * frames.height * 3;
  check(frames.first.size() == frame_bytes && frames.second.size() == frame_bytes, "Invalid RGB buffer");
  auto dense = make_tiles(w, h, std::max(w, h)), local = make_tiles(w, h, 32);
  Buffer<WindowTile> full(dense.size()), sparse(local.size());
  full.upload(dense.data(), dense.size(), s);
  sparse.upload(local.data(), local.size(), s);
  Buffer<unsigned char> pixels(frame_bytes * 2);
  pixels.upload(frames.first.data(), frame_bytes, s);
  GPU(cudaMemcpyAsync(pixels.get() + frame_bytes, frames.second.data(), frame_bytes,
                      cudaMemcpyHostToDevice, s));
  size_t size = n * Width;
  Buffer<BF> x(size), tmp(size), q(size), k(size), v(size), ff(n * Inner), work(Width * Inner);
  Buffer<float2> trig(std::max(w, h) * 24);
  angles<<<(trig.size() + 255) / 256, 256, 0, s>>>(trig.get(), std::max(w, h));
  patchify<<<n, 256, 0, s>>>(pixels.get(), tmp.get(), w, n);
  if (trace) trace(-5, tmp.get(), n * PatchWidth);
  project(s, tmp.get(), net.patch, x.get(), n, Width, PatchWidth);
  if (trace) trace(-4, x.get(), size);
  add_position<<<n, 256, 0, s>>>(x.get(), net.position, w, h);
  if (trace) trace(-3, x.get(), size);
  layernorm<<<n, 256, 0, s>>>(x.get(), x.get(), net.pre);
  if (trace) trace(-2, x.get(), size);
  for (int i = 0; i < Depth; ++i) {
    if (i % 4 == 0 && cancel) {
      GPU(cudaStreamSynchronize(s));
      if (cancel()) throw std::runtime_error("Vision encoding stopped");
    }
    const auto& b = net.layers[i];
    layernorm<<<n, 256, 0, s>>>(x.get(), tmp.get(), b.first);
    affine(s, tmp.get(), b.q, q.get(), n, work.get());
    affine(s, tmp.get(), b.k, k.get(), n, work.get());
    affine(s, tmp.get(), b.v, v.get(), n, work.get());
    rotate<<<n, 192, 0, s>>>(q.get(), k.get(), w, trig.get());
    constexpr int threads = 32 * SpatialWarps;
    if (i % 4 == 3 || i == Depth - 1 || (w <= 32 && h <= 32))
      spatial_attention<true>
          <<<dim3(full.size(), 16), threads, 0, s>>>(q.get(), k.get(), v.get(), tmp.get(), full.get());
    else
      spatial_attention<false><<<dim3(sparse.size(), 16), threads, 0, s>>>(q.get(), k.get(), v.get(),
                                                                           tmp.get(), sparse.get());
    affine<Residual>(s, tmp.get(), b.out, x.get(), n, work.get());
    layernorm<<<n, 256, 0, s>>>(x.get(), tmp.get(), b.second);
    affine<Gelu>(s, tmp.get(), b.fc1, ff.get(), n, work.get());
    affine<Residual>(s, ff.get(), b.fc2, x.get(), n, work.get());
    if (trace) trace(i, x.get(), size);
  }
  layernorm<<<n, 256, 0, s>>>(x.get(), tmp.get(), net.post);
  if (frames.video)
    shuffle<2><<<count, 256, 0, s>>>(tmp.get(), x.get(), w);
  else
    shuffle<1><<<count, 256, 0, s>>>(tmp.get(), x.get(), w);
  if (trace) trace(50, x.get(), count * 6144);
  project<Gelu>(s, x.get(), net.adapter1, tmp.get(), count, 4096, 6144);
  project<Gelu>(s, tmp.get(), net.adapter2, x.get(), count, 4096, 4096);
  project(s, x.get(), net.projection, features, count, Hidden, 4096);
  normalize<<<count, 512, 0, s>>>(features);
  GPU(cudaGetLastError());
  GPU(cudaStreamSynchronize(s));
}
}  // namespace glimmer::vision
