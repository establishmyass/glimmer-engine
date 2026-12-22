#include <cuda_fp16.h>
#include <cuda_runtime.h>

// One warp per output row. Activation codes are signed and weight codes are unsigned.
__global__ void packed_dot(const unsigned *w, const half *scale, const half *offset,
                           const int2 *x, float *y, int rows, int groups) {
    const int lane = threadIdx.x % 32;
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int token = blockIdx.y;
    if (row >= rows) return;
    float sum = 0;
    for (int g = 0; g < groups; ++g) {
        const int i = row * groups + g;
        const unsigned pair = w[i * 32 + lane];
        const int2 a = x[(token * groups + g) * 32 + lane];
        const unsigned lo = pair & 0x0f0f0f0f;
        const unsigned hi = (pair >> 4) & 0x0f0f0f0f;
        int w0 = __byte_perm(lo, hi, 0x5140);
        int w1 = __byte_perm(lo, hi, 0x7362);
        int dot = __dp4a(w1, a.y, __dp4a(w0, a.x, 0));
        int sx = __dp4a(0x01010101, a.y, __dp4a(0x01010101, a.x, 0));
        dot = __reduce_add_sync(0xffffffff, dot);
        sx = __reduce_add_sync(0xffffffff, sx);
        if (!lane) sum += (dot + __half2float(offset[i]) * sx) * __half2float(scale[i]);
    }
    if (!lane) y[token * rows + row] = sum;
}

extern "C" int project(const unsigned *w, const half *s, const half *o, const int2 *x,
                       float *y, int tokens, int rows, int width) {
    if (width % 256 || tokens <= 0 || rows <= 0) return cudaErrorInvalidValue;
    packed_dot<<<dim3((rows + 3) / 4, tokens), 128>>>(w, s, o, x, y, rows, width / 256);
    return cudaGetLastError();
}
