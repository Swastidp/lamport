// Inputs are dyadic rationals, so reduction and GEMM spot checks can be exact.
extern "C" __global__ void fill(float *dst, unsigned size, unsigned seed) {
    unsigned p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < size) {
        unsigned z = p * 1664525u + seed * 1013904223u;
        z ^= z >> 13;
        z *= 747796405u;
        dst[p] = (float(int(z >> 28)) - 8.0f) * 0.0625f;
    }
}

__device__ float warp_sum(float value) {
    for (int offset = 16; offset; offset >>= 1)
        value += __shfl_down_sync(0xffffffffu, value, offset);
    return value;
}

// A warp reads four coalesced vectors per lane and writes one FP32 result.
extern "C" __global__ void read_only(const float4 *src, float *partials) {
    unsigned base = blockIdx.x * (blockDim.x * 4) + threadIdx.x;
    float accum = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float4 x = src[base + j * blockDim.x];
        accum += (x.x + x.y) + (x.z + x.w);
    }
    float sum = warp_sum(accum);
    if ((threadIdx.x & 31) == 0)
        partials[blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32] = sum;
}

// One block for one query head. K and V share heads within a GQA group.
// Shape is [batch, heads, positions, width] with one query per head.
template<int width>
__device__ void attend(const float *q, const float *k, const float *v, float *out,
                       int heads, int kv, int n, float *scores) {
    __shared__ float reduce[128];
    const int t = threadIdx.x, h = blockIdx.x;
    const int base = ((h / heads) * kv + (h % heads) / (heads / kv)) * n * width;
    const int lane = t % 32;
    for (int j = t / 32; j < n; j += 4) {
        float s = 0.0f;
        #pragma unroll
        for (int a = lane; a < width; a += 32)
            s = fmaf(q[h * width + a], k[base + j * width + a], s);
        const float dot = warp_sum(s);
        if (lane == 0) scores[j] = dot * rsqrtf(float(width));
    }
    __syncthreads();
    float largest = -1.0e30f;
    for (int j = t; j < n; j += 128) largest = fmaxf(largest, scores[j]);
    reduce[t] = largest;
    __syncthreads();
    for (int stride = 64; stride; stride /= 2) {
        if (t < stride) reduce[t] = fmaxf(reduce[t], reduce[t + stride]);
        __syncthreads();
    }
    largest = reduce[0];
    __syncthreads();
    float sum = 0;
    for (int j = t; j < n; j += 128) {
        scores[j] = expf(scores[j] - largest);
        sum += scores[j];
    }
    reduce[t] = sum;
    __syncthreads();
    for (int stride = 64; stride; stride /= 2) {
        if (t < stride) reduce[t] += reduce[t + stride];
        __syncthreads();
    }
    if (t < width) {
        float weighted = 0;
        for (int j = 0; j < n; ++j)
            weighted = fmaf(scores[j], v[base + j * width + t], weighted);
        out[h * width + t] = weighted / reduce[0];
    }
}

extern "C" __global__ void gqa128(const float *q, const float *k, const float *v,
                                 float *out, int heads, int kv, int n) {
    extern __shared__ float scores[];
    attend<128>(q, k, v, out, heads, kv, n, scores);
}

extern "C" __global__ void gqa64(const float *q, const float *k, const float *v,
                                float *out, int heads, int kv, int n) {
    extern __shared__ float scores[];
    attend<64>(q, k, v, out, heads, kv, n, scores);
}
