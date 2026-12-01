// lwagt prep-pass kernels: fast per-block RFI (robust normalise + clip, 64-sample block clip, zero-DM) and int8
// quantisation at decimations 1, 2, 4, ..., D (each level unit variance).
// rfi_rowstats: per-channel mean / std with one 3-sigma clipped refinement (std corrected by 0.98657).
// rfi_norm_clip: z = (x - mean) / std, |z| > cc -> 0, 64-sample block means |mean * 8| > cc -> block zeroed; column sums.
__device__ __forceinline__ float blk_sum(float v, float* sh) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    v = (threadIdx.x < (blockDim.x >> 5)) ? sh[threadIdx.x] : 0.f;
    if (w == 0) for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
    if (threadIdx.x == 0) sh[32] = v;
    __syncthreads();
    return sh[32];
}
extern "C" __global__ void rfi_rowstats(const __half* __restrict__ X, long long ldx, int L, float* __restrict__ mu_o, float* __restrict__ sd_o) {
    __shared__ float sh[33];
    const __half* x = X + (long long)blockIdx.x * ldx;
    const float r0 = __half2float(x[0]);
    float s1 = 0.f, s2 = 0.f;
    for (int k = threadIdx.x; k < L; k += blockDim.x) { const float v = __half2float(x[k]) - r0; s1 += v; s2 += v * v; }
    s1 = blk_sum(s1, sh); s2 = blk_sum(s2, sh);
    const float m1 = s1 / L;
    const float var1 = fmaxf(s2 / L - m1 * m1, 0.f);
    const float mu = r0 + m1, sd = sqrtf(var1) + 1e-12f;
    float n = 0.f, t1 = 0.f, t2 = 0.f;
    for (int k = threadIdx.x; k < L; k += blockDim.x) {
        const float xv = __half2float(x[k]);
        if (fabsf(xv - mu) < 3.f * sd) { const float v = xv - mu; n += 1.f; t1 += v; t2 += v * v; }
    }
    n = blk_sum(n, sh); t1 = blk_sum(t1, sh); t2 = blk_sum(t2, sh);
    n = fmaxf(n, 2.f);
    const float d = t1 / n;
    if (threadIdx.x == 0) { mu_o[blockIdx.x] = mu + d; sd_o[blockIdx.x] = sqrtf(fmaxf(t2 / n - d * d, 0.f)) / 0.98657f; }
}
extern "C" __global__ void rfi_norm_clip(__half* __restrict__ X, long long ldx, int L, int nchan, int RB,
        const float* __restrict__ mu, const float* __restrict__ sd, float cc, int nbB, float* __restrict__ colsum,
        unsigned long long* __restrict__ nclip) {
    __shared__ float bsum[8];
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int r0 = blockIdx.y * RB, r1 = min(nchan, r0 + RB);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    float cs = 0.f; unsigned int ncl = 0;
    for (int r = r0; r < r1; ++r) {
        const float m = mu[r], sdv = sd[r];
        const float sc = (sdv > 1e-6f) ? 1.f / (sdv + 1e-12f) : 0.f;
        float z = 0.f;
        if (c < L) {
            z = (__half2float(X[(long long)r * ldx + c]) - m) * sc;
            if (sdv <= 1e-6f) z = 0.f;
            if (fabsf(z) > cc) { z = 0.f; ++ncl; }
        }
        float v = z;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
        if (l == 0) bsum[w] = v;
        __syncthreads();
        const float bm = (bsum[w & ~1] + bsum[w | 1]) * (1.f / 64.f) * 8.f;
        __syncthreads();
        const int blk0 = blockIdx.x * 256 + (w >> 1) * 64;
        if (blk0 + 64 <= nbB && fabsf(bm) > cc) { z = 0.f; if ((l | ((w & 1) << 5)) == 0) ncl += 64; }
        if (c < L) { X[(long long)r * ldx + c] = __float2half_rn(z); cs += z; }
    }
    if (c < L) atomicAdd(colsum + c, cs);
    unsigned long long t = ncl;
    for (int o = 16; o > 0; o >>= 1) t += __shfl_down_sync(0xffffffff, t, o);
    if (l == 0 && t) atomicAdd(nclip, t);
}
// zero-DM subtraction + time mask, quantise to int8 at full resolution and at decimations 2..D (each unit variance):
// Q_d[r][t/d] = clamp(rint(qs * sum_{k<d} z[r][t+k] / sqrt(d)))
template<int D>
__global__ void rfi_apply_q(const __half* __restrict__ X, long long ldx, int L, const float* __restrict__ s0, const float* __restrict__ keep,
        float qs, i8* __restrict__ Q1, i8* __restrict__ Q2, i8* __restrict__ Q4, i8* __restrict__ Q8, i8* __restrict__ Q16) {
    const int r = blockIdx.y;
    const int c0 = (blockIdx.x * 256 + threadIdx.x) * D;
    if (c0 >= L) return;
    float z[D];
    const __half* x = X + (long long)r * ldx + c0;
    #pragma unroll
    for (int k = 0; k < D; ++k) z[k] = (c0 + k < L) ? (__half2float(x[k]) - s0[c0 + k]) * keep[c0 + k] : 0.f;
    auto q = [&](float v) -> i8 { return (i8)max(-127, min(127, __float2int_rn(v * qs))); };
    i8* q1 = Q1 + (long long)r * L + c0;
    #pragma unroll
    for (int k = 0; k < D; ++k) if (c0 + k < L) q1[k] = q(z[k]);
    int n = D, lev = 0;
    float sc = 0.70710678f;
    i8* outs[4] = {Q2, Q4, Q8, Q16};
    #pragma unroll
    for (int dd = 2; dd <= D; dd *= 2) {
        n >>= 1;
        #pragma unroll
        for (int k = 0; k < D / 2; ++k) if (k < n) z[k] = (z[2 * k] + z[2 * k + 1]) * sc;
        i8* qo = outs[lev] + (long long)r * (L / dd) + c0 / dd;
        #pragma unroll
        for (int k = 0; k < D / 2; ++k) if (k < n && (c0 / dd + k) < L / dd) qo[k] = q(z[k]);
        ++lev;
    }
}

