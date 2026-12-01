// lwagt RFI chain kernels (block statistics, normalisation + sample clip, down-sampled z grids, DM-0 sums,
// final apply, candidate sub-band sums). Templates are instantiated for float and __half data.
#include <cuda_fp16.h>
template<typename T> __device__ __forceinline__ float ldf(const T* p);
template<> __device__ __forceinline__ float ldf<float>(const float* p){ return *p; }
template<> __device__ __forceinline__ float ldf<__half>(const __half* p){ return __half2float(*p); }
template<typename T> __device__ __forceinline__ T cvt(float v);
template<> __device__ __forceinline__ float cvt<float>(float v){ return v; }
template<> __device__ __forceinline__ __half cvt<__half>(float v){ return __float2half_rn(v); }

__device__ __forceinline__ float warp_sum(float v){
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
    return v;
}
// all threads get the block total (blockDim.x == 256)
__device__ __forceinline__ float block_sum(float v, float* sh){
    v = warp_sum(v);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    float t = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; i++) t += sh[i];
    return t;
}

// ---- stage 0: per (row, block) count, mean and central moments 2..4 of the valid (!= zval) samples
template<typename T, int VPT>
__global__ void blockstats(const T* __restrict__ X, long long ld, int nt, int B, int nblk,
                           const float* __restrict__ zval, float* __restrict__ out)
{
    __shared__ float sh[8];
    const int b = blockIdx.x; const long long r = blockIdx.y;
    const T* row = X + r * ld;
    const float z = zval[r];
    float v[VPT]; bool ok[VPT];
    float s = 0.f, n = 0.f;
    #pragma unroll
    for (int k = 0; k < VPT; k++) {
        const int j = k * 256 + threadIdx.x, t = b * B + j;
        float x = 0.f; bool g = false;
        if (j < B && t < nt) { x = ldf<T>(row + t); g = (x != z); }
        v[k] = x; ok[k] = g;
        if (g) { s += x; n += 1.f; }
    }
    s = block_sum(s, sh); n = block_sum(n, sh);
    const float m = n > 0.f ? s / n : 0.f;
    float m2 = 0.f, m3 = 0.f, m4 = 0.f;
    #pragma unroll
    for (int k = 0; k < VPT; k++) if (ok[k]) { const float d = v[k] - m, d2 = d * d; m2 += d2; m3 += d2 * d; m4 += d2 * d2; }
    m2 = block_sum(m2, sh); m3 = block_sum(m3, sh); m4 = block_sum(m4, sh);
    if (threadIdx.x == 0) {
        float* o = out + (r * nblk + b) * 5;
        const float in = n > 0.f ? 1.f / n : 0.f;
        o[0] = n; o[1] = m; o[2] = m2 * in; o[3] = m3 * in; o[4] = m4 * in;
    }
}

// ---- stage 2: normalise with interpolated (base, 1/scale) tables, apply the (row, block) mask, clip samples
template<typename T>
__global__ void normalize(T* __restrict__ X, long long ld, int nt, int B, int nblk,
                          const float* __restrict__ zval, const float* __restrict__ base, const float* __restrict__ iscl,
                          const unsigned char* __restrict__ cbm, float clip_hi, float clip_lo,
                          unsigned long long* __restrict__ nclip)
{
    __shared__ float sh[8];
    const long long r = blockIdx.y;
    T* row = X + r * ld;
    const float z = zval[r];
    const float* bs = base + r * nblk; const float* is = iscl + r * nblk; const unsigned char* mk = cbm + r * nblk;
    float nc = 0.f;
    for (int t = blockIdx.x * 256 + threadIdx.x; t < nt; t += gridDim.x * 256) {
        const float x = ldf<T>(row + t);
        float y = 0.f;
        const int b = t / B;
        if (x != z && !mk[b]) {
            float tc = (t + 0.5f) / B - 0.5f; int b0 = (int)floorf(tc); float w = tc - b0;
            if (b0 < 0) { b0 = 0; w = 0.f; }
            int b1 = b0 + 1; if (b1 >= nblk) { b1 = nblk - 1; if (b0 > b1) b0 = b1; w = 0.f; }
            const float base_ = bs[b0] + w * (bs[b1] - bs[b0]);
            const float isc = is[b0] + w * (is[b1] - is[b0]);
            y = (x - base_) * isc;
            if (y > clip_hi || y < clip_lo) { y = 0.f; nc += 1.f; }
            else if (y == 0.f) y = 1e-6f;           // exact 0 is reserved for "flagged"
        }
        row[t] = cvt<T>(y);
    }
    nc = block_sum(nc, sh);
    if (threadIdx.x == 0 && nc > 0.f) atomicAdd(nclip, (unsigned long long)nc);
}

// ---- down-sampled z-score grid: Z[co, to] = sum(valid y) / sqrt(n_valid), N = n_valid
template<typename T>
__global__ void downsample(const T* __restrict__ X, long long ld, int nrows, int nt, int fc, int ft, int nto,
                           float* __restrict__ Z, float* __restrict__ N)
{
    const int to = blockIdx.x * blockDim.x + threadIdx.x, co = blockIdx.y;
    if (to >= nto) return;
    const int c0 = co * fc, c1 = min(nrows, c0 + fc), t0 = to * ft, t1 = min(nt, t0 + ft);
    float s = 0.f, n = 0.f;
    for (int c = c0; c < c1; c++) {
        const T* row = X + (long long)c * ld;
        for (int t = t0; t < t1; t++) { const float y = ldf<T>(row + t); if (y != 0.f) { s += y; n += 1.f; } }
    }
    Z[(long long)co * nto + to] = n > 0.f ? s * rsqrtf(n) : 0.f;
    N[(long long)co * nto + to] = n;
}

// ---- DM=0 series: S[t] = sum_c y, N[t] = count, skipping samples flagged in up to two coarse masks
template<typename T>
__global__ void colsum(const T* __restrict__ X, long long ld, int nrows, int nt, int rows_per,
                       const unsigned char* __restrict__ m1, int fc1, int ft1, int nto1,
                       const unsigned char* __restrict__ m2, int fc2, int ft2, int nto2,
                       float* __restrict__ S, float* __restrict__ N)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nt) return;
    const int c0 = blockIdx.y * rows_per, c1 = min(nrows, c0 + rows_per);
    const int j1 = t / ft1, j2 = t / ft2;
    float s = 0.f, n = 0.f;
    for (int c = c0; c < c1; c++) {
        const float y = ldf<T>(X + (long long)c * ld + t);
        if (y == 0.f) continue;
        if (fc1 > 0 && m1[(long long)(c / fc1) * nto1 + j1]) continue;
        if (fc2 > 0 && m2[(long long)(c / fc2) * nto2 + j2]) continue;
        s += y; n += 1.f;
    }
    atomicAdd(S + t, s); atomicAdd(N + t, n);
}

// ---- final apply: zero everything flagged, optional zero-DM subtraction, count flagged samples
template<typename T>
__global__ void apply(T* __restrict__ X, long long ld, int nrows, int nt,
                      const unsigned char* __restrict__ m1, int fc1, int ft1, int nto1,
                      const unsigned char* __restrict__ m2, int fc2, int ft2, int nto2,
                      const unsigned char* __restrict__ tm, int use_tm, const float* __restrict__ zdm, int use_zdm,
                      unsigned long long* __restrict__ nmask)
{
    __shared__ float sh[8];
    const long long c = blockIdx.y;
    T* row = X + c * ld;
    float nm = 0.f;
    for (int t = blockIdx.x * 256 + threadIdx.x; t < nt; t += gridDim.x * 256) {
        float y = ldf<T>(row + t);
        bool bad = (y == 0.f) || (use_tm && tm[t]) || (fc1 > 0 && m1[(c / fc1) * nto1 + t / ft1]) || (fc2 > 0 && m2[(c / fc2) * nto2 + t / ft2]);
        if (bad) { y = 0.f; nm += 1.f; }
        else if (use_zdm) { y -= zdm[t]; if (y == 0.f) y = 1e-6f; }
        row[t] = cvt<T>(y);
    }
    nm = block_sum(nm, sh);
    if (threadIdx.x == 0 && nm > 0.f) atomicAdd(nmask, (unsigned long long)nm);
}

// ---- candidate diagnostics: for candidate i, trial DM j and time offset k, per-subband boxcar sums
//      out[((i*nj + j)*nk + k)*nsb + sb] = sum_{c in sb} sum_{q<w_i} y[c, t_i - a + off_k + d_{c,j} + q]
template<typename T>
__global__ void candsum(const T* __restrict__ X, long long ld, int nrows, int L,
                        const int* __restrict__ tcol, const int* __restrict__ wid, const int* __restrict__ delay /*(ncand*nj, nrows)*/,
                        const int* __restrict__ offs, int nj, int nk, const int* __restrict__ sbid, int nsb,
                        float* __restrict__ out)
{
    extern __shared__ float acc[];
    const int i = blockIdx.x, j = blockIdx.y, k = blockIdx.z;
    for (int s = threadIdx.x; s < nsb; s += blockDim.x) acc[s] = 0.f;
    __syncthreads();
    const int w = wid[i];
    const int base = tcol[i] + offs[k];
    const int* dl = delay + ((long long)i * nj + j) * nrows;
    for (int c = threadIdx.x; c < nrows; c += blockDim.x) {
        const int t0 = base + dl[c];
        float s = 0.f;
        for (int q = 0; q < w; q++) {
            const int t = t0 + q;
            if (t >= 0 && t < L) s += ldf<T>(X + (long long)c * ld + t);
        }
        atomicAdd(&acc[sbid[c]], s);
    }
    __syncthreads();
    for (int s = threadIdx.x; s < nsb; s += blockDim.x)
        out[(((long long)i * nj + j) * nk + k) * nsb + s] = acc[s];
}
