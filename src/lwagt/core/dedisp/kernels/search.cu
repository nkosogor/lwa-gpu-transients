// lwagt single-pulse search kernels: running-mean baseline, per-width robust boxcar statistics, best-width detection.
// Rows with rowdm < 0 are padding and skipped. BS[row][k] = sum of Y[row][k*BB .. min(To,(k+1)*BB)) is written by the
// stage-C shift-and-sum epilogue (WIN=2).
// BL[row][k] = running mean of Y over blocks [k-hb, k+hb] (clipped at the chunk edges), at block centres.
extern "C" __global__ void bline(const float* __restrict__ BS, int nb, int hb, int BB, int To, const int* __restrict__ rowdm, float* __restrict__ BL) {
    extern __shared__ float C[];
    const int row = blockIdx.x;
    if (rowdm[row] < 0) return;
    const float* bs = BS + (long long)row * nb;
    if (threadIdx.x == 0) {
        float s = 0.f; C[0] = 0.f;
        for (int k = 0; k < nb; ++k) { s += bs[k]; C[k + 1] = s; }
    }
    __syncthreads();
    for (int k = threadIdx.x; k < nb; k += blockDim.x) {
        const int a = max(0, k - hb), b = min(nb - 1, k + hb);
        const int na = a * BB, nbb = min(To, (b + 1) * BB);
        BL[(long long)row * nb + k] = (C[b + 1] - C[a]) / (float)(nbb - na);
    }
}
#define NTH 256
#define NWM 16   // max number of boxcar widths
#define PER 9    // consecutive samples per thread in the prefix build (256 * 9 >= TS + max width)
// Prefix sum P of (Y - baseline) over one tile of TS samples (+ lo_max before, hi_max after), built in registers
// (PER consecutive samples per thread, warp scans) and stored as NC copies shifted by one float each, so every boxcar
// edge P[q .. q+3] of 4 consecutive q is NC aligned vector loads. The baseline blocks of the tile are cached in smem.
template<int NC>
__device__ __forceinline__ void buildPc(const __half* __restrict__ y, const float* __restrict__ blg, int nb, int BB, int To,
                                        int tile0, int lo_max, int L, int Lp, float* P) {
    __shared__ float wsum[8];
    __shared__ float blc[48];
    const int kb0 = max(0, (int)floorf((tile0 - lo_max + 0.5f) / (float)BB - 0.5f));
    if (threadIdx.x < 48) blc[threadIdx.x] = blg[min(nb - 1, kb0 + (int)threadIdx.x)];
    __syncthreads();
    const float* bl = blc - kb0;
    const int k0 = PER * threadIdx.x;
    float v[PER];
    float s = 0.f;
    #pragma unroll
    for (int i = 0; i < PER; ++i) {
        const int k = k0 + i, li = tile0 - lo_max + k;
        float x = 0.f;
        if (k < L && li >= 0 && li < To) {
            float kf = (li + 0.5f) / (float)BB - 0.5f;
            int kk = (int)floorf(kf); float f = kf - (float)kk;
            if (kk < 0) { kk = 0; f = 0.f; }
            if (kk >= nb - 1) { kk = nb - 1; f = 0.f; }
            const float base = bl[kk] + (kk + 1 < nb ? f * (bl[kk + 1] - bl[kk]) : 0.f);
            x = __half2float(y[li]) - base;
        }
        s += x; v[i] = s;
    }
    const int ln = threadIdx.x & 31, wp = threadIdx.x >> 5;
    float w = s;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const float n_ = __shfl_up_sync(0xffffffff, w, o); if (ln >= o) w += n_; }
    if (ln == 31) wsum[wp] = w;
    __syncthreads();
    if (wp == 0) {
        float w_ = (ln < 8) ? wsum[ln] : 0.f;
        #pragma unroll
        for (int o = 1; o < 8; o <<= 1) { const float n_ = __shfl_up_sync(0xffffffff, w_, o); if (ln >= o) w_ += n_; }
        if (ln < 8) wsum[ln] = w_;
    }
    __syncthreads();
    const float add = (w - s) + (wp > 0 ? wsum[wp - 1] : 0.f);
    #pragma unroll
    for (int i = 0; i < PER; ++i) {
        const int e = k0 + i + 1;           // P index
        if (e <= L) {
            const float pv = v[i] + add;
            #pragma unroll
            for (int c = 0; c < NC; ++c) if (e - c >= 0 && e - c < Lp) P[c * Lp + e - c] = pv;
        }
    }
    if (threadIdx.x == 0) P[0] = 0.f;
    __syncthreads();
}
template<int NC> __device__ __forceinline__ float4 ldPc(const float* P, int Lp, int idx);
template<> __device__ __forceinline__ float4 ldPc<2>(const float* P, int Lp, int idx) {
    const int c = idx & 1; const float* q = P + c * Lp + (idx - c);
    const float2 a = *reinterpret_cast<const float2*>(q), b = *reinterpret_cast<const float2*>(q + 2);
    return make_float4(a.x, a.y, b.x, b.y);
}
// Detection: 4 consecutive samples per thread, best S/N over all widths (S/N = (box mean - mean_w) * istd_w with the
// per-width statistics from boxs2 + fin0/fin2); the slow path (argmax width, atomic append) only above threshold.
// Candidate record: (DM row index, level sample of the box centre at the top of the band, width index, S/N bits).
template<int NC>
__global__ void __launch_bounds__(256) bdet3(const __half* __restrict__ Y, long long ldy, const float* __restrict__ BL, int nb, int BB,
        int i0, int nvalid, int To, const int* __restrict__ widths, int nw, int lo_max, int hi_max, int TS, int nst,
        const float* __restrict__ part, float* __restrict__ mfo, float* __restrict__ iso, float thr,
        const int* __restrict__ rowdm, const int* __restrict__ rowsh, long long tg0,
        unsigned long long* counter, int4* __restrict__ cands, unsigned long long cap)
{
    extern __shared__ __align__(16) float smf[];
    const int row = blockIdx.y;
    const int dmi = rowdm[row];
    if (dmi < 0) return;
    const int tile0 = i0 + blockIdx.x * TS;
    const int n = min(TS, i0 + nvalid - tile0);
    if (n <= 0) return;
    const int Lp = ((TS + lo_max + hi_max + 1 + 3) & ~3) + 4;
    float* P = smf;
    __shared__ int ohi[NWM], olo[NWM];
    __shared__ float sc[NWM], sm_[NWM];
    if (threadIdx.x < nw) {
        const int k = threadIdx.x, w = widths[k];
        float mf, is;
        if (nst > 0) {
        const float* prow = part + (long long)row * 2 * nst * 3 * nw;
        double s1 = 0, s2 = 0, nn = 0;
        for (int t = 0; t < nst; ++t) { const float* p = prow + (long long)t * 3 * nw; s1 += p[3 * k]; s2 += p[3 * k + 1]; nn += p[3 * k + 2]; }
        const double m0 = s1 / nn;
        double c1 = 0, c2 = 0, cn = 0;
        for (int t = 0; t < nst; ++t) { const float* p = prow + (long long)(nst + t) * 3 * nw; c1 += p[3 * k]; c2 += p[3 * k + 1]; cn += p[3 * k + 2]; }
        const double nn2 = cn > 2.0 ? cn : 2.0;
        const double m = m0 + c1 / nn2; const double var = (c2 - c1 * c1 / nn2) / (nn2 - 1.0);
        mf = (float)m; is = (float)(0.98657 / sqrt(var > 1e-30 ? var : 1e-30));
        if (blockIdx.x == 0) { mfo[(long long)row * nw + k] = mf; iso[(long long)row * nw + k] = is; }
        } else { mf = mfo[(long long)row * nw + k]; is = iso[(long long)row * nw + k]; }
        ohi[k] = lo_max + w / 2 + 1; olo[k] = lo_max - (w - 1) / 2;
        sm_[k] = mf * is; sc[k] = is / (float)w;
    }
    buildPc<NC>(Y + (long long)row * ldy, BL + (long long)row * nb, nb, BB, To, tile0, lo_max, n + lo_max + hi_max, Lp, P);
    for (int q0 = 4 * threadIdx.x; q0 < n; q0 += 1024) {
        float b0 = -1e30f, b1 = -1e30f, b2 = -1e30f, b3 = -1e30f;
        #pragma unroll
        for (int wi = 0; wi < NWM; ++wi) {
            if (wi < nw) {
                const float4 h = ldPc<NC>(P, Lp, q0 + ohi[wi]), l = ldPc<NC>(P, Lp, q0 + olo[wi]);
                const float c = sc[wi], m = sm_[wi];
                b0 = fmaxf(b0, (h.x - l.x) * c - m); b1 = fmaxf(b1, (h.y - l.y) * c - m);
                b2 = fmaxf(b2, (h.z - l.z) * c - m); b3 = fmaxf(b3, (h.w - l.w) * c - m);
            }
        }
        const float bb[4] = {b0, b1, b2, b3};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int q = q0 + u;
            if (q < n && bb[u] > thr) {
                float best = -1e30f; int bw = 0;
                for (int wi = 0; wi < nw; ++wi) {
                    const float snr = (P[q + ohi[wi]] - P[q + olo[wi]]) * sc[wi] - sm_[wi];
                    if (snr > best) { best = snr; bw = wi; }
                }
                unsigned long long id = atomicAdd(counter, 1ULL);
                if (id < cap) cands[id] = make_int4(dmi, (int)(tg0 + tile0 + q - rowsh[row]), bw, __float_as_int(best));
            }
        }
    }
}
// boxs2: per-width boxcar statistics on every sstride-th tile: mode 0 plain sums (s, s^2, n), mode 2 sums of the
// values within thr robust sigma of the mode-0 mean (clipped pass); mode 3 (detection) is kept for reference only.
extern "C" __global__ void boxs2(const __half* __restrict__ Y, long long ldy, const float* __restrict__ BL, int nb, int BB,
        int i0, int nvalid, int To, const int* __restrict__ widths, int nw, int lo_max, int hi_max, int TS, int mode, int sstride,
        double* __restrict__ stats, const float* __restrict__ mean, const float* __restrict__ istd, float thr,
        const int* __restrict__ rowdm, const int* __restrict__ rowsh, long long tg0,
        unsigned long long* counter, int4* __restrict__ cands, unsigned long long cap)
{
    extern __shared__ float sm[];
    const int row = blockIdx.y;
    const int dmi = rowdm[row];
    if (dmi < 0) return;
    if (mode != 3 && (blockIdx.x % sstride) != 0) return;
    const int tile0 = i0 + blockIdx.x * TS;
    const int n = min(TS, i0 + nvalid - tile0);
    if (n <= 0) return;
    const int L = n + lo_max + hi_max;
    float* P = sm;
    double* red = (double*)(sm + ((TS + lo_max + hi_max + 2 + 1) & ~1));
    float* smean = (float*)(red + 3 * nw);
    float* sistd = smean + nw;
    const __half* y = Y + (long long)row * ldy;
    for (int k = threadIdx.x; k < 3 * nw; k += NTH) red[k] = 0.0;
    if (mode >= 1) for (int k = threadIdx.x; k < nw; k += NTH) { smean[k] = mean[(long long)row * nw + k]; sistd[k] = istd[(long long)row * nw + k]; }
    buildPc<1>(y, BL + (long long)row * nb, nb, BB, To, tile0, lo_max, L, 1 << 30, P);
    __syncthreads();
    if (mode == 3) {
        for (int k = threadIdx.x; k < nw; k += NTH) { const float is = sistd[k]; smean[k] = smean[k] * is; sistd[k] = is / (float)widths[k]; }
        __syncthreads();
        __shared__ int whi[64], wlo[64];
        for (int k = threadIdx.x; k < nw; k += NTH) { whi[k] = widths[k] / 2 + 1; wlo[k] = -((widths[k] - 1) / 2); }
        __syncthreads();
        for (int q = threadIdx.x; q < n; q += NTH) {
            float best = -1e30f; int bw = 0;
            const float* Pq = P + q + lo_max;
            for (int wi = 0; wi < nw; ++wi)
                best = fmaxf(best, (Pq[whi[wi]] - Pq[wlo[wi]]) * sistd[wi] - smean[wi]);
            if (best > thr) {
                best = -1e30f;
                for (int wi = 0; wi < nw; ++wi) {
                    const float snr = (Pq[whi[wi]] - Pq[wlo[wi]]) * sistd[wi] - smean[wi];
                    if (snr > best) { best = snr; bw = wi; }
                }
                unsigned long long id = atomicAdd(counter, 1ULL);
                if (id < cap) cands[id] = make_int4(dmi, (int)(tg0 + tile0 + q - rowsh[row]), bw, __float_as_int(best));
            }
        }
        return;
    }
    const int nph = max(1, NTH / nw);
    for (int job = threadIdx.x; job < nw * nph; job += NTH) {
        const int wi = job % nw, ph = job / nw;
        const int w = widths[wi];
        const int lo = (w - 1) / 2, hi = w / 2;
        const float invw = 1.f / (float)w;
        const float mu = (mode == 2) ? smean[wi] : 0.f, is = (mode == 2) ? sistd[wi] : 0.f;
        double d1 = 0.0, d2 = 0.0, d3 = 0.0;
        int q = ph;
        while (q < n) {
            float s1 = 0.f, s2 = 0.f, s3 = 0.f;
            for (int k = 0; k < 64 && q < n; ++k, q += nph) {
                const float bx = (P[q + lo_max + hi + 1] - P[q + lo_max - lo]) * invw;
                if (mode == 0) { s1 += bx; s2 += bx * bx; s3 += 1.f; }
                else { const float d = bx - mu; if (fabsf(d * is) < thr) { s1 += d; s2 += d * d; s3 += 1.f; } }
            }
            d1 += s1; d2 += s2; d3 += s3;
        }
        atomicAdd(&red[3 * wi], d1); atomicAdd(&red[3 * wi + 1], d2); atomicAdd(&red[3 * wi + 2], d3);
    }
    __syncthreads();
    for (int k = threadIdx.x; k < 3 * nw; k += NTH) atomicAdd(&stats[(long long)row * 3 * nw + k], red[k]);
}

