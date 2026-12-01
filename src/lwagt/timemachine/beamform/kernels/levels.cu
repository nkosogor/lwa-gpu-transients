// Finalisation of the beamformer's int8 epilogue into dedispersion levels (compiled after the core prep kernels,
// with the same options, so that 1 / sd rounds exactly as in rfi_norm_clip).
//
// q (B, TB, F) int8, time-major, q = rint(qs z) with z already normalised and clipped per value.
// lv_block   : 64-sample block clip (|sum q| > bthr, i.e. |block mean z| * 8 > cc, block zeroed in place), exact
//              integer zero-DM column sums, z-space moments of |q| < wthr per channel (next unit's statistics)
// lv_levels  : v = (q / qs - s0[t]) keep[t]; Q_1 = rint(qs v); Q_2d from pairwise (v0 + v1) / sqrt(2): the int8
//              levels (d = 1, 2, 4, 8, 16) of the core engine, channel-major with rows in descending frequency
// lv_stats   : mu, sd from the moments (3-sigma window, / 0.98657, Sheppard correction), EMA factor alpha; a channel
//              with fewer than nmin samples in the window flags its beam (flags |= 2)
// lv_isd     : isd = 1 / (sd + 1e-12) (0 for sd <= 1e-6), as rfi_norm_clip

extern "C" __global__ void __launch_bounds__(256) lv_block(signed char* __restrict__ q, long long qb, int TB, int F, int bthr,
                                                           int wthr, int* __restrict__ colsum, int* __restrict__ st_n,
                                                           int* __restrict__ st_s1, long long* __restrict__ st_s2,
                                                           unsigned* __restrict__ nblk) {
    __shared__ int cs[8][64];
    const int b = blockIdx.y;
    const int f0 = (blockIdx.x * 256 + threadIdx.x) * 4;
    const bool act = f0 < F;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    signed char* qq = q + (long long)b * qb + f0;
    int n[4] = {0, 0, 0, 0}, s1[4] = {0, 0, 0, 0};
    long long s2[4] = {0, 0, 0, 0};
    unsigned nbl = 0;
    for (int t0 = 0; t0 < TB; t0 += 64) {
        int v[64];
        int S[4] = {0, 0, 0, 0};
#pragma unroll
        for (int t = 0; t < 64; t++) {
            v[t] = act ? *(const int*)(qq + (long long)(t0 + t) * F) : 0;
#pragma unroll
            for (int e = 0; e < 4; e++) S[e] += (int)(signed char)(v[t] >> (8 * e));
        }
        unsigned keepm = 0xFFFFFFFFu, bad = 0;
#pragma unroll
        for (int e = 0; e < 4; e++)
            if (abs(S[e]) > bthr) { keepm &= ~(0xFFu << (8 * e)); bad |= 1u << e; }
        if (bad) {
            nbl += __popc(bad);
#pragma unroll
            for (int t = 0; t < 64; t++) { v[t] &= keepm; *(int*)(qq + (long long)(t0 + t) * F) = v[t]; }
        }
#pragma unroll
        for (int t = 0; t < 64; t++) {
            int cs_t = (int)(signed char)v[t] + (int)(signed char)(v[t] >> 8) + (int)(signed char)(v[t] >> 16) +
                       (int)(signed char)(v[t] >> 24);
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int x = (int)(signed char)(v[t] >> (8 * e));
                if (!((bad >> e) & 1) && abs(x) < wthr) { n[e] += 1; s1[e] += x; s2[e] += x * x; }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) cs_t += __shfl_xor_sync(0xffffffff, cs_t, o);
            if (lane == 0) cs[w][t] = cs_t;
        }
        __syncthreads();
        if (threadIdx.x < 64) {
            int sacc = 0;
#pragma unroll
            for (int k = 0; k < 8; k++) sacc += cs[k][threadIdx.x];
            atomicAdd(colsum + (long long)b * TB + t0 + threadIdx.x, sacc);
        }
        __syncthreads();
    }
    if (act) {
#pragma unroll
        for (int e = 0; e < 4; e++) {
            if (f0 + e >= F) break;
            const long long i = (long long)b * F + f0 + e;
            st_n[i] = n[e]; st_s1[i] = s1[e]; st_s2[i] = s2[e];
        }
    }
    if (nbl) atomicAdd(nblk, nbl);
}

// CTA: 32 channels x 128 samples (transposed through shared memory); thread: one channel, 16 consecutive samples
extern "C" __global__ void __launch_bounds__(256) lv_levels(const signed char* __restrict__ q, long long qb, int TB, int F,
                                                            const float* __restrict__ s0, const float* __restrict__ keep,
                                                            float qs, signed char* __restrict__ Q1, signed char* __restrict__ Q2,
                                                            signed char* __restrict__ Q4, signed char* __restrict__ Q8,
                                                            signed char* __restrict__ Q16) {
    __shared__ __align__(16) signed char sm[32][128 + 16];
    const int b = blockIdx.z, f0 = blockIdx.y * 32, t0 = blockIdx.x * 128;
    const signed char* qq = q + (long long)b * qb;
    {
        const int r = threadIdx.x >> 1, h = threadIdx.x & 1;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (t0 + r < TB && f0 + h * 16 < F) v = *(const uint4*)(qq + (long long)(t0 + r) * F + f0 + h * 16);
        const unsigned w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int e = 0; e < 16; e++) sm[h * 16 + e][r] = (signed char)(w[e >> 2] >> (8 * (e & 3)));
    }
    __syncthreads();
    const int ch = threadIdx.x >> 3, gi = threadIdx.x & 7;
    const int f = f0 + ch, tt = t0 + gi * 16;
    if (f >= F || tt >= TB) return;
    const uint4 rv = *(const uint4*)&sm[ch][gi * 16];
    const unsigned rw[4] = {rv.x, rv.y, rv.z, rv.w};
    const float iq = 1.f / qs;
    float z[16];
#pragma unroll
    for (int k = 0; k < 16; k++) {
        const long long t = (long long)b * TB + tt + k;
        z[k] = (__fmul_rn((float)(signed char)(rw[k >> 2] >> (8 * (k & 3))), iq) - s0[t]) * keep[t];
    }
    auto qz = [&](float v) -> unsigned {
        return (unsigned)(unsigned char)(signed char)max(-127, min(127, __float2int_rn(v * qs)));
    };
    const long long row = (long long)b * F + (F - 1 - f);
    {
        unsigned w[4];
#pragma unroll
        for (int k4 = 0; k4 < 4; k4++)
            w[k4] = qz(z[4 * k4]) | (qz(z[4 * k4 + 1]) << 8) | (qz(z[4 * k4 + 2]) << 16) | (qz(z[4 * k4 + 3]) << 24);
        *(uint4*)(Q1 + row * TB + tt) = make_uint4(w[0], w[1], w[2], w[3]);
    }
    const float sc = 0.70710678f;
#pragma unroll
    for (int k = 0; k < 8; k++) z[k] = (z[2 * k] + z[2 * k + 1]) * sc;
    {
        const unsigned w0 = qz(z[0]) | (qz(z[1]) << 8) | (qz(z[2]) << 16) | (qz(z[3]) << 24);
        const unsigned w1 = qz(z[4]) | (qz(z[5]) << 8) | (qz(z[6]) << 16) | (qz(z[7]) << 24);
        *(uint2*)(Q2 + row * (TB / 2) + tt / 2) = make_uint2(w0, w1);
    }
#pragma unroll
    for (int k = 0; k < 4; k++) z[k] = (z[2 * k] + z[2 * k + 1]) * sc;
    *(unsigned*)(Q4 + row * (TB / 4) + tt / 4) = qz(z[0]) | (qz(z[1]) << 8) | (qz(z[2]) << 16) | (qz(z[3]) << 24);
#pragma unroll
    for (int k = 0; k < 2; k++) z[k] = (z[2 * k] + z[2 * k + 1]) * sc;
    *(unsigned short*)(Q8 + row * (TB / 8) + tt / 8) = (unsigned short)(qz(z[0]) | (qz(z[1]) << 8));
    z[0] = (z[0] + z[1]) * sc;
    Q16[row * (TB / 16) + tt / 16] = (signed char)qz(z[0]);
}

extern "C" __global__ void lv_stats(const int* __restrict__ st_n, const int* __restrict__ st_s1, const long long* __restrict__ st_s2,
                                    float* __restrict__ mu, float* __restrict__ sd, float* __restrict__ isd, int B, int F,
                                    float qs, int nmin, unsigned* __restrict__ flags, float alpha) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)B * F) return;
    const float s_old = sd[i];
    if (!(s_old > 1e-6f)) return;   // dead channel: stays dead unless the epilogue flags it alive
    const int n = st_n[i];
    if (n < nmin) { atomicOr(flags + i / F, 2u); return; }
    const double m = (double)st_s1[i] / n / qs;
    double var = (double)st_s2[i] / n / ((double)qs * qs) - m * m - 1.0 / (12.0 * qs * qs);
    var = var > 0 ? var : 0;
    const float sdz = (float)(sqrt(var) / 0.98657);
    const float mnew = mu[i] + alpha * s_old * (float)m;
    const float snew = s_old * (1.f + alpha * (sdz - 1.f));
    mu[i] = mnew; sd[i] = snew;
    isd[i] = (snew > 1e-6f) ? 1.f / (snew + 1e-12f) : 0.f;
}

extern "C" __global__ void lv_isd(const float* __restrict__ sd, float* __restrict__ isd, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { const float s = sd[i]; isd[i] = (s > 1e-6f) ? 1.f / (s + 1e-12f) : 0.f; }
}
