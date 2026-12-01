// k-tiled int4 tensor-core beamformer (compiled after bf.cu, whose helpers it uses; NVRTC).
//
// Same arithmetic as fused_bf32<true, FAVG> (bit-identical fp32 output), faster main loop:
//   * operands in a k-tiled layout, A (nchan, 2 pol, nstand / 32, T, 32 B) and W (nchan, 2 pol, nstand / 32,
//     wrows, 32 B): every 32-byte k-tile of a CTA's 128 rows is 4 KB contiguous (repack_s4_kt; weights are
//     converted once per update on the host);
//   * persistent CTAs (grid <= #SM) with one continuous cp.async pipeline over (tile, pol, k-tile): 2 stages of
//     2 k-tiles (half the barriers of one k-tile per stage); XOR-swizzled 32-B smem rows; separate C tiles.
// Output modes (template MODE bits):
//   0      : N = 32 power, fp32 (B, T / 32, nchan * 32 / FAVG), fftshifted
//   M_Q32  : N = 32, per-(beam, fine channel) normalise z = (x - mu) * isd, |z| > cc -> 0, q = rint(qs z) int8,
//            time-major (B, T / 32, nchan * 32); the per-value arithmetic of the core prep pass (rfi_norm_clip +
//            rfi_apply_q, with its fp16 roundings of x and z), so q is identical for identical statistics
//   M_N128 : N = 128 from the same beam voltages: the 4 warps along M hold 4 consecutive 32-sample frames (one
//            128-sample frame); warp k1 forms y[n] = sum_m (-i)^(m k1) x[32 m + n] (exact int32), twiddles by
//            W128^(n k1) and runs the same FFT32 -> bins 4 k2 + k1; output channel j <- bin (j + 64) % 128
//   M_Q128 : the N = 128 branch quantised like M_Q32 (own statistics)
//   M_NO32 : no N = 32 output
// flags[b] (flags128[b]) |= 1 when a channel with isd = 0 (dead) receives a value != mu in the N = 32 (128) branch:
// its statistics must be re-estimated.
#include <cuda_fp16.h>

enum { M_Q32 = 1, M_N128 = 2, M_Q128 = 4, M_NO32 = 8 };
constexpr int KT_ST = 2;                     // pipeline stages
constexpr int KT_KS = 2;                     // k-tiles per stage
constexpr int KT_PSTAGE = 256 * 32;          // 128 A rows + 128 W rows of 32 bytes
constexpr int KT_CW = 32 * 32;               // per-warp C tile: 32 samples x 32 beams (int2), swizzled
constexpr int KT_SMEM = KT_ST * KT_KS * KT_PSTAGE + 8 * KT_CW * 8;

__device__ __forceinline__ int kt_swz(int row, int ch) { return row * 32 + ((ch ^ ((row >> 2) & 1)) << 4); }
__device__ __forceinline__ int kt_cidx(int row, int col) { return row * 32 + (col ^ ((row & 7) << 2)); }
__device__ __forceinline__ void kt_bar(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }

__device__ __forceinline__ void kt_tile(int tile, int nMt, int nNt, int& c, int& m_t, int& n_t) {
    const int per = nMt * nNt;
    c = tile / per;
    const int r = tile - c * per;
    const int GM = 8;
    const int grp = r / (GM * nNt), q = r - grp * (GM * nNt);
    const int gm = min(GM, nMt - grp * GM);
    n_t = q / gm;
    m_t = grp * GM + q % gm;
}

__device__ __forceinline__ signed char kt_rfi_q(float x, float m, float is, float cc, float qs, bool& alive) {
    const float xf = __half2float(__float2half_rn(x));
    float z = __fmul_rn(__fsub_rn(xf, m), is);
    if (is == 0.f) { z = 0.f; if (xf != m) alive = true; }
    if (fabsf(z) > cc) z = 0.f;
    const float zh = __half2float(__float2half_rn(z));
    int qq = __float2int_rn(__fmul_rn(zh, qs));
    qq = max(-127, min(127, qq));
    return (signed char)qq;
}

template <int MODE, int FAVG>
__global__ void __launch_bounds__(256, 1)
bf_kt(const char* __restrict__ A, const char* __restrict__ W, int T, int Kb, int nchan, int Bc, float scale, float scale128,
      float* __restrict__ out, signed char* __restrict__ q, int Fo, long long ostride,
      float* __restrict__ out128, signed char* __restrict__ q128, int Fo128, long long ostride128,
      const float* __restrict__ mu, const float* __restrict__ isd, long long sstride,
      const float* __restrict__ mu128, const float* __restrict__ isd128, long long sstride128,
      unsigned* __restrict__ flags, unsigned* __restrict__ flags128, float cc, float qs) {
    constexpr int ST = KT_ST, KS = KT_KS, PSTAGE = KT_PSTAGE, CW_INT2 = KT_CW;
    extern __shared__ __align__(128) char smem[];
    char* pipe = smem;
    int2* Cbase = (int2*)(smem + ST * KS * PSTAGE);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp & 3, wn = warp >> 2;
    const int nMt = T / 128, nNt = Bc / 64;
    const long long wrows = 2LL * Bc;
    const int ntiles = nchan * nMt * nNt;
    const int nk = Kb / 32;
    const long long sAk = (long long)T * 32, sWk = wrows * 32;
    const int my_n = (int)blockIdx.x < ntiles ? (ntiles - 1 - (int)blockIdx.x) / (int)gridDim.x + 1 : 0;
    const int total = my_n * 2 * nk;

    // producer: each thread loads one 16-B chunk of A and one of W per k-tile
    const int lrow = tid >> 1, lch = tid & 1;
    const int soff = kt_swz(lrow, lch);
    int p_step = 0, p_kt = 0, p_p = 0, p_j = 0, p_slot = 0;
    const char* gA = nullptr;
    const char* gW = nullptr;
    auto set_ptr = [&](int j, int p) {
        int c, m_t, n_t;
        kt_tile((int)blockIdx.x + j * (int)gridDim.x, nMt, nNt, c, m_t, n_t);
        gA = A + ((long long)(c * 2 + p) * nk * T + m_t * 128 + lrow) * 32 + lch * 16;
        gW = W + ((long long)(c * 2 + p) * nk * wrows + n_t * 128 + lrow) * 32 + lch * 16;
    };
    auto produce = [&]() {
#pragma unroll
        for (int ks = 0; ks < KS; ks++) {
            if (p_step < total) {
                char* s = pipe + p_slot * PSTAGE;
                cp_async16(s + soff, gA + p_kt * sAk);
                cp_async16(s + 128 * 32 + soff, gW + p_kt * sWk);
                ++p_step;
                p_slot = (p_slot + 1 == ST * KS) ? 0 : p_slot + 1;
                if (++p_kt == nk) {
                    p_kt = 0;
                    if (++p_p == 2) { p_p = 0; ++p_j; }
                    if (p_step < total) set_ptr(p_j, p_p);
                }
            }
        }
        cp_commit();
    };
    if (total > 0) set_ptr(0, 0);

    // consumer
    int c_slot = 0, c_kt = 0, c_p = 0, c_j = 0;
    int tc = 0, tm = 0, tn = 0;
    if (total > 0) kt_tile((int)blockIdx.x, nMt, nNt, tc, tm, tn);
    int acc[2][8][4];
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 8; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) acc[i][j][e] = 0;
    float pw[32];
#pragma unroll
    for (int k = 0; k < 32; k++) pw[k] = 0.f;
    float pw4[(MODE & M_N128) ? 32 : 1];
#pragma unroll
    for (int k = 0; k < ((MODE & M_N128) ? 32 : 1); k++) pw4[k] = 0.f;
    int2* Cw = Cbase + warp * CW_INT2;
    const int g = lane >> 2, t4i = lane & 3;
    unsigned af[2][4], bfr[8][2];
    bool alive = false, alive128 = false;

#pragma unroll
    for (int s = 0; s < ST - 1; s++) produce();
    int ks_ctr = 0;
    for (int step = 0; step < total; step++) {
        if (ks_ctr == 0) {
            cp_wait<ST - 2>();
            __syncthreads();
            produce();
        }
        ks_ctr = (ks_ctr + 1 == KS) ? 0 : ks_ctr + 1;
        {
            const char* sA = pipe + c_slot * PSTAGE;
            const char* sB = sA + 128 * 32;
#pragma unroll
            for (int mi = 0; mi < 2; mi++) {
                const int row = wm * 32 + mi * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
                ldsm_x4(af[mi], sA + kt_swz(row, lane >> 4));
            }
#pragma unroll
            for (int nj = 0; nj < 4; nj++) {
                unsigned t4[4];
                const int nrow = wn * 64 + nj * 16 + (lane & 7) + 8 * (lane >> 4);
                ldsm_x4(t4, sB + kt_swz(nrow, (lane >> 3) & 1));
                bfr[2 * nj][0] = t4[0]; bfr[2 * nj][1] = t4[1]; bfr[2 * nj + 1][0] = t4[2]; bfr[2 * nj + 1][1] = t4[3];
            }
        }
#pragma unroll
        for (int mi = 0; mi < 2; mi++)
#pragma unroll
            for (int ni = 0; ni < 8; ni++) mma_i<true>(acc[mi][ni], af[mi], bfr[ni]);
        c_slot = (c_slot + 1 == ST * KS) ? 0 : c_slot + 1;
        if (++c_kt < nk) continue;
        c_kt = 0;
        // ---- per-pol epilogue (the next pol's first k-tiles are already in flight)
#pragma unroll
        for (int mi = 0; mi < 2; mi++)
#pragma unroll
            for (int ni = 0; ni < 8; ni++) {
                Cw[kt_cidx(mi * 16 + g, ni * 4 + t4i)] = make_int2(acc[mi][ni][0], acc[mi][ni][1]);
                Cw[kt_cidx(mi * 16 + g + 8, ni * 4 + t4i)] = make_int2(acc[mi][ni][2], acc[mi][ni][3]);
#pragma unroll
                for (int e = 0; e < 4; e++) acc[mi][ni][e] = 0;
            }
        if (MODE & M_N128) kt_bar(1 + wn, 128); else __syncwarp();
        if (!(MODE & M_NO32)) {
            float2 x[32];
#pragma unroll
            for (int n = 0; n < 32; n++) {
                const int2 v = Cw[kt_cidx(n, lane)];
                x[rev5(n)] = make_float2((float)v.x, (float)v.y);
            }
            fft32(x);
#pragma unroll
            for (int k = 0; k < 32; k++) pw[k] += x[k].x * x[k].x + x[k].y * x[k].y;
        }
        if (MODE & M_N128) {
            const int2* C0 = Cbase + (wn * 4) * CW_INT2;
            const int k1 = wm;
            float2 x[32];
#pragma unroll
            for (int n = 0; n < 32; n++) {
                const int id = kt_cidx(n, lane);
                const int2 v0 = C0[id], v1 = C0[CW_INT2 + id], v2 = C0[2 * CW_INT2 + id], v3 = C0[3 * CW_INT2 + id];
                int yr, yi;
                if (k1 == 0)      { yr = v0.x + v1.x + v2.x + v3.x; yi = v0.y + v1.y + v2.y + v3.y; }
                else if (k1 == 1) { yr = v0.x + v1.y - v2.x - v3.y; yi = v0.y - v1.x - v2.y + v3.x; }
                else if (k1 == 2) { yr = v0.x - v1.x + v2.x - v3.x; yi = v0.y - v1.y + v2.y - v3.y; }
                else              { yr = v0.x - v1.y - v2.x + v3.y; yi = v0.y + v1.x - v2.y - v3.x; }
                float2 y = make_float2((float)yr, (float)yi);
                if (n * k1) y = cmul(y, TW128[n * k1]);
                x[rev5(n)] = y;
            }
            fft32(x);
#pragma unroll
            for (int k = 0; k < 32; k++) pw4[k] += x[k].x * x[k].x + x[k].y * x[k].y;
        }
        if (++c_p < 2) continue;
        c_p = 0;
        // ---- tile output
        const int bl = tn * 64 + wn * 32 + lane;
        const long long bg = bl;
        if (!(MODE & M_NO32)) {
            constexpr int NF = 32 / FAVG;
            const float sc = scale / (float)(FAVG * 1);
            const int to = tm * 4 + wm;
            if (MODE & M_Q32) {
                const float* m_ = mu + bg * sstride + tc * 32;
                const float* i_ = isd + bg * sstride + tc * 32;
                unsigned wq[8];
#pragma unroll
                for (int j4 = 0; j4 < 8; j4++) {
                    const float4 m4 = __ldg((const float4*)(m_ + 4 * j4)), i4 = __ldg((const float4*)(i_ + 4 * j4));
                    const float mm[4] = {m4.x, m4.y, m4.z, m4.w}, ii[4] = {i4.x, i4.y, i4.z, i4.w};
                    unsigned w = 0;
#pragma unroll
                    for (int e = 0; e < 4; e++) {
                        const int j = 4 * j4 + e;
                        const float o = pw[(j + 16) & 31] * sc;
                        w |= ((unsigned)(unsigned char)kt_rfi_q(o, mm[e], ii[e], cc, qs, alive)) << (8 * e);
                    }
                    wq[j4] = w;
                }
                uint4* dst = (uint4*)(q + bg * ostride + (long long)to * Fo + tc * 32);
                dst[0] = make_uint4(wq[0], wq[1], wq[2], wq[3]);
                dst[1] = make_uint4(wq[4], wq[5], wq[6], wq[7]);
            } else {
                float o[NF];
#pragma unroll
                for (int j = 0; j < NF; j++) {
                    float s = 0.f;
#pragma unroll
                    for (int qq = 0; qq < FAVG; qq++) s += pw[((j * FAVG + qq) + 16) & 31];
                    o[j] = s * sc;
                }
                float* dst = out + bg * ostride + (long long)to * Fo + (long long)tc * NF;
#pragma unroll
                for (int j = 0; j < NF; j += 4) *(float4*)(dst + j) = make_float4(o[j], o[j + 1], o[j + 2], o[j + 3]);
            }
#pragma unroll
            for (int k = 0; k < 32; k++) pw[k] = 0.f;
        }
        if (MODE & M_N128) {   // transpose through this wn group's C tiles: stg[beam][129]
            kt_bar(1 + wn, 128);
            float* stg = (float*)(Cbase + (wn * 4) * CW_INT2);
#pragma unroll
            for (int k2 = 0; k2 < 32; k2++) stg[lane * 129 + ((4 * k2 + wm + 64) & 127)] = pw4[k2] * scale128;
#pragma unroll
            for (int k = 0; k < 32; k++) pw4[k] = 0.f;
            kt_bar(1 + wn, 128);
            for (int bb = wm * 8; bb < wm * 8 + 8; bb++) {
                const long long bgg = (long long)tn * 64 + wn * 32 + bb;
                const float* srow = stg + bb * 129;
                if (MODE & M_Q128) {
                    const float* m_ = mu128 + bgg * sstride128 + tc * 128;
                    const float* i_ = isd128 + bgg * sstride128 + tc * 128;
                    signed char* dst = q128 + bgg * ostride128 + (long long)tm * Fo128 + tc * 128;
#pragma unroll
                    for (int e = 0; e < 4; e++) {
                        const int j = lane + 32 * e;
                        dst[j] = kt_rfi_q(srow[j], __ldg(m_ + j), __ldg(i_ + j), cc, qs, alive128);
                    }
                    if (alive128) { atomicOr(flags128 + bgg, 1u); alive128 = false; }
                } else {
                    float* dst = out128 + bgg * ostride128 + (long long)tm * Fo128 + tc * 128;
#pragma unroll
                    for (int e = 0; e < 4; e++) dst[lane + 32 * e] = srow[lane + 32 * e];
                }
            }
            // the next writes to these C tiles come after >= nk k-steps, each behind __syncthreads
        }
        if ((MODE & M_Q32) && alive) { atomicOr(flags + bg, 1u); alive = false; }
        if (++c_j < my_n) kt_tile((int)blockIdx.x + c_j * (int)gridDim.x, nMt, nNt, tc, tm, tn);
    }
    cp_wait<0>();
}

// raw (T, nchan, nstand, 2) bytes -> k-tiled A (nchan, 2, nstand / 32, T, 32): one thread = 8 stands
extern "C" __global__ void repack_s4_kt(const uint4* __restrict__ raw, uint2* __restrict__ out, long long T, int nchan, int nq) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * nchan * nq) return;
    int qi = idx % nq; long long r = idx / nq; int c = r % nchan; long long s = r / nchan;
    uint4 v = __ldg(raw + idx);
    uint2 o0, o1;
    o0.x = __byte_perm(v.x, v.y, 0x6420); o1.x = __byte_perm(v.x, v.y, 0x7531);
    o0.y = __byte_perm(v.z, v.w, 0x6420); o1.y = __byte_perm(v.z, v.w, 0x7531);
    const int nk = nq / 4, kt = qi >> 2, w = qi & 3;
    out[((((long long)c * 2 + 0) * nk + kt) * T + s) * 4 + w] = o0;
    out[((((long long)c * 2 + 1) * nk + kt) * T + s) * 4 + w] = o1;
}
