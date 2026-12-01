// Tensor-core beamformer kernels (compiled at run time with NVRTC).
//
// Input: packed TBF samples, (T, nchan, nstand, 2 pol) bytes, byte = (re << 4) | (im & 15), 4-bit two's complement.
// The twiddle tables TW32[16] (exp(-2 pi i m / 32)) and TW128[128] (exp(-2 pi i q / 128)) are prepended by the
// host code as __constant__ arrays.
//
// 1) unpack_i8   : raw -> A (nchan, 2 pol, T, nstand, 2 [re, im]) int8           (GEMM operand, K = 2 nstand bytes)
//    repack_s4   : raw -> A (nchan, 2 pol, T, nstand) bytes, still 4+4 bit       (int4 GEMM operand, K = nstand bytes)
// 2) fused_bf32  : per (coarse channel, pol): C (T, 2B) = A (T, K) x W^T on tensor cores (mma.sync s8 m16n8k32 or
//                  s4 m16n8k64), then per beam a 32-point FFT of each 32-sample frame, |.|^2, sum over pols,
//                  fftshift, frequency / time averaging -> out (B, Tout, nchan * 32 / favg) fp32.
//    fused_bf128 : the same with 128-point FFTs (one 128-sample frame per CTA; 4 threads per beam: radix-4 over
//                  four 32-point FFTs).
//    W: (nchan, 2 pol, wrows, Kb) bytes; row 2b -> Re(beam b), row 2b+1 -> Im(beam b).
//    CTA tile: 128 samples x 64 beams (128 GEMM columns), 8 warps (4 along M, 2 along N).

typedef signed char i8;
typedef unsigned char u8;
typedef unsigned int u32;

__device__ __forceinline__ float2 cmul(float2 a, float2 b) { return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }

template <int M>
__device__ __forceinline__ void fft_stage(float2* a) {
    constexpr int H = M / 2, STEP = 32 / M;
#pragma unroll
    for (int k0 = 0; k0 < 32; k0 += M) {
#pragma unroll
        for (int j = 0; j < H; j++) {
            float2 u = a[k0 + j];
            float2 v = (j == 0) ? a[k0 + j + H] : cmul(a[k0 + j + H], TW32[j * STEP]);
            a[k0 + j] = make_float2(u.x + v.x, u.y + v.y);
            a[k0 + j + H] = make_float2(u.x - v.x, u.y - v.y);
        }
    }
}
// in-place radix-2 DIT FFT of 32 points; input in bit-reversed order, output in natural order
__device__ __forceinline__ void fft32(float2* a) { fft_stage<2>(a); fft_stage<4>(a); fft_stage<8>(a); fft_stage<16>(a); fft_stage<32>(a); }
__device__ __forceinline__ int rev5(int n) { return ((n & 1) << 4) | ((n & 2) << 2) | (n & 4) | ((n & 8) >> 2) | ((n & 16) >> 4); }

// ------------------------------------------------------------------------------------------- unpack / repack
__device__ __forceinline__ u32 sx_pair(u32 b) {   // byte -> (re int8) | (im int8) << 8
    int re = ((int)(i8)(b & 0xF0)) >> 4;
    int im = ((int)(i8)((b << 4) & 0xF0)) >> 4;
    return (u32)(re & 0xFF) | ((u32)(im & 0xFF) << 8);
}

// one thread: 4 stands x 2 pols (8 bytes in) -> 2 x 8 bytes out
extern "C" __global__ void unpack_i8(const uint2* __restrict__ raw, uint2* __restrict__ out, long long T, int nchan, int nq) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * nchan * nq) return;
    int q = idx % nq; long long r = idx / nq; int c = r % nchan; long long s = r / nchan;
    uint2 v = raw[idx];   // bytes: s0p0 s0p1 s1p0 s1p1 | s2p0 s2p1 s3p0 s3p1
    u32 w0 = v.x, w1 = v.y;
    uint2 o0, o1;
    o0.x = sx_pair(w0 & 0xFF) | (sx_pair((w0 >> 16) & 0xFF) << 16);
    o1.x = sx_pair((w0 >> 8) & 0xFF) | (sx_pair((w0 >> 24) & 0xFF) << 16);
    o0.y = sx_pair(w1 & 0xFF) | (sx_pair((w1 >> 16) & 0xFF) << 16);
    o1.y = sx_pair((w1 >> 8) & 0xFF) | (sx_pair((w1 >> 24) & 0xFF) << 16);
    out[(((long long)c * 2 + 0) * T + s) * nq + q] = o0;
    out[(((long long)c * 2 + 1) * T + s) * nq + q] = o1;
}

// one thread: 8 stands (16 bytes in, 2 x 8 bytes out): even bytes = pol 0, odd bytes = pol 1
extern "C" __global__ void repack_s4(const uint4* __restrict__ raw, uint2* __restrict__ out, long long T, int nchan, int nq) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * nchan * nq) return;
    int q = idx % nq; long long r = idx / nq; int c = r % nchan; long long s = r / nchan;
    uint4 v = raw[idx];
    uint2 o0, o1;
    o0.x = __byte_perm(v.x, v.y, 0x6420); o1.x = __byte_perm(v.x, v.y, 0x7531);
    o0.y = __byte_perm(v.z, v.w, 0x6420); o1.y = __byte_perm(v.z, v.w, 0x7531);
    out[(((long long)c * 2 + 0) * T + s) * nq + q] = o0;
    out[(((long long)c * 2 + 1) * T + s) * nq + q] = o1;
}

// ------------------------------------------------------------------------------------------- tensor-core GEMM
__device__ __forceinline__ void cp_async16(void* s, const void* g) {
    unsigned sa = (unsigned)__cvta_generic_to_shared(s);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sa), "l"(g));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
__device__ __forceinline__ void ldsm_x4(unsigned* r, const void* p) {
    unsigned sa = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(sa));
}
template <bool S4>
__device__ __forceinline__ void mma_i(int* c, const unsigned* a, const unsigned* b) {
    if (S4)
        asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    else
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

constexpr int F_LDCB = 36;                       // int2 per row of the per-warp C tile (conflict-free store + read)
constexpr int F_CW_BYTES = 32 * F_LDCB * 8;      // 9216 bytes per warp
template <bool S4, int STAGES> struct FCfg {
    static constexpr int KT = S4 ? 32 : 64;      // k-tile (bytes)
    static constexpr int LDS = KT + 16;          // smem row stride (bytes): ldmatrix conflict-free
    static constexpr int STAGE = 256 * LDS;      // 128 A rows + 128 W rows
    static constexpr int PIPE = STAGES * STAGE;
    static constexpr int SMEM = (PIPE > 8 * F_CW_BYTES) ? PIPE : 8 * F_CW_BYTES;
};

// CTA -> (channel, M tile, N tile), grouped along M (GM tiles) for L2 reuse of both operands
__device__ __forceinline__ void cta_tile(int nMt, int nNt, int& c, int& m_t, int& n_t) {
    const int GM = 8;
    const int per = nMt * nNt;
    c = blockIdx.x / per;
    const int r = blockIdx.x % per;
    const int grp = r / (GM * nNt), q = r % (GM * nNt);
    const int gm = min(GM, nMt - grp * GM);
    n_t = q / gm;
    m_t = grp * GM + q % gm;
}

// mainloop of one (channel, pol, 128-sample M tile, 128-column N tile): the warp (wm, wn) accumulates its 32 x 64
// int32 tile in acc, then stores it to its C tile in shared memory: Cw[row (sample) * F_LDCB + beam] = (re, im).
template <bool S4, int STAGES>
__device__ __forceinline__ void gemm_tile_to_smem(const char* __restrict__ Ab, const char* __restrict__ Wb, int Kb, char* smem) {
    using Cfg = FCfg<S4, STAGES>;
    constexpr int KT = Cfg::KT, LDS = Cfg::LDS, CH = KT / 16;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp & 3, wn = warp >> 2;
    const int nk = Kb / KT;
    int acc[2][8][4];
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 8; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) acc[i][j][e] = 0;
    auto load_stage = [&](int s, int kt) {
        char* sA = smem + s * Cfg::STAGE; char* sB = sA + 128 * LDS;
        for (int id = tid; id < 128 * CH; id += 256) {
            const int row = id / CH, ch = id % CH;
            cp_async16(sA + row * LDS + ch * 16, Ab + (long long)row * Kb + kt * KT + ch * 16);
            cp_async16(sB + row * LDS + ch * 16, Wb + (long long)row * Kb + kt * KT + ch * 16);
        }
    };
#pragma unroll
    for (int s = 0; s < STAGES - 1; s++) { if (s < nk) load_stage(s, s); cp_commit(); }
    for (int kt = 0; kt < nk; kt++) {
        cp_wait<STAGES - 2>();
        __syncthreads();
        if (kt + STAGES - 1 < nk) load_stage((kt + STAGES - 1) % STAGES, kt + STAGES - 1);
        cp_commit();
        const char* sA = smem + (kt % STAGES) * Cfg::STAGE; const char* sB = sA + 128 * LDS;
#pragma unroll
        for (int ks = 0; ks < KT / 32; ks++) {
            unsigned a[2][4], b[8][2];
#pragma unroll
            for (int mi = 0; mi < 2; mi++) {
                const int row = wm * 32 + mi * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
                ldsm_x4(a[mi], sA + row * LDS + ks * 32 + 16 * (lane >> 4));
            }
#pragma unroll
            for (int nj = 0; nj < 4; nj++) {
                unsigned t4[4];
                const int nrow = wn * 64 + nj * 16 + (lane & 7) + 8 * (lane >> 4);
                ldsm_x4(t4, sB + nrow * LDS + ks * 32 + 16 * ((lane >> 3) & 1));
                b[2 * nj][0] = t4[0]; b[2 * nj][1] = t4[1]; b[2 * nj + 1][0] = t4[2]; b[2 * nj + 1][1] = t4[3];
            }
#pragma unroll
            for (int mi = 0; mi < 2; mi++)
#pragma unroll
                for (int ni = 0; ni < 8; ni++) mma_i<S4>(acc[mi][ni], a[mi], b[ni]);
        }
    }
    cp_wait<0>();
    __syncthreads();                                   // pipeline smem -> per-warp C tiles
    int2* Cw = (int2*)(smem + warp * F_CW_BYTES);
    const int g = lane >> 2, t4i = lane & 3;
#pragma unroll
    for (int mi = 0; mi < 2; mi++)
#pragma unroll
        for (int ni = 0; ni < 8; ni++) {
            Cw[(mi * 16 + g) * F_LDCB + ni * 4 + t4i] = make_int2(acc[mi][ni][0], acc[mi][ni][1]);
            Cw[(mi * 16 + g + 8) * F_LDCB + ni * 4 + t4i] = make_int2(acc[mi][ni][2], acc[mi][ni][3]);
        }
}

// ------------------------------------------------------------------------------------------- N = 32
template <bool S4, int FAVG, int STAGES>
__global__ void __launch_bounds__(256, 1)
fused_bf32(const char* __restrict__ A, const char* __restrict__ W, float* __restrict__ out,
           int T, int Kb, int Bc, long long wrows, int wcol0, int tavg, int mrep, float scale,
           int b0, int Fo, long long ostride, int to0) {
    constexpr int NF = 32 / FAVG;
    extern __shared__ __align__(16) char smem[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp & 3, wn = warp >> 2;
    int c, m_t, n_t;
    cta_tile(T / (128 * mrep), Bc / 64, c, m_t, n_t);
    float pw[32];
#pragma unroll
    for (int k = 0; k < 32; k++) pw[k] = 0.f;
    for (int ir = 0; ir < mrep; ir++) {
        const int m0 = (m_t * mrep + ir) * 128;
        for (int p = 0; p < 2; p++) {
            const char* Ab = A + ((long long)(c * 2 + p) * T + m0) * Kb;
            const char* Wb = W + ((long long)(c * 2 + p) * wrows + wcol0 + n_t * 128) * Kb;
            gemm_tile_to_smem<S4, STAGES>(Ab, Wb, Kb, smem);
            __syncwarp();
            const int2* Cw = (const int2*)(smem + warp * F_CW_BYTES);
            float2 x[32];
#pragma unroll
            for (int n = 0; n < 32; n++) {
                const int2 v = Cw[n * F_LDCB + lane];
                x[rev5(n)] = make_float2((float)v.x, (float)v.y);
            }
            fft32(x);
#pragma unroll
            for (int k = 0; k < 32; k++) pw[k] += x[k].x * x[k].x + x[k].y * x[k].y;
            __syncthreads();                           // before the next mainloop reuses smem
        }
    }
    float o[NF];
    const float sc = scale / (float)(FAVG * tavg);
#pragma unroll
    for (int j = 0; j < NF; j++) {
        float s = 0.f;
#pragma unroll
        for (int qq = 0; qq < FAVG; qq++) s += pw[((j * FAVG + qq) + 16) & 31];   // fftshift
        o[j] = s * sc;
    }
    const int bl = n_t * 64 + wn * 32 + lane;
    int to;
    if (tavg > 1) {                                    // reduce over the frames of this CTA (warps along M)
        const int tsub = tavg < 4 ? tavg : 4;
        float* red = (float*)smem;                     // [4][64][NF + 1]
#pragma unroll
        for (int j = 0; j < NF; j++) red[(wm * 64 + wn * 32 + lane) * (NF + 1) + j] = o[j];
        __syncthreads();
        if (wm % tsub) return;
        for (int w2 = 1; w2 < tsub; w2++)
#pragma unroll
            for (int j = 0; j < NF; j++) o[j] += red[((wm + w2) * 64 + wn * 32 + lane) * (NF + 1) + j];
        to = (tavg >= 4) ? m_t : (m_t * 4 + wm) / tavg;
    } else {
        to = m_t * 4 + wm;
    }
    float* dst = out + (long long)(b0 + bl) * ostride + (long long)(to0 + to) * Fo + (long long)c * NF;
#pragma unroll
    for (int j = 0; j < NF; j++) dst[j] = o[j];
}

// ------------------------------------------------------------------------------------------- N = 128
// Thread (r = wm, wn, lane) handles beam wn * 32 + lane. x[n], n = 4 m + r: Y_r = FFT32_m(x[4 m + r]);
// X[k1 + 32 k2] = sum_r W128^(r k1) W4^(r k2) Y_r[k1]. The thread owns k1 in [8 r, 8 r + 8), all k2.
template <bool S4, int FAVG, int STAGES>
__global__ void __launch_bounds__(256, 1)
fused_bf128(const char* __restrict__ A, const char* __restrict__ W, float* __restrict__ out,
            int T, int Kb, int Bc, long long wrows, int wcol0, int tavg, int mrep, float scale,
            int b0, int Fo, long long ostride, int to0) {
    constexpr int NQ = 8 / FAVG;                       // outputs per quarter band and thread
    extern __shared__ __align__(16) char smem[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp & 3, wn = warp >> 2;
    const int r = wm, beam = wn * 32 + lane;
    int c, m_t, n_t;
    cta_tile(T / (128 * mrep), Bc / 64, c, m_t, n_t);
    float pw[32];                                      // pw[i * 4 + k2] = power of bin (8 r + i) + 32 k2
#pragma unroll
    for (int k = 0; k < 32; k++) pw[k] = 0.f;
    float2* Z = (float2*)smem;                         // [64 beams][4 r][33 (32 k1 + pad)]
    for (int ir = 0; ir < mrep; ir++) {
        const int m0 = (m_t * mrep + ir) * 128;
        for (int p = 0; p < 2; p++) {
            const char* Ab = A + ((long long)(c * 2 + p) * T + m0) * Kb;
            const char* Wb = W + ((long long)(c * 2 + p) * wrows + wcol0 + n_t * 128) * Kb;
            gemm_tile_to_smem<S4, STAGES>(Ab, Wb, Kb, smem);
            __syncthreads();                           // all C tiles of the CTA are needed
            float2 x[32];
#pragma unroll
            for (int m = 0; m < 32; m++) {
                const int s = 4 * m + r;               // sample within the frame -> tile of warp (s / 32, wn)
                const int2* Cw = (const int2*)(smem + ((s >> 5) + 4 * wn) * F_CW_BYTES);
                const int2 v = Cw[(s & 31) * F_LDCB + lane];
                x[rev5(m)] = make_float2((float)v.x, (float)v.y);
            }
            fft32(x);
            __syncthreads();                           // C tiles consumed
#pragma unroll
            for (int k1 = 0; k1 < 32; k1++) Z[(beam * 4 + r) * 33 + k1] = cmul(x[k1], TW128[r * k1]);
            __syncthreads();
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const int k1 = 8 * r + i;
                const float2 z0 = Z[(beam * 4 + 0) * 33 + k1], z1 = Z[(beam * 4 + 1) * 33 + k1];
                const float2 z2 = Z[(beam * 4 + 2) * 33 + k1], z3 = Z[(beam * 4 + 3) * 33 + k1];
                const float2 a = make_float2(z0.x + z2.x, z0.y + z2.y), b = make_float2(z0.x - z2.x, z0.y - z2.y);
                const float2 cc = make_float2(z1.x + z3.x, z1.y + z3.y), d = make_float2(z1.x - z3.x, z1.y - z3.y);
                // k2 = 0: a + cc; 1: b - i d; 2: a - cc; 3: b + i d
                const float2 X0 = make_float2(a.x + cc.x, a.y + cc.y), X2 = make_float2(a.x - cc.x, a.y - cc.y);
                const float2 X1 = make_float2(b.x + d.y, b.y - d.x), X3 = make_float2(b.x - d.y, b.y + d.x);
                pw[i * 4 + 0] += X0.x * X0.x + X0.y * X0.y;
                pw[i * 4 + 1] += X1.x * X1.x + X1.y * X1.y;
                pw[i * 4 + 2] += X2.x * X2.x + X2.y * X2.y;
                pw[i * 4 + 3] += X3.x * X3.x + X3.y * X3.y;
            }
            __syncthreads();                           // before the next mainloop reuses smem
        }
    }
    const float sc = scale / (float)(FAVG * tavg);
    const int bl = n_t * 64 + beam;
    float* dst = out + (long long)(b0 + bl) * ostride + (long long)(to0 + m_t) * Fo + (long long)c * (128 / FAVG);
#pragma unroll
    for (int k2 = 0; k2 < 4; k2++) {
        const int q = (k2 + 2) & 3;                    // fftshift: bin k1 + 32 k2 -> k1 + 32 ((k2 + 2) mod 4)
#pragma unroll
        for (int jj = 0; jj < NQ; jj++) {
            float s = 0.f;
#pragma unroll
            for (int ii = 0; ii < FAVG; ii++) s += pw[(jj * FAVG + ii) * 4 + k2];
            dst[(32 * q + 8 * r) / FAVG + jj] = s * sc;
        }
    }
}
