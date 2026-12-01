// lwagt dedispersion kernels: generic batched, segmented shift-and-sum used by all three stages.
//
//   Y[b][g][s][t] = oscale * sum_{r in [seg[s], seg[s+1])} X[b][r][col(t + off[b][r][g])],   t < nt_out, g < ngb[b]
//   RING=1: col(u) = (ring0 + u) mod ringL (ring buffer of input columns), else col(u) = u (zero for u >= xlen)
// grid (ceil(ngmax/NG), ceil(nt_out/TT), nbatch*nseg), 256 threads, TT = 256*SPT output samples per CTA.
// Per staged input row, the span [t0 + min_off, t0 + TT + maxspread] is put in shared memory as two half2 copies
// (even / odd alignment) so every lane reads aligned half2 pairs; accumulation is packed half2.
// WIN=1: output g of subband s is stored only over [ylo[g][s], ylo[g][s] + ylen) (windowed / skewed storage).
// WIN=2: additionally write 64-sample block sums of every output row to BS (baseline of the search).
// TOUT=i8: outputs are rounded and clamped to [-127, 127] (int8 intermediates of stages A and B).
// ---- ssum2
// int8: 4-byte word loads, bytes -> half via the 1024-magic (prmt + hsub2), no I2F; __half: aligned u32 word loads + prmt.
// Each thread stages QP=4 consecutive pairs (A and B copies) per iteration.
__device__ __forceinline__ unsigned int ldw_i8(const signed char* xr, long long idx, int RING, long long ringL, int xlen) {
    // 4 bytes starting at byte index idx (multiple of 4); ring: idx already reduced, ringL multiple of 4
    if (RING) return *reinterpret_cast<const unsigned int*>(xr + idx);
    if (idx + 3 < xlen) return *reinterpret_cast<const unsigned int*>(xr + idx);
    unsigned int w = 0;
    for (int b = 0; b < 4; ++b) if (idx + b < xlen) w |= ((unsigned int)(unsigned char)xr[idx + b]) << (8 * b);
    return w;
}
template<typename T> __device__ __forceinline__ void st2(T* y, float a, float b);
template<> __device__ __forceinline__ void st2<__half>(__half* y, float a, float b) { *reinterpret_cast<__half2*>(y) = __floats2half2_rn(a, b); }
template<> __device__ __forceinline__ void st2<i8>(i8* y, float a, float b) {
    char2 v; v.x = (signed char)max(-127, min(127, __float2int_rn(a))); v.y = (signed char)max(-127, min(127, __float2int_rn(b)));
    *reinterpret_cast<char2*>(y) = v; }
template<typename T> __device__ __forceinline__ void st1(T* y, float a);
template<> __device__ __forceinline__ void st1<__half>(__half* y, float a) { *y = __float2half_rn(a); }
template<> __device__ __forceinline__ void st1<i8>(i8* y, float a) { *y = (signed char)max(-127, min(127, __float2int_rn(a))); }
template<int NG, int SPT, int RPS, typename TIN, int RING, int WIN, typename TOUT>
__global__ void __launch_bounds__(256) ssum2(const TIN* __restrict__ X, long long ldx, long long xbs, int xlen, long long ring0, int ringL,
        const int* __restrict__ off, int ldo, long long obs, const int* __restrict__ seg, int nseg,
        const int* __restrict__ ngb, int ngmax, TOUT* __restrict__ Y, long long ldy_g, long long ldy_s, long long ybs,
        int nt_out, int maxspread, float oscale, const int* __restrict__ ylo, int ylen, float* __restrict__ BS, int nbk, long long ylobs)
{
    extern __shared__ __half2 sm2[];
    constexpr int TT = 256 * SPT;
    const int npair = ((TT + maxspread) / 2 + 2 + 3) & ~3;      // multiple of 4
    __shared__ int so[RPS][NG + 1];
    const int b = blockIdx.z / nseg, s = blockIdx.z - b * nseg;
    const int gb = blockIdx.x * NG, t0 = blockIdx.y * TT;
    const int ng = ngb ? ngb[b] : ngmax;
    if (gb >= ng) return;
    int ys[NG];
    if (WIN == 1) {
        int mn = 0x7fffffff, mx = -0x7fffffff;
        #pragma unroll
        for (int jj = 0; jj < NG; ++jj) {
            ys[jj] = (gb + jj < ng) ? __ldg(ylo + (long long)b * ylobs + (long long)(gb + jj) * nseg + s) : 0;
            if (gb + jj < ng) { mn = min(mn, ys[jj]); mx = max(mx, ys[jj] + ylen); }
        }
        if (t0 + TT <= mn || t0 >= mx) return;
    }
    X += b * xbs; off += b * obs; Y += b * ybs;
    __half2 hacc[NG][SPT / 2];
    #pragma unroll
    for (int j = 0; j < NG; ++j)
        #pragma unroll
        for (int m = 0; m < SPT / 2; ++m) hacc[j][m] = __float2half2_rn(0.f);
    const int r0 = seg[s], r1 = seg[s + 1];
    const __half2 magic = __float2half2_rn(1152.f);
    for (int rb = r0; rb < r1; rb += RPS) {
        const int nr = min(RPS, r1 - rb);
        __syncthreads();
        if (threadIdx.x < nr) {
            const int* o = off + (long long)(rb + threadIdx.x) * ldo + gb;
            int mn = 0x7fffffff;
            #pragma unroll
            for (int j = 0; j < NG; ++j) { const int v = __ldg(o + j); so[threadIdx.x][j] = v; mn = min(mn, v); }
            so[threadIdx.x][NG] = mn;
        }
        __syncthreads();
        for (int i = 0; i < nr; ++i) {
            __half2* A = sm2 + 2 * i * npair; __half2* Bv = A + npair;
            const TIN* xr = X + (long long)(rb + i) * ldx;
            const long long base = (long long)t0 + so[i][NG];
            if constexpr (sizeof(TIN) == 1) {
                // byte position of sample base: pos = (ring0+base) mod ringL (ring) or base
                const signed char* xb = reinterpret_cast<const signed char*>(xr);
                long long pos = base;
                if (RING) { pos += ring0; while (pos >= ringL) pos -= ringL; }
                const int al = (int)(pos & 3); const long long w0 = pos - al;
                for (int u = threadIdx.x; u < npair / 4; u += 256) {      // unit u: pairs 4u..4u+3 = bytes 8u .. 8u+8 (+al)
                    long long q = w0 + 8LL * u;
                    unsigned int w[3];
                    #pragma unroll
                    for (int k = 0; k < 3; ++k) {
                        long long qq = q + 4 * k;
                        if (RING) { if (qq >= ringL) qq -= ringL; if (qq >= ringL) qq -= ringL; }
                        w[k] = ldw_i8(xb, qq, RING, ringL, xlen) ^ 0x80808080u;
                    }
                    // bytes c0..c8 starting at offset al
                    const unsigned int lo = __funnelshift_r(w[0], w[1], 8 * al);
                    const unsigned int mi = __funnelshift_r(w[1], w[2], 8 * al);
                    const unsigned int hi = __funnelshift_r(w[2], 0u, 8 * al);
                    const unsigned int M = 0x64646464u;
                    __half2 a[4], bb[4];
                    unsigned int t;
                    t = __byte_perm(lo, M, 0x4140); a[0] = __hsub2(*reinterpret_cast<__half2*>(&t), magic);
                    t = __byte_perm(lo, M, 0x4342); a[1] = __hsub2(*reinterpret_cast<__half2*>(&t), magic);
                    t = __byte_perm(mi, M, 0x4140); a[2] = __hsub2(*reinterpret_cast<__half2*>(&t), magic);
                    t = __byte_perm(mi, M, 0x4342); a[3] = __hsub2(*reinterpret_cast<__half2*>(&t), magic);
                    t = __byte_perm(lo, M, 0x4241); bb[0] = __hsub2(*reinterpret_cast<__half2*>(&t), magic);
                    t = __byte_perm(mi, M, 0x4241); bb[2] = __hsub2(*reinterpret_cast<__half2*>(&t), magic);
                    {
                        unsigned int v = __byte_perm(lo, mi, 0x0043);    // bytes: lo3, mi0 in the low 2 bytes
                        t = __byte_perm(v, M, 0x5140); bb[1] = __hsub2(*reinterpret_cast<__half2*>(&t), magic);
                        v = __byte_perm(mi, hi, 0x0043);
                        t = __byte_perm(v, M, 0x5140); bb[3] = __hsub2(*reinterpret_cast<__half2*>(&t), magic);
                    }
                    *reinterpret_cast<uint4*>(A + 4 * u) = *reinterpret_cast<uint4*>(a);
                    *reinterpret_cast<uint4*>(Bv + 4 * u) = *reinterpret_cast<uint4*>(bb);
                }
            } else {
                const __half* xh = reinterpret_cast<const __half*>(xr);
                const int par = (int)(base & 1); const long long wb = base - par;   // even sample index
                const __half hz = __float2half(0.f);
                for (int u = threadIdx.x; u < npair / 4; u += 256) {
                    const long long q = wb + 8LL * u;     // samples q .. q+9
                    unsigned int w[5];
                    #pragma unroll
                    for (int k = 0; k < 5; ++k) {
                        const long long qq = q + 2 * k;
                        if (qq + 1 < xlen) w[k] = *reinterpret_cast<const unsigned int*>(xh + qq);
                        else { __half2 h = __halves2half2(qq < xlen ? xh[qq] : hz, hz); w[k] = *reinterpret_cast<unsigned int*>(&h); }
                    }
                    unsigned int a[4], bb[4];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const unsigned int sh = __byte_perm(w[k], w[k + 1], 0x5432);   // (hi of w[k], lo of w[k+1])
                        if (par == 0) { a[k] = w[k]; bb[k] = sh; } else { a[k] = sh; bb[k] = w[k + 1]; }
                    }
                    *reinterpret_cast<uint4*>(A + 4 * u) = *reinterpret_cast<uint4*>(a);
                    *reinterpret_cast<uint4*>(Bv + 4 * u) = *reinterpret_cast<uint4*>(bb);
                }
            }
        }
        __syncthreads();
        for (int i = 0; i < nr; ++i) {
            const __half2* A = sm2 + 2 * i * npair;
            #pragma unroll
            for (int j = 0; j < NG; ++j) {
                const int d = so[i][j] - so[i][NG];
                const __half2* src = A + ((d & 1) ? npair : 0) + (d >> 1);
                #pragma unroll
                for (int m = 0; m < SPT / 2; ++m) hacc[j][m] = __hadd2(hacc[j][m], src[threadIdx.x + 256 * m]);
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < NG; ++j) {
        if (gb + j < ng) {
            TOUT* y = Y + (long long)(gb + j) * ldy_g + (long long)s * ldy_s;
            const int sh = (WIN == 1) ? ys[j] : 0, lim = (WIN == 1) ? ylen : nt_out;
            #pragma unroll
            for (int m = 0; m < SPT / 2; ++m) {
                const int t = t0 + 2 * (threadIdx.x + 256 * m) - sh;     // sh even
                const float2 f = __half22float2(hacc[j][m]);
                if (t >= 0 && t + 1 < lim && t + sh + 1 < nt_out) st2<TOUT>(y + t, f.x * oscale, f.y * oscale);
                else if (t >= 0 && t < lim && t + sh < nt_out) st1<TOUT>(y + t, f.x * oscale);
                if (WIN == 2) {   // 64-sample block sums of this output row (one warp = one block)
                    float v = (t < nt_out ? __half2float(__float2half_rn(f.x * oscale)) : 0.f) + (t + 1 < nt_out ? __half2float(__float2half_rn(f.y * oscale)) : 0.f);
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
                    const int blk = (t0 + 512 * m + 64 * (threadIdx.x >> 5)) >> 6;
                    if ((threadIdx.x & 31) == 0 && blk < nbk) BS[((long long)b * ngmax + gb + j) * nbk + blk] = v;
                }
            }
        }
    }
}
// ---- ssum3: same contract and arithmetic as ssum2<..., i8, ...> (bit-identical), double-buffered staging.
// Raw int8 bytes of the next RPS rows are fetched with cp.async (16 B, zero-fill past xlen) into a raw smem buffer while
// the current rows are accumulated; offsets of the round after that are prefetched into registers. Per round:
//   wait(raw r) | so[r+1] <- regs, regs <- off[r+2] | sync | cp.async raw r+1 | convert raw r -> half2 A/B copies | sync | accumulate r
__device__ __forceinline__ void cpa16(void* sdst, const void* gsrc, int nbytes) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(sdst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(gsrc), "r"(nbytes));
}
__device__ __forceinline__ void cpa_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cpa_wait_all() { asm volatile("cp.async.wait_all;\n" ::: "memory"); }
template<int NG, int SPT, int RPS, int RING, int WIN, typename TOUT>
__global__ void __launch_bounds__(256, 2) ssum3(const i8* __restrict__ X, long long ldx, long long xbs, int xlen, long long ring0, int ringL,
        const int* __restrict__ off, int ldo, long long obs, const int* __restrict__ seg, int nseg,
        const int* __restrict__ ngb, int ngmax, TOUT* __restrict__ Y, long long ldy_g, long long ldy_s, long long ybs,
        int nt_out, int maxspread, float oscale, const int* __restrict__ ylo, int ylen, float* __restrict__ BS, int nbk, long long ylobs)
{
    extern __shared__ __align__(16) unsigned char smraw[];
    constexpr int TT = 256 * SPT;
    const int npair = ((TT + maxspread) / 2 + 2 + 3) & ~3;      // multiple of 4
    const int rawB = (2 * npair + 28 + 15) & ~15;               // bytes staged per row (16-aligned start, + alignment slack)
    const int nchk = rawB >> 4;
    __half2* Hs = reinterpret_cast<__half2*>(smraw);
    unsigned char* RAW = smraw + (size_t)RPS * 2 * npair * 4;
    __shared__ int so[4][RPS][NG + 1];
    __shared__ int sp[3][RPS];
    const int b = blockIdx.z / nseg, s = blockIdx.z - b * nseg;
    const int gb = blockIdx.x * NG, t0 = blockIdx.y * TT;
    const int ng = ngb ? ngb[b] : ngmax;
    if (gb >= ng) return;
    int ys[NG];
    if (WIN == 1) {
        int mn = 0x7fffffff, mx = -0x7fffffff;
        #pragma unroll
        for (int jj = 0; jj < NG; ++jj) {
            ys[jj] = (gb + jj < ng) ? __ldg(ylo + (long long)b * ylobs + (long long)(gb + jj) * nseg + s) : 0;
            if (gb + jj < ng) { mn = min(mn, ys[jj]); mx = max(mx, ys[jj] + ylen); }
        }
        if (t0 + TT <= mn || t0 >= mx) return;
    }
    X += b * xbs; off += b * obs; Y += b * ybs;
    __half2 hacc[NG][SPT / 2];
    #pragma unroll
    for (int j = 0; j < NG; ++j)
        #pragma unroll
        for (int m = 0; m < SPT / 2; ++m) hacc[j][m] = __float2half2_rn(0.f);
    const int r0 = seg[s], r1 = seg[s + 1];
    const int R = (r1 - r0 + RPS - 1) / RPS;
    const __half2 magic = __float2half2_rn(1152.f);
    const int tid = threadIdx.x;
    // offsets: round r lives in so[r % 3] (cp.async 4 B, issued two rounds ahead); minpos(r) adds the lane minimum and
    // the staging start position (threads < rows of round r)
    auto ldoff = [&](int r) {
        const int rb = r0 + r * RPS;
        if (r < R && tid < min(RPS, r1 - rb) * NG) {
            const int i = tid / NG, j = tid - i * NG;
            const unsigned sdst = (unsigned)__cvta_generic_to_shared(&so[r & 3][i][j]);
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(sdst), "l"(off + (long long)(rb + i) * ldo + gb + j));
        }
    };
    auto minpos = [&](int r) {
        const int row = r0 + r * RPS + tid;
        if (r < R && tid < RPS && row < r1) {
            int mn = 0x7fffffff;
            #pragma unroll
            for (int j = 0; j < NG; ++j) mn = min(mn, so[r & 3][tid][j]);
            so[r & 3][tid][NG] = mn;
            long long pos = (long long)t0 + mn;
            if (RING) { pos += ring0; while (pos >= ringL) pos -= ringL; }
            sp[r % 3][tid] = (int)pos;
        }
    };
    auto issue = [&](int r) {
        const int rb = r0 + r * RPS, nr = min(RPS, r1 - rb);
        unsigned char* dstb = RAW + (size_t)(r & 1) * RPS * rawB;
        for (int idx = tid; idx < nr * nchk; idx += 256) {
            const int i = idx / nchk, k = idx - i * nchk;
            const i8* xr = X + (long long)(rb + i) * ldx;
            long long g = (long long)(sp[r % 3][i] & ~15) + 16LL * k;
            unsigned char* dst = dstb + i * rawB + 16 * k;
            if (RING) { while (g >= ringL) g -= ringL; cpa16(dst, xr + g, 16); }
            else { const long long nb = (long long)xlen - g; const int n = nb <= 0 ? 0 : (nb >= 16 ? 16 : (int)nb); cpa16(dst, n ? (const void*)(xr + g) : (const void*)xr, n); }
        }
        ldoff(r + 2);
        cpa_commit();
    };
    if (R > 0) {
        ldoff(0); ldoff(1); cpa_commit(); cpa_wait_all();
        __syncthreads();
        minpos(0); minpos(1);
        __syncthreads();
        issue(0);     // raw round 0 + offsets of round 2 (commit inside)
    }
    for (int r = 0; r < R; ++r) {
        const int rb = r0 + r * RPS, nr = min(RPS, r1 - rb);
        cpa_wait_all();
        __syncthreads();          // raw r and offsets r+2 visible; sp[r+1] visible since the previous round
        minpos(r + 2);
        if (r + 1 < R) issue(r + 1);
        const unsigned char* srcb = RAW + (size_t)(r & 1) * RPS * rawB;
        for (int i = 0; i < nr; ++i) {
            __half2* A = Hs + 2 * i * npair; __half2* Bv = A + npair;
            const int pos = sp[r % 3][i];
            const int al = pos & 3;
            const unsigned int* rw = reinterpret_cast<const unsigned int*>(srcb + i * rawB) + ((pos & 15) >> 2);
            for (int u = tid; u < npair / 4; u += 256) {
                unsigned int w[3];
                #pragma unroll
                for (int k = 0; k < 3; ++k) w[k] = rw[2 * u + k] ^ 0x80808080u;
                const unsigned int lo = __funnelshift_r(w[0], w[1], 8 * al);
                const unsigned int mi = __funnelshift_r(w[1], w[2], 8 * al);
                const unsigned int hi = __funnelshift_r(w[2], 0u, 8 * al);
                const unsigned int M = 0x64646464u;
                __half2 a[4], bb[4];
                unsigned int t;
                t = __byte_perm(lo, M, 0x4140); a[0] = __hsub2(*reinterpret_cast<__half2*>(&t), magic);
                t = __byte_perm(lo, M, 0x4342); a[1] = __hsub2(*reinterpret_cast<__half2*>(&t), magic);
                t = __byte_perm(mi, M, 0x4140); a[2] = __hsub2(*reinterpret_cast<__half2*>(&t), magic);
                t = __byte_perm(mi, M, 0x4342); a[3] = __hsub2(*reinterpret_cast<__half2*>(&t), magic);
                t = __byte_perm(lo, M, 0x4241); bb[0] = __hsub2(*reinterpret_cast<__half2*>(&t), magic);
                t = __byte_perm(mi, M, 0x4241); bb[2] = __hsub2(*reinterpret_cast<__half2*>(&t), magic);
                {
                    unsigned int v = __byte_perm(lo, mi, 0x0043);
                    t = __byte_perm(v, M, 0x5140); bb[1] = __hsub2(*reinterpret_cast<__half2*>(&t), magic);
                    v = __byte_perm(mi, hi, 0x0043);
                    t = __byte_perm(v, M, 0x5140); bb[3] = __hsub2(*reinterpret_cast<__half2*>(&t), magic);
                }
                *reinterpret_cast<uint4*>(A + 4 * u) = *reinterpret_cast<uint4*>(a);
                *reinterpret_cast<uint4*>(Bv + 4 * u) = *reinterpret_cast<uint4*>(bb);
            }
        }
        __syncthreads();
        for (int i = 0; i < nr; ++i) {
            const __half2* A = Hs + 2 * i * npair;
            #pragma unroll
            for (int j = 0; j < NG; ++j) {
                const int d = so[r & 3][i][j] - so[r & 3][i][NG];
                const __half2* src = A + ((d & 1) ? npair : 0) + (d >> 1);
                #pragma unroll
                for (int m = 0; m < SPT / 2; ++m) hacc[j][m] = __hadd2(hacc[j][m], src[tid + 256 * m]);
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < NG; ++j) {
        if (gb + j < ng) {
            TOUT* y = Y + (long long)(gb + j) * ldy_g + (long long)s * ldy_s;
            const int sh = (WIN == 1) ? ys[j] : 0, lim = (WIN == 1) ? ylen : nt_out;
            #pragma unroll
            for (int m = 0; m < SPT / 2; ++m) {
                const int t = t0 + 2 * (tid + 256 * m) - sh;
                const float2 f = __half22float2(hacc[j][m]);
                if (t >= 0 && t + 1 < lim && t + sh + 1 < nt_out) st2<TOUT>(y + t, f.x * oscale, f.y * oscale);
                else if (t >= 0 && t < lim && t + sh < nt_out) st1<TOUT>(y + t, f.x * oscale);
                if (WIN == 2) {
                    float v = (t < nt_out ? __half2float(__float2half_rn(f.x * oscale)) : 0.f) + (t + 1 < nt_out ? __half2float(__float2half_rn(f.y * oscale)) : 0.f);
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
                    const int blk = (t0 + 512 * m + 64 * (tid >> 5)) >> 6;
                    if ((tid & 31) == 0 && blk < nbk) BS[((long long)b * ngmax + gb + j) * nbk + blk] = v;
                }
            }
        }
    }
}
