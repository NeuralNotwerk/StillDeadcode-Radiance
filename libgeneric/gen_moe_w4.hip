/* gen_moe_w4.hip -- moe_gemm_q over four-bit experts (dtype w4a8i8h) on any AMD GPU.
 *
 *   y[i, :] = a[row(i), :] @ w[e(i)]^T          (libref/ref_moe.cpp)
 *
 * with e(i) the expert whose offset range holds sorted row i, row(i) = sorted_tok[i] / top_k
 * (a_order token) or i (sorted), and a row no expert owns, a dropped slot or a row past AR zero.
 * The experts are two's-complement int4 codes (two a byte, the low nibble first, -8..7) under one
 * bf16 scale per (row, 128 of K), rotated 128 wide like the int8 activation had_quant_act_i8g
 * writes (an i8 code per element, one f32 scale per (row, a_group)). The classes are expert
 * number mod 2 (moe_gemm_q) or mod 4 (moe_gemm_q_mod4), expert e at entry e / ncls of class
 * e % ncls, each a weight table (RAD_WTAB: a device array of one pointer an entry when stride[0]
 * is 0, else a stacked plane).
 *
 * The work is cut by expert, as gen_moe_iqr's expert kernel: workgroup x < n_expert takes expert
 * x's sorted rows off[x] .. off[x + 1] in passes of kRows against kCols output columns, unpacking
 * each 128-K block of its kCols weight rows into LDS once a pass as int8 words, then every row of
 * the pass through them with one v_dot4 per four (weight, activation) products. Each (row, 128-K
 * block) sum is exact in int32 and folded ((float)sub * a_scale) * w_scale in f32 in ascending
 * block order, the arithmetic and order libref's w4 body runs. Workgroups past n_expert zero the
 * rows at or past off[n_expert].
 *
 * Written for gfx906 (MI50), which has v_dot4_i32_i8 and no wave-matrix unit; nothing in it is
 * gfx906-only.
 */
#include "gen_plugin.h"
#include "gen_common.h"

#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

constexpr int kRows = 64;             /* sorted rows a pass: thread rows tr + 16 i, i < 4 */
constexpr int kCols = 128;            /* output columns a workgroup: thread columns tc + 16 j, j < 8 */
constexpr int kPad = 33;              /* 32 words (128 int8) and one bank of padding */
constexpr int kThreads = 256;

struct W4Tab {
    const void* const* w; const void* const* s;
    long long wstr, sstr;             /* bytes between stacked entries; 0 = w / s are pointer tables */
    long w_ld, s_ld;                  /* elements between rows of one entry (nibbles, scales) */
};

struct W4P {
    W4Tab c0, c1, c2, c3;
    const int8_t* a; long a_ld;       /* [AR, K] int8 */
    const float* as; long as_ld;      /* [AR, K / a_group] */
    const int32_t* sorted;
    const int32_t* off;
    uint16_t* y; long y_ld;           /* [T, N] bf16 */
    long T, AR;
    int N, K, n_expert, top_k, ncls, a_sorted, a_shift;
};

__device__ __forceinline__ const W4Tab& tab_at(const W4P& P, int q) {
    return q == 0 ? P.c0 : q == 1 ? P.c1 : q == 2 ? P.c2 : P.c3;
}

__device__ __forceinline__ int dot4_ss(uint32_t a, uint32_t b, int c) {
#if defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__)
    return __builtin_amdgcn_sdot4((int)a, (int)b, c, false);
#else
    int s = c;
#pragma unroll
    for (int i = 0; i < 4; ++i) s += (int)(int8_t)(a >> (8 * i)) * (int)(int8_t)(b >> (8 * i));
    return s;
#endif
}

/* Four nibbles in the low 16 bits of `x` (k ascending, low nibble first) -> four int8 bytes. */
__device__ __forceinline__ uint32_t nib4_to_i8x4(uint32_t x) {
    const uint32_t spread = (x & 0xFu) | ((x & 0xF0u) << 4) | ((x & 0xF00u) << 8) | ((x & 0xF000u) << 12);
    /* each byte t in 0..15 -> t - 8 + 8 * 2 ... as two's complement of (t ^ 8) - 8 */
    const uint32_t t = spread ^ 0x08080808u;
    return ((t | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
}

__device__ __forceinline__ float bf16_to_f32(uint16_t h) {
    return __uint_as_float((uint32_t)h << 16);
}

__global__ __launch_bounds__(kThreads, 2) void moe_w4_expert_kernel(W4P P) {
    __shared__ uint32_t sA[kRows][kPad];     /* a pass's activation words of one 128-K block */
    __shared__ uint32_t sB[kCols][kPad];     /* the block's kCols weight rows as int8 words */
    __shared__ float sW[kCols];              /* the block's weight scale per column */
    __shared__ int stk[kRows], sval[kRows];
    const int tid = threadIdx.x;
    const int tr = tid >> 4, tc = tid & 15;
    const int ncol0 = (int)blockIdx.y * kCols;
    const int bx = (int)blockIdx.x;

    if (bx >= P.n_expert) {
        /* Rows off[n_expert] .. T - 1 of this workgroup's kRows: zero. */
        const long i = (long)(bx - P.n_expert) * kRows + (tid >> 2);
        const long hi = P.off[P.n_expert];
        if (i < P.T && i >= hi && i >= P.off[0]) {
            uint16_t* yr = P.y + i * P.y_ld;
            for (int u = 0; u < 32; ++u) {
                const int c = ncol0 + (tid & 3) * 32 + u;
                if (c < P.N) yr[c] = 0;
            }
        }
        return;
    }
    const int e = bx;
    const long lo = P.off[e], hi = P.off[e + 1];
    if (lo >= hi) return;
    const W4Tab& Tb = tab_at(P, e % P.ncls);
    const int idx = e / P.ncls;
    const uint8_t* W = Tb.wstr ? (const uint8_t*)Tb.w + (size_t)idx * (size_t)Tb.wstr
                               : (const uint8_t*)Tb.w[idx];
    const uint16_t* S = Tb.sstr ? (const uint16_t*)((const uint8_t*)Tb.s + (size_t)idx * (size_t)Tb.sstr)
                                : (const uint16_t*)Tb.s[idx];
    const int nkb = P.K / 128;

    /* This thread's weight staging: row wr of the kCols, its half wh of the block's 64 bytes. */
    const int wr = tid >> 1, wh = tid & 1;
    const int wcol = ncol0 + wr;
    const bool wlive = wcol < P.N;
    const uint8_t* wrow = W + (size_t)wcol * (size_t)(Tb.w_ld / 2);

    for (long base = lo; base < hi; base += kRows) {
        const int nr = (int)(hi - base < kRows ? hi - base : kRows);
        if (tid < kRows) {
            int ok = 0;
            long t = 0;
            if (tid < nr) {
                const int32_t flat = P.sorted[base + tid];
                if (flat >= 0) {
                    t = P.a_sorted ? base + tid : (long)flat / P.top_k;
                    ok = t < P.AR;
                    if (!ok) t = 0;
                }
            }
            sval[tid] = ok;
            stk[tid] = (int)t;
        }
        __syncthreads();

        bool on[4];
        int tko[4];
        bool any = false;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            on[i] = sval[tr + 16 * i] != 0;
            tko[i] = stk[tr + 16 * i];
            any = any || on[i];
        }
        const int sr = tid >> 2, sw = (tid & 3) * 8;
        const bool son = sval[sr] != 0;
        const int8_t* srow = P.a + (long)stk[sr] * P.a_ld;

        float acc[4][8];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;

        for (int kb = 0; kb < nkb; ++kb) {
#pragma unroll
            for (int w = 0; w < 8; ++w)
                sA[sr][sw + w] = son ? *(const uint32_t*)(srow + kb * 128 + (sw + w) * 4) : 0u;
            /* 32 bytes = 64 nibbles = 16 int8 words of row wr, half wh. */
            if (wlive) {
                const uint4* src = (const uint4*)(wrow + kb * 64 + wh * 32);
                const uint4 v0 = src[0], v1 = src[1];
                const uint32_t u[8] = { v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w };
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    sB[wr][wh * 16 + 2 * q]     = nib4_to_i8x4(u[q] & 0xFFFFu);
                    sB[wr][wh * 16 + 2 * q + 1] = nib4_to_i8x4(u[q] >> 16);
                }
                if (wh == 0) sW[wr] = bf16_to_f32(S[(size_t)wcol * (size_t)Tb.s_ld + kb]);
            } else {
#pragma unroll
                for (int q = 0; q < 16; ++q) sB[wr][wh * 16 + q] = 0u;
                if (wh == 0) sW[wr] = 0.0f;
            }
            __syncthreads();

            if (any) {
                int sub[4][8];
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) sub[i][j] = 0;
#pragma unroll 4
                for (int kc = 0; kc < 32; ++kc) {
                    uint32_t a[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) a[i] = sA[tr + 16 * i][kc];
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const uint32_t w = sB[16 * j + tc][kc];
#pragma unroll
                        for (int i = 0; i < 4; ++i) sub[i][j] = dot4_ss(w, a[i], sub[i][j]);
                    }
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (!on[i]) continue;
                    const float sa = P.as[(long)tko[i] * P.as_ld + ((kb * 128) >> P.a_shift)];
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        acc[i][j] = __fadd_rn(acc[i][j],
                                              __fmul_rn(__fmul_rn((float)sub[i][j], sa), sW[16 * j + tc]));
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = ncol0 + 16 * j + tc;
            if (col >= P.N) continue;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int rr = tr + 16 * i;
                if (rr < nr)
                    P.y[(base + rr) * P.y_ld + col] = on[i] ? gen_f2bf(acc[i][j]) : (uint16_t)0;
            }
        }
        __syncthreads();   /* stk / sval are rewritten by the next pass */
    }
}


/* Decode-shaped calls (fewer sorted rows than experts): a workgroup a sorted row and kGvCols output
 * columns, kGvSplit threads a column each taking whole 128-K blocks (block kb by thread kb %
 * kGvSplit), the nibbles read where they are stored and each block's int32 dot folded
 * ((float)sub * a_scale) * w_scale as in the prefill kernel; the kGvSplit partials are added in
 * thread order, so the sum is libref's to f32 rounding, not bit for bit. A row no expert owns, a
 * dropped slot or a row past AR is zeroed. */
constexpr int kGvCols = 32;
constexpr int kGvSplit = 8;

__global__ __launch_bounds__(kGvCols * kGvSplit) void moe_w4_gemv_kernel(W4P P) {
    __shared__ float red[kGvCols][kGvSplit + 1];
    const long i = blockIdx.x;
    const int tid = threadIdx.x, c = tid / kGvSplit, part = tid % kGvSplit;
    const int col = (int)blockIdx.y * kGvCols + c;
    const int32_t row_lo = P.off[0], row_hi = P.off[P.n_expert];
    if (i < row_lo) return;
    bool live = false;
    int e = 0;
    long t = 0;
    if (i < row_hi) {
        const int32_t flat = P.sorted[i];
        if (flat >= 0) {
            int lo = 0, hi = P.n_expert;
            while (lo + 1 < hi) { const int mid = (lo + hi) >> 1; if (P.off[mid] <= i) lo = mid; else hi = mid; }
            e = lo;
            t = P.a_sorted ? i : (long)flat / P.top_k;
            live = t < P.AR;
        }
    }
    float acc = 0.0f;
    if (live && col < P.N) {
        const W4Tab& Tb = tab_at(P, e % P.ncls);
        const int idx = e / P.ncls;
        const uint8_t* W = Tb.wstr ? (const uint8_t*)Tb.w + (size_t)idx * (size_t)Tb.wstr
                                   : (const uint8_t*)Tb.w[idx];
        const uint16_t* S = Tb.sstr ? (const uint16_t*)((const uint8_t*)Tb.s + (size_t)idx * (size_t)Tb.sstr)
                                    : (const uint16_t*)Tb.s[idx];
        const uint8_t* wrow = W + (size_t)col * (size_t)(Tb.w_ld / 2);
        const int8_t* arow = P.a + t * P.a_ld;
        const int nkb = P.K / 128;
        for (int kb = part; kb < nkb; kb += kGvSplit) {
            const uint4* wp = (const uint4*)(wrow + kb * 64);
            const uint4* ap = (const uint4*)(arow + kb * 128);
            int sub = 0;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint4 wv = wp[q];
                const uint32_t wu[4] = { wv.x, wv.y, wv.z, wv.w };
                const uint4 a0 = ap[2 * q], a1 = ap[2 * q + 1];
                const uint32_t au[8] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w };
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    sub = dot4_ss(nib4_to_i8x4(wu[u] & 0xFFFFu), au[2 * u], sub);
                    sub = dot4_ss(nib4_to_i8x4(wu[u] >> 16), au[2 * u + 1], sub);
                }
            }
            const float sa = P.as[t * P.as_ld + ((kb * 128) >> P.a_shift)];
            const float sw = bf16_to_f32(S[(size_t)col * (size_t)Tb.s_ld + kb]);
            acc = __fadd_rn(acc, __fmul_rn(__fmul_rn((float)sub, sa), sw));
        }
    }
    red[c][part] = acc;
    __syncthreads();
    if (part == 0 && col < P.N && i < P.T) {
        float sum = 0.0f;
        for (int q = 0; q < kGvSplit; ++q) sum = __fadd_rn(sum, red[c][q]);
        P.y[i * P.y_ld + col] = live ? gen_f2bf(sum) : (uint16_t)0;
    }
}

/* One class's table: entries at least `cnt` x N x K (nibbles) / N x K/128 (bf16 scales). */
int tab_of(const RadTensor* w, const RadTensor* s, long long cnt, long long N, long long K, W4Tab* out) {
    if (!w || !s || !w->data || !s->data || w->rank != 3 || s->rank != 3) return GEN_NO(RAD_E_SHAPE);
    if (w->dtype != RAD_I4 || s->dtype != RAD_BF16) {
        static bool said = false;
        if (!said) { said = true; fprintf(stderr, "gen_moe_w4: weight dtype 0x%x (want I4 0x%x), scale dtype 0x%x (want BF16 0x%x), w rank %d stride %lld,%lld,%lld\n",
                                          (unsigned)w->dtype, (unsigned)RAD_I4, (unsigned)s->dtype, (unsigned)RAD_BF16, (int)w->rank,
                                          (long long)w->stride[0], (long long)w->stride[1], (long long)w->stride[2]); }
        return GEN_NO(RAD_E_DTYPE);
    }
    if (w->shape[0] < cnt || w->shape[1] < N || w->shape[2] < K || s->shape[0] < cnt ||
        s->shape[1] < N || s->shape[2] < K / 128)
        return GEN_NO(RAD_E_SHAPE);
    if (w->stride[2] != 1 || s->stride[2] != 1 || w->stride[1] < K || s->stride[1] < K / 128 ||
        (w->stride[1] & 1))
        return GEN_NO(RAD_E_STRIDE);
    out->w = (const void* const*)w->data;
    out->s = (const void* const*)s->data;
    out->wstr = w->stride[0] ? (long long)w->stride[0] / 2 : 0;   /* nibbles -> bytes */
    out->sstr = s->stride[0] ? (long long)s->stride[0] * 2 : 0;   /* bf16 -> bytes */
    out->w_ld = (long)w->stride[1];
    out->s_ld = (long)s->stride[1];
    return RAD_OK;
}

int launch(const RadArgs* a, RadStream stream, int ncls) {
    const RadTensor* Aq = gen_opt(a, 0);
    const RadTensor* As = gen_opt(a, 1);
    const RadTensor* sorted = gen_opt(a, 4);
    const RadTensor* off = gen_opt(a, 5);
    const RadTensor* Wc[4] = { gen_opt(a, 2), gen_opt(a, 6), ncls == 4 ? gen_opt(a, 8) : nullptr,
                               ncls == 4 ? gen_opt(a, 10) : nullptr };
    const RadTensor* Ws[4] = { gen_opt(a, 3), gen_opt(a, 7), ncls == 4 ? gen_opt(a, 9) : nullptr,
                               ncls == 4 ? gen_opt(a, 11) : nullptr };
    const RadTensor* Y = gen_opt(a, ncls == 4 ? 12 : 8);
    if (!Aq || !As || !sorted || !off || !Y || !Aq->data || !As->data || !sorted->data ||
        !off->data || !Y->data)
        return GEN_NO(RAD_E_INVAL);
    if (Aq->dtype != RAD_I8 || As->dtype != RAD_F32 || Y->dtype != RAD_BF16 ||
        sorted->dtype != RAD_I32 || off->dtype != RAD_I32) {
        static bool said = false;
        if (!said) { said = true; fprintf(stderr, "gen_moe_w4: a 0x%x as 0x%x y 0x%x sorted 0x%x off 0x%x\n", (unsigned)Aq->dtype,
                                          (unsigned)As->dtype, (unsigned)Y->dtype, (unsigned)sorted->dtype, (unsigned)off->dtype); }
        return GEN_NO(RAD_E_DTYPE);
    }
    if (!gen_contig(sorted) || !gen_contig(off)) return GEN_NO(RAD_E_STRIDE);
    const char* dt = gen_gets(a, "dtype");
    if (!dt || std::strcmp(dt, "w4a8i8h")) return GEN_NO(RAD_E_DTYPE);

    const long long N = gen_geti_or(a, "N", 0), K = gen_geti_or(a, "K", 0);
    const long long n_expert = gen_geti_or(a, "n_expert", 0);
    const long long top_k = gen_geti_or(a, "top_k", 0);
    if (N <= 0 || K <= 0 || K % 128 || n_expert <= 0 || n_expert > 4096 || top_k <= 0)
        return GEN_NO(RAD_E_SHAPE);
    if (gen_geti_or(a, "group", 128) != 128) return GEN_NO(RAD_E_SHAPE);
    const long long a_group = gen_geti_or(a, "a_group", 128);
    if (a_group != 128 && a_group != 256) return GEN_NO(RAD_E_UNSUPPORTED);
    /* Equal classes only: a narrower odd class (N_odd / K_odd) is refused by name. */
    if (gen_geti_or(a, ncls == 4 ? "N_1" : "N_odd", N) != N || gen_geti_or(a, ncls == 4 ? "K_1" : "K_odd", K) != K)
        return GEN_NO(RAD_E_UNSUPPORTED);

    W4P P{};
    W4Tab t[4]{};
    for (int q = 0; q < ncls; ++q) {
        const long long cnt = (n_expert + ncls - 1 - q) / ncls;
        if (cnt <= 0) { t[q] = t[0]; continue; }
        if (int rc = tab_of(Wc[q], Ws[q], cnt, N, K, &t[q]); rc != RAD_OK) return rc;
    }
    for (int q = ncls; q < 4; ++q) t[q] = t[0];
    P.c0 = t[0]; P.c1 = t[1]; P.c2 = t[2]; P.c3 = t[3];

    long long T = 0, AR = 0, Ms = 0;
    const long long y_ld = gen_rows_pitch(Y, N, &T);
    const long long a_ld = gen_rows_pitch(Aq, K, &AR);
    const long long as_ld = gen_rows_pitch(As, K / a_group, &Ms);
    if (y_ld < 0 || a_ld < 0 || as_ld < 0 || T <= 0 || AR <= 0 || Ms < AR) return GEN_NO(RAD_E_STRIDE);
    if (gen_numel(sorted) < T || gen_numel(off) < n_expert + 1) return GEN_NO(RAD_E_SHAPE);
    const char* ord = gen_gets(a, "a_order");
    const bool a_sorted = ord && !std::strcmp(ord, "sorted");
    if (ord && !a_sorted && std::strcmp(ord, "token")) return GEN_NO(RAD_E_UNSUPPORTED);
    if (AR < (a_sorted ? T : (T + top_k - 1) / top_k)) return GEN_NO(RAD_E_SHAPE);
    if (T > 0x7fffffffLL) return GEN_NO(RAD_E_SHAPE);

    P.a = (const int8_t*)Aq->data; P.a_ld = (long)a_ld;
    P.as = (const float*)As->data; P.as_ld = (long)as_ld;
    P.sorted = (const int32_t*)sorted->data;
    P.off = (const int32_t*)off->data;
    P.y = (uint16_t*)Y->data; P.y_ld = (long)y_ld;
    P.T = (long)T; P.AR = (long)AR;
    P.N = (int)N; P.K = (int)K;
    P.n_expert = (int)n_expert; P.top_k = (int)top_k; P.ncls = ncls;
    P.a_sorted = a_sorted ? 1 : 0;
    P.a_shift = a_group == 256 ? 8 : 7;

    hipStream_t st = (hipStream_t)stream;
    if (T < n_expert) {
        const dim3 gg((unsigned)T, (unsigned)((N + kGvCols - 1) / kGvCols));
        if (gg.y > 65535) return GEN_NO(RAD_E_SHAPE);
        GEN_KLAUNCH(GEN_KNAME(moe_w4_gemv_kernel), gg, dim3(kGvCols * kGvSplit), st, P);
        return hipGetLastError() == hipSuccess ? RAD_OK : GEN_NO(RAD_E_DEVICE);
    }
    const dim3 grid((unsigned)(n_expert + (T + kRows - 1) / kRows), (unsigned)((N + kCols - 1) / kCols));
    if (grid.y > 65535) return GEN_NO(RAD_E_SHAPE);
    GEN_KLAUNCH(GEN_KNAME(moe_w4_expert_kernel), grid, dim3(kThreads), st, P);
    return hipGetLastError() == hipSuccess ? RAD_OK : GEN_NO(RAD_E_DEVICE);
}

}  // namespace

extern "C" int gen_rad_moe_gemm_w4a8i8(const RadArgs* a, RadStream s) { return launch(a, s, 2); }
extern "C" int gen_rad_moe_gemm_w4a8i8_mod4(const RadArgs* a, RadStream s) { return launch(a, s, 4); }
