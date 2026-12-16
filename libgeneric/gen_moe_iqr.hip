/* gen_moe_iqr.hip -- moe_gemm_q over experts stored as IQR-V4 weights, on any AMD GPU.
 *
 *   y[i, :] = a[row(i), :] @ w[e(i)]^T          (libref/ref_moe.cpp's moe_gemm_impl)
 *
 * with e(i) the expert whose offset range holds sorted row i, row(i) = sorted_tok[i] / top_k
 * (a_order token) or i (sorted), rows below off[0] untouched, a dropped slot or a row past
 * off[n_expert] zero, and output column pp * (N / parts) + j taken from weight row pp * fc + j of
 * the expert (fc = its rows / parts; a part's columns past a narrower class's fc are zero).
 *
 * The weights are the computed trellis (libquant's tcq_code=mad) under one f32 scale a row and an
 * f32 factor a 128-K block, as libr4d / libhalo / libr3d store them (kernelcommon/rad_gpu_iqr.h,
 * laid out by gen_iqr_layout.cpp through the shared kernelcommon/rad_iqr_layout.h): 16-row x
 * 128-K units of 32 lane segments, lane l holding columns 4l .. 4l + 3 for the tile's 16 rows,
 * each column's codes bottom-up and continued by the first codes of the same column in the tile
 * above (tail-biting over a run). Row r's state is L bits of that stream from its own code; its
 * int8 value is bytesum((state * A + B) mod 2^32 & 0x3F3F3F3F) - 126.
 *
 * Those libraries decode with WMMA and DPP row reductions. This one uses one integer dot4 a
 * (weight, row): the masked hash bytes against the activation byte replicated, which is
 * (w + 126) * x, with -126 * x folded in once a row and 128-K block for all sixteen weight rows
 * (v_dot4_i32_i8 on gfx906, v_dot4c on gfx908/gfx103x, v_dot4_i32_iu8 on gfx11/gfx12), plus
 * plain loads and 32-lane xor shuffles. Two kernels share that arithmetic. At decode (fewer sorted
 * rows than experts) a 32-lane group decodes a unit where it reads it, for its one sorted row, and
 * the eight groups of a workgroup take eight 16-row weight tiles. At prefill a workgroup takes 32
 * sorted rows and one tile: for each run of those rows with one expert, its groups decode eight
 * 128-K blocks at a time into LDS as packed int8 words, and every row of the run is taken
 * through them with one dot4 per four (weight, row) products, so a unit is decoded once for up to
 * 32 rows. Both are instantiated per (code bits, state bits), so every bit position of the decode
 * is a constant and the code words stay in registers. Each (row, 128-K block)
 * sum is exact in int32 and folded under the
 * activation's scale times the block's factor in f32; the row's own scale meets the sum at the
 * store. The product agrees with libref to f32 rounding (summation order), not bit for bit.
 */
#include "gen_plugin.h"
#include "gen_common.h"
#include "rad_gpu_iqr.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <utility>

namespace {

using namespace rad_gpu_iqr;

constexpr int kGroups = 8;            /* 32-lane groups a workgroup */
constexpr int kGRows = 4;             /* sorted rows a group in the grouped kernel */
constexpr int kGBlock = kGroups * kGRows;   /* sorted rows a grouped workgroup */

struct Cls {
    /* Entry j = expert (j << cshift | q): through a device table of pointers when the operand is
     * one (RAD_WTAB, stride[0] == 0, the engine's form), else at base + j * the byte stride (a
     * stacked [experts, ...] tensor, the form rad-kbench hands over). */
    const void* const* w;             /* codes */
    const void* const* s;             /* scales */
    long long wstr, sstr;             /* bytes between entries; 0 = w / s are tables */
    int n, k, fc;
};

struct MoeP {
    /* The classes as scalars, not an array: a kernel argument indexed at run time is copied to
     * scratch. Class q's entry j is expert (j << cshift | q). */
    const void* const* w0; const void* const* w1; const void* const* w2; const void* const* w3;
    const void* const* s0; const void* const* s1; const void* const* s2; const void* const* s3;
    long long ws0, ws1, ws2, ws3, ss0, ss1, ss2, ss3;
    int n0, n1, n2, n3, k0, k1, k2, k3, fc0, fc1, fc2, fc3;
    const int8_t* a; long a_ld;       /* [AR, K] int8 */
    const float* as; long as_ld;      /* [AR, K / a_group] */
    const int32_t* sorted;
    const int32_t* off;
    uint16_t* y; long y_ld;           /* [T, N] bf16 */
    long T, AR;
    int N, fy, n_expert, top_k, cshift, a_sorted, a_shift, run_tiles, parts;
    int epar;                         /* moe_iqr_expert_kernel: workgroups an expert (passes strided) */
    long rmin, rmax;                  /* expert kernels: only experts with rmin .. rmax rows (the split) */
};

/* n bits (n <= 25) of a dword array from bit `pos`; every argument a compile-time constant once
 * the decode loops unroll, so the arrays stay in registers. */
template <uint32_t POS, uint32_t N, uint32_t ND>
__device__ __forceinline__ uint32_t bits_at(const uint32_t (&d)[ND]) {
    constexpr uint32_t i = POS >> 5, s = POS & 31u;
    const uint64_t w = (uint64_t)d[i] | (uint64_t)(i + 1 < ND ? d[i + 1 < ND ? i + 1 : i] : 0u) << 32;
    return (uint32_t)(w >> s) & ((1u << N) - 1u);
}

/* A state's four masked hash bytes: the weight is their sum less 126. */
__device__ __forceinline__ uint32_t mad_hash(uint32_t st, uint32_t A, uint32_t Bc) {
    return (st * A + Bc) & 0x3F3F3F3Fu;
}

/* c + the four hash bytes (0..63) . the four signed bytes of xr. With xr an activation byte
 * replicated, that is c + (w + 126) * x exactly, so w * x is one dot4 and a correction of
 * -126 * x shared by every weight row (Vega 20 has v_dot4_i32_i8, RDNA2 its v_dot4c form, gfx11
 * and gfx12 the mixed-sign v_dot4_i32_iu8). */
__device__ __forceinline__ int dot4_acc(uint32_t h, uint32_t xr, int c) {
#if defined(__GFX11__) || defined(__GFX12__)
    return __builtin_amdgcn_sudot4(false, (int)h, true, (int)xr, c, false);
#elif defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_sdot4((int)h, (int)xr, c, false);
#else
    return c + (int)(h & 0xFFu) * (int8_t)xr + (int)((h >> 8) & 0xFFu) * (int8_t)(xr >> 8) +
           (int)((h >> 16) & 0xFFu) * (int8_t)(xr >> 16) + (int)(h >> 24) * (int8_t)(xr >> 24);
#endif
}

/* c + the four signed bytes of w . the four signed bytes of x, exact in int32. */
__device__ __forceinline__ int dot4_ss(uint32_t w, uint32_t x, int c) {
#if defined(__GFX11__) || defined(__GFX12__)
    return __builtin_amdgcn_sudot4(true, (int)w, true, (int)x, c, false);
#elif defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_sdot4((int)w, (int)x, c, false);
#else
    return c + (int)(int8_t)w * (int8_t)x + (int)(int8_t)(w >> 8) * (int8_t)(x >> 8) +
           (int)(int8_t)(w >> 16) * (int8_t)(x >> 16) + (int)(int8_t)(w >> 24) * (int8_t)(x >> 24);
#endif
}

/* Tile row q's state of the lane's column C: L bits of the column's stream from its code
 * 15 - q (the codes run bottom-up), the stream being the column's own 16 B bits and then the
 * first bits of the same column in the tile above. */
template <uint32_t B, uint32_t L, uint32_t C, uint32_t Q>
__device__ __forceinline__ uint32_t trellis_state(const uint32_t (&own)[2 * B],
                                                  const uint32_t (&up)[2 * B]) {
    constexpr uint32_t CB = 16u * B, base = C * CB, o = (15u - Q) * B;
    if constexpr (o + L <= CB) {
        return bits_at<base + o, L>(own);
    } else {
        constexpr uint32_t n0 = CB - o;
        return bits_at<base + o, n0>(own) | bits_at<base, L - n0>(up) << n0;
    }
}

/* Class q of the launch's experts, picked by select. */
template <typename T>
__device__ __forceinline__ T pick4(int q, T a, T b, T c, T d) {
    return q == 0 ? a : q == 1 ? b : q == 2 ? c : d;
}
__device__ __forceinline__ Cls cls_at(const MoeP& P, int q) {
    Cls c;
    c.w = pick4(q, P.w0, P.w1, P.w2, P.w3);
    c.s = pick4(q, P.s0, P.s1, P.s2, P.s3);
    c.wstr = pick4(q, P.ws0, P.ws1, P.ws2, P.ws3);
    c.sstr = pick4(q, P.ss0, P.ss1, P.ss2, P.ss3);
    c.n = pick4(q, P.n0, P.n1, P.n2, P.n3);
    c.k = pick4(q, P.k0, P.k1, P.k2, P.k3);
    c.fc = pick4(q, P.fc0, P.fc1, P.fc2, P.fc3);
    return c;
}

/* Row i's expert (or -1 for a zero row, -2 for a row this call leaves alone) and its activation
 * row, as libref's moe_gemm_impl decides them. */
struct RowEx { int e; long tok; };
__device__ __forceinline__ RowEx row_expert(const MoeP& P, long i) {
    if (i >= P.T) return { -2, 0 };
    const int32_t row_lo = P.off[0], row_hi = P.off[P.n_expert];
    if (i < row_lo) return { -2, 0 };
    const int32_t flat = P.sorted[i];
    if (flat < 0 || i >= row_hi) return { -1, 0 };
    int lo = 0, hi = P.n_expert;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (P.off[mid] <= i) lo = mid; else hi = mid;
    }
    const long t = P.a_sorted ? i : (long)flat / P.top_k;
    if (t >= P.AR) return { -1, 0 };
    return { lo, t };
}

/* acc[r][Q] += the lane's four columns of tile row Q against row r's four activation bytes:
 * four dot4s from the row's -126 * (x0 + x1 + x2 + x3), exact in int32. */
template <uint32_t B, uint32_t L, int R, uint32_t Q>
__device__ __forceinline__ void row_dot(const uint32_t (&own)[2 * B], const uint32_t (&up)[2 * B],
                                        uint32_t A, uint32_t Bc, const uint32_t (&xr)[R][4],
                                        const int (&corr)[R], const float (&sa)[R],
                                        int r0, int r1, float (&acc)[R][16]) {
    const uint32_t h0 = mad_hash(trellis_state<B, L, 0, Q>(own, up), A, Bc);
    const uint32_t h1 = mad_hash(trellis_state<B, L, 1, Q>(own, up), A, Bc);
    const uint32_t h2 = mad_hash(trellis_state<B, L, 2, Q>(own, up), A, Bc);
    const uint32_t h3 = mad_hash(trellis_state<B, L, 3, Q>(own, up), A, Bc);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r < r0 || r >= r1) continue;
        const int d = dot4_acc(h3, xr[r][3],
                      dot4_acc(h2, xr[r][2], dot4_acc(h1, xr[r][1], dot4_acc(h0, xr[r][0], corr[r]))));
        acc[r][Q] = __fadd_rn(acc[r][Q], __fmul_rn((float)d, sa[r]));
    }
}

template <uint32_t B, uint32_t L, int R, uint32_t... Q>
__device__ __forceinline__ void tile_dot(const uint32_t (&own)[2 * B], const uint32_t (&up)[2 * B],
                                         uint32_t A, uint32_t Bc, const uint32_t (&xr)[R][4],
                                         const int (&corr)[R], const float (&sa)[R],
                                         int r0, int r1, float (&acc)[R][16],
                                         std::integer_sequence<uint32_t, Q...>) {
    (row_dot<B, L, R, Q>(own, up, A, Bc, xr, corr, sa, r0, r1, acc), ...);
}

/* Tile row Q's four int8 weights of the lane's columns, packed low column first: each the
 * state's hash byte sum less 126 (-126 .. 126), so the dot4 of this word with four activation
 * bytes is exactly the c + (w + 126) * x - 126 * x of row_dot. */
template <uint32_t B, uint32_t L, uint32_t Q>
__device__ __forceinline__ uint32_t weight_word(const uint32_t (&own)[2 * B],
                                                const uint32_t (&up)[2 * B], uint32_t A,
                                                uint32_t Bc) {
    const int w0 = dot4_acc(mad_hash(trellis_state<B, L, 0, Q>(own, up), A, Bc), 0x01010101u, -126);
    const int w1 = dot4_acc(mad_hash(trellis_state<B, L, 1, Q>(own, up), A, Bc), 0x01010101u, -126);
    const int w2 = dot4_acc(mad_hash(trellis_state<B, L, 2, Q>(own, up), A, Bc), 0x01010101u, -126);
    const int w3 = dot4_acc(mad_hash(trellis_state<B, L, 3, Q>(own, up), A, Bc), 0x01010101u, -126);
    return ((uint32_t)w0 & 0xFFu) | ((uint32_t)w1 & 0xFFu) << 8 | ((uint32_t)w2 & 0xFFu) << 16 |
           (uint32_t)w3 << 24;
}

/* The lane's weight words of tile rows O + Q of one unit into dst[(O + Q) * 32]. */
template <uint32_t B, uint32_t L, uint32_t O, uint32_t... Q>
__device__ __forceinline__ void unit_words(const uint32_t (&own)[2 * B],
                                           const uint32_t (&up)[2 * B], uint32_t A, uint32_t Bc,
                                           uint32_t* dst,
                                           std::integer_sequence<uint32_t, Q...>) {
    ((dst[(O + Q) * 32] = weight_word<B, L, O + Q>(own, up, A, Bc)), ...);
}

using Rows16 = std::make_integer_sequence<uint32_t, 16>;
using Rows8 = std::make_integer_sequence<uint32_t, 8>;

/* One step of the halving sum: of the 2H values a lane holds, it keeps the half its lane bit
 * selects and adds the partner's copy of that half (lane ^ M), which the partner sends. */
template <int H, int M>
__device__ __forceinline__ void halve(const float (&v)[2 * H], float (&o)[H], bool hi) {
#pragma unroll
    for (int i = 0; i < H; ++i) {
        const float keep = hi ? v[H + i] : v[i];
        const float send = hi ? v[i] : v[H + i];
        o[i] = keep + __shfl_xor(send, M, 32);
    }
}

/* The 32-lane sums of a lane's sixteen values: value q's sum lands in the two lanes whose bits
 * 4..1 spell q (returned in q). The pairs it adds are gen_wave_sum32's (lane ^ 16, ^ 8, ^ 4, ^ 2,
 * ^ 1, in that order), so each sum is the bits gen_wave_sum32 gives every lane, for 16
 * shuffles instead of 80. */
__device__ __forceinline__ float sum16x32(const float (&v)[16], int lane, int& q) {
    float a8[8], a4[4], a2[2], a1[1];
    halve<8, 16>(v, a8, (lane & 16) != 0);
    halve<4, 8>(a8, a4, (lane & 8) != 0);
    halve<2, 4>(a4, a2, (lane & 4) != 0);
    halve<1, 2>(a2, a1, (lane & 2) != 0);
    q = (lane >> 1) & 15;
    return a1[0] + __shfl_xor(a1[0], 1, 32);
}

/* R sorted rows a workgroup, each group its own 16-row weight tile, the unit decoded in registers
 * where it is read. The launch uses R = 1, for calls whose rows are mostly one an expert (a decode
 * step: top_k rows a token, each its own expert); calls with as many rows as experts go to
 * moe_iqr_grouped_kernel, whose sums are the same. */
template <uint32_t B, uint32_t L, int R>
__global__ __launch_bounds__(kGroups * 32) void moe_iqr_kernel(MoeP P) {
    const int lane = threadIdx.x & 31, grp = threadIdx.x >> 5;
    const long i0 = (long)blockIdx.x * R;
    /* The output tile this group writes: tile ot of the widest class's N columns. */
    const int ot = (int)blockIdx.y * kGroups + grp;
    const int ncol = ot * 16;

    int ex[R];
    long tk[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const RowEx x = row_expert(P, i0 + r);
        ex[r] = x.e;
        tk[r] = x.tok;
    }

    /* Zero rows, and each part's columns past a narrower expert's rows. */
    if (ncol < P.N) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (ex[r] == -2) continue;
            uint16_t* yr = P.y + (i0 + r) * P.y_ld + ncol;
            if (ex[r] == -1) {
                if (lane < 16) yr[lane] = 0;
                continue;
            }
            const int fc = cls_at(P, ex[r] & ((1 << P.cshift) - 1)).fc;
            const int j = (ncol + lane) % P.fy;
            if (lane < 16 && j >= fc) yr[lane] = 0;
        }
    }
    if (ncol >= P.N) return;

    constexpr uint32_t seg = 8u * B;             /* a lane segment's bytes */
    constexpr uint32_t ub = 256u * B;            /* a unit's bytes */

    /* Each run of rows sharing an expert, in order. ex[] is read through a select so it stays
     * in registers (a runtime index would put it in scratch). */
    for (int r0 = 0; r0 < R;) {
        int e = ex[0];
#pragma unroll
        for (int j = 1; j < R; ++j) e = r0 == j ? ex[j] : e;
        /* r1: the first row past r0 whose expert differs */
        int r1 = R;
#pragma unroll
        for (int j = R - 1; j > 0; --j)
            if (j > r0 && ex[j] != e) r1 = j;
        if (e < 0) { r0 = r1; continue; }

        const Cls C = cls_at(P, e & ((1 << P.cshift) - 1));
        const int idx = e >> P.cshift;
        const uint8_t* W = C.wstr ? (const uint8_t*)C.w + (size_t)idx * (size_t)C.wstr
                                  : (const uint8_t*)C.w[idx];
        const uint8_t* S = C.sstr ? (const uint8_t*)C.s + (size_t)idx * (size_t)C.sstr
                                  : (const uint8_t*)C.s[idx];
        const int nkb = C.k / 128;
        /* Output column ncol + q of a part is weight row pp * fc + j. */
        const int pp = ncol / P.fy, j0 = ncol - pp * P.fy;
        if (j0 >= C.fc) { r0 = r1; continue; }   /* zeroed above */
        const int wr0 = pp * C.fc + j0;          /* a multiple of 16: fc and fy are */
        const int rt = wr0 / 16;
        const int rp = rt % P.run_tiles == 0 ? rt + P.run_tiles - 1 : rt - 1;

        const Form f{ kTrellisMad, B, 0, L, 0, kRowF32, 0 };
        const uint32_t* ab = (const uint32_t*)(W + aux_off(f, C.n, C.k));
        const uint32_t A = ab[0], Bc = ab[1];
        const float* rs = (const float*)S;
        const float* cf = (const float*)(S + cf_off(f, C.n, C.k));

        float acc[R][16];
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int q = 0; q < 16; ++q) acc[r][q] = 0.0f;

        for (int kb = 0; kb < nkb; ++kb) {
            uint32_t own[2 * B], up[2 * B];
            const uint32_t* po = (const uint32_t*)(W + ((size_t)rt * nkb + kb) * ub + lane * seg);
            const uint32_t* pu = (const uint32_t*)(W + ((size_t)rp * nkb + kb) * ub + lane * seg);
#pragma unroll
            for (uint32_t d = 0; d < 2 * B; ++d) { own[d] = po[d]; up[d] = pu[d]; }

            /* Each row's four activation bytes of this block and its scale times the block's
             * factor. */
            uint32_t xr[R][4];   /* each activation byte replicated into a word */
            int corr[R];         /* -126 * the four bytes' sum */
            float sa[R];
            const float f_kb = cf[kb];
            const int kk = kb * 128 + lane * 4;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                xr[r][0] = xr[r][1] = xr[r][2] = xr[r][3] = 0u;
                corr[r] = 0;
                sa[r] = 0.0f;
                if (r < r0 || r >= r1) continue;
                const long t = tk[r];
                const uint32_t aw = *(const uint32_t*)(P.a + t * P.a_ld + kk);
                xr[r][0] = (aw & 0xFFu) * 0x01010101u;
                xr[r][1] = ((aw >> 8) & 0xFFu) * 0x01010101u;
                xr[r][2] = ((aw >> 16) & 0xFFu) * 0x01010101u;
                xr[r][3] = (aw >> 24) * 0x01010101u;
                corr[r] = -126 * ((int)(int8_t)(aw & 0xFFu) + (int)(int8_t)((aw >> 8) & 0xFFu) +
                                  (int)(int8_t)((aw >> 16) & 0xFFu) + (int)(int8_t)(aw >> 24));
                sa[r] = __fmul_rn(P.as[t * P.as_ld + (kk >> P.a_shift)], f_kb);
            }
            tile_dot<B, L, R>(own, up, A, Bc, xr, corr, sa, r0, r1, acc,
                           std::make_integer_sequence<uint32_t, 16>{});
        }

#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < r0 || r >= r1) continue;
            uint16_t* yr = P.y + (i0 + r) * P.y_ld + ncol;
#pragma unroll
            for (int q = 0; q < 16; ++q) {
                const float sum = gen_wave_sum32(acc[r][q]);
                if (lane == q) yr[q] = gen_f2bf(__fmul_rn(sum, rs[wr0 + q]));
            }
        }
        r0 = r1;
    }
}

/* Prefill-shaped calls: kGBlock sorted rows and one 16-row weight tile a workgroup. For each run
 * of the block's rows that share an expert, the tile is decoded once, kGroups 128-K blocks at a
 * time (group g decodes block g of the slab into LDS as packed int8 words), and every group then
 * takes its kGRows rows of the run through those blocks with one dot4 per four (weight, row)
 * products. Each lane's int32 dot of four columns, its f32 accumulation over the 128-K blocks in
 * order, the 32-lane sum and the row scale are the ones moe_iqr_kernel does, so every output is
 * bit-identical to it; only the decode is shared, by kGBlock rows instead of R. The sixteen sums
 * of a row are formed together by halving (sum16x32: the same pairs, 16 shuffles, not 80), which
 * matters where K is small (the down projection's 512) and a run's fixed cost is a large part of
 * it. */
template <uint32_t B, uint32_t L>
__global__ __launch_bounds__(kGroups * 32, 2) void moe_iqr_grouped_kernel(MoeP P) {
    __shared__ uint32_t wl[kGroups][16][32];   /* a slab of the tile: [block][tile row][lane] */
    __shared__ int sex[kGBlock];               /* each row's expert (row_expert's e) */
    const int lane = threadIdx.x & 31, grp = threadIdx.x >> 5;
    const long ib = (long)blockIdx.x * kGBlock;
    const long i0 = ib + (long)grp * kGRows;
    const int ncol = (int)blockIdx.y * 16;     /* < P.N: the grid holds N / 16 tiles */

    /* Activation rows as 32 bits (row_expert's tok is a sorted row, under T <= 2^31 - 1, or an
     * int32 slot over top_k) and the run test against the experts in LDS: the decode runs with
     * every accumulator live, so registers are short. */
    int ex[kGRows], tk[kGRows];
#pragma unroll
    for (int r = 0; r < kGRows; ++r) {
        const RowEx x = row_expert(P, i0 + r);
        ex[r] = x.e;
        tk[r] = (int)x.tok;
        if (lane == 0) sex[grp * kGRows + r] = x.e;
    }
    /* Zero rows, and each part's columns past a narrower expert's rows. */
#pragma unroll
    for (int r = 0; r < kGRows; ++r) {
        if (ex[r] == -2) continue;
        uint16_t* yr = P.y + (i0 + r) * P.y_ld + ncol;
        if (ex[r] == -1) {
            if (lane < 16) yr[lane] = 0;
            continue;
        }
        const int fc = cls_at(P, ex[r] & ((1 << P.cshift) - 1)).fc;
        const int j = (ncol + lane) % P.fy;
        if (lane < 16 && j >= fc) yr[lane] = 0;
    }
    __syncthreads();

    constexpr uint32_t seg = 8u * B;             /* a lane segment's bytes */
    constexpr uint32_t ub = 256u * B;            /* a unit's bytes */
    const int pp = ncol / P.fy, j0 = ncol - pp * P.fy;

    /* Runs in order; every branch here is uniform over the workgroup (sex, ncol, the class). Rows
     * of another kind (a zero row, one left alone) inside a run are skipped, not a run break. */
    for (int c = 0; c < kGBlock;) {
        while (c < kGBlock && sex[c] < 0) ++c;
        if (c >= kGBlock) break;
        const int e = sex[c];
        int c1 = c + 1;
        while (c1 < kGBlock && (sex[c1] == e || sex[c1] < 0)) ++c1;

        const Cls C = cls_at(P, e & ((1 << P.cshift) - 1));
        if (j0 >= C.fc) { c = c1; continue; }    /* zeroed above */
        const int idx = e >> P.cshift;
        const uint8_t* W = C.wstr ? (const uint8_t*)C.w + (size_t)idx * (size_t)C.wstr
                                  : (const uint8_t*)C.w[idx];
        const uint8_t* S = C.sstr ? (const uint8_t*)C.s + (size_t)idx * (size_t)C.sstr
                                  : (const uint8_t*)C.s[idx];
        const int nkb = C.k / 128;
        const int wr0 = pp * C.fc + j0;          /* a multiple of 16: fc and fy are */
        const int rt = wr0 / 16;
        const int rp = rt % P.run_tiles == 0 ? rt + P.run_tiles - 1 : rt - 1;

        const Form f{ kTrellisMad, B, 0, L, 0, kRowF32, 0 };
        const uint32_t* ab = (const uint32_t*)(W + aux_off(f, C.n, C.k));
        const uint32_t A = ab[0], Bc = ab[1];
        const float* rs = (const float*)S;
        const float* cf = (const float*)(S + cf_off(f, C.n, C.k));

        /* This group's rows of the run (in registers: r is a constant once unrolled). */
        bool on[kGRows];
        bool any = false;
#pragma unroll
        for (int r = 0; r < kGRows; ++r) {
            const int rr = grp * kGRows + r;
            on[r] = rr >= c && rr < c1 && sex[rr] == e;
            any = any || on[r];
        }

        float acc[kGRows][16];
#pragma unroll
        for (int r = 0; r < kGRows; ++r)
#pragma unroll
            for (int q = 0; q < 16; ++q) acc[r][q] = 0.0f;

        for (int s0 = 0; s0 < nkb; s0 += kGroups) {
            const int ns = nkb - s0 < kGroups ? nkb - s0 : kGroups;
            /* A slab of up to kGroups / 2 blocks (K <= 512, or a short last slab) leaves half the
             * groups idle through the decode; at 2- and 3-bit codes two groups then share a block,
             * each half of its tile rows. Not at 4 to 7 bits: the second decode body pushes those
             * past 128 VGPRs on gfx906 and spills. */
            const bool split = B <= 3 && 2 * ns <= kGroups;
            const int kbl = split ? grp >> 1 : grp;
            if (kbl < ns) {
                const int kbd = s0 + kbl;
                uint32_t own[2 * B], up[2 * B];
                const uint32_t* po =
                    (const uint32_t*)(W + ((size_t)rt * nkb + kbd) * ub + lane * seg);
                const uint32_t* pu =
                    (const uint32_t*)(W + ((size_t)rp * nkb + kbd) * ub + lane * seg);
#pragma unroll
                for (uint32_t d = 0; d < 2 * B; ++d) { own[d] = po[d]; up[d] = pu[d]; }
                uint32_t* dst = &wl[kbl][0][lane];
                if constexpr (B <= 3) {
                    if (!split)
                        unit_words<B, L, 0>(own, up, A, Bc, dst, Rows16{});
                    else if ((grp & 1) == 0)
                        unit_words<B, L, 0>(own, up, A, Bc, dst, Rows8{});
                    else
                        unit_words<B, L, 8>(own, up, A, Bc, dst, Rows8{});
                } else {
                    unit_words<B, L, 0>(own, up, A, Bc, dst, Rows16{});
                }
            }
            __syncthreads();
            if (any) {
                for (int kl = 0; kl < ns; ++kl) {
                    const int kb = s0 + kl;
                    const float f_kb = cf[kb];
                    const int kk = kb * 128 + lane * 4;
                    uint32_t aw[kGRows];
                    float sa[kGRows];
#pragma unroll
                    for (int r = 0; r < kGRows; ++r) {
                        aw[r] = 0u;
                        sa[r] = 0.0f;
                        if (!on[r]) continue;
                        const long t = (long)tk[r];
                        aw[r] = *(const uint32_t*)(P.a + t * P.a_ld + kk);
                        sa[r] = __fmul_rn(P.as[t * P.as_ld + (kk >> P.a_shift)], f_kb);
                    }
#pragma unroll
                    for (int q = 0; q < 16; ++q) {
                        const uint32_t w = wl[kl][q][lane];
#pragma unroll
                        for (int r = 0; r < kGRows; ++r) {
                            if (!on[r]) continue;
                            const int d = dot4_ss(w, aw[r], 0);
                            acc[r][q] = __fadd_rn(acc[r][q], __fmul_rn((float)d, sa[r]));
                        }
                    }
                }
            }
            __syncthreads();
        }

        /* Every group takes part in the shuffles, whether or not it holds a row of the run, so
         * the two groups of a 64-lane wave never diverge around one. */
#pragma unroll
        for (int r = 0; r < kGRows; ++r) {
            int q;
            const float sum = sum16x32(acc[r], lane, q);
            if (on[r] && (lane & 1) == 0)
                P.y[(i0 + r) * P.y_ld + ncol + q] = gen_f2bf(__fmul_rn(sum, rs[wr0 + q]));
        }
        c = c1;
    }
}

/* The default for prefill-shaped calls (RADIANCE_MOE_IQR_EXACT=1 restores the grouped kernel):
 * the call as a register-tiled GEMM, the shape of libv20's dense iqr_tiled_kernel. A workgroup
 * takes kGBlock sorted rows and kTiledCols output columns (eight 16-row weight tiles). For each
 * run of its rows that share an expert, and each 128-K block, group g decodes tile g into LDS as
 * packed int8 while the run's activation bytes are staged beside it; then thread (tr, tc) forms
 * the exact int32 dot of the whole block for rows tr and tr + 16 against columns tc + 16 j, 32
 * dot4s an output, and folds it once: acc + (float)sub * (a_scale * fold). That is libv20's
 * chain, not moe_iqr_kernel's: there each lane scales its own four-column dot and the 32 lanes
 * are summed in f32 at the end, so the outputs differ in the last bits (the block sum here is
 * exact). With RADIANCE_MOE_IQR_EXACT=1 the grouped kernel above serves these calls exactly as
 * it did before this became the default (RADIANCE_MOE_IQR_TILED, the old opt-in, is no longer
 * read). Decode-shaped calls (fewer sorted rows than experts) never take it.
 * shortcut: an environment gate kept so the exact path can be compared against; remove it with
 * the grouped prefill kernel once nothing needs that comparison. */
constexpr int kTiledCols = 8 * 16;
constexpr int kTiledPad = 33;            /* 32 words (128 bytes) and one bank of padding */

bool moe_tiled_on() {
    static const bool on = [] {
        const char* v = std::getenv("RADIANCE_MOE_IQR_EXACT");
        return !(v && !std::strcmp(v, "1"));
    }();
    return on;
}

/* The lane's weight words of tile rows Q of one unit into dst[Q * kTiledPad]. */
template <uint32_t B, uint32_t L, uint32_t... Q>
__device__ __forceinline__ void unit_words_padded(const uint32_t (&own)[2 * B],
                                                  const uint32_t (&up)[2 * B], uint32_t A,
                                                  uint32_t Bc, uint32_t* dst,
                                                  std::integer_sequence<uint32_t, Q...>) {
    ((dst[Q * kTiledPad] = weight_word<B, L, Q>(own, up, A, Bc)), ...);
}

template <uint32_t B, uint32_t L>
__global__ __launch_bounds__(kGroups * 32, 2) void moe_iqr_tiled_kernel(MoeP P) {
    static_assert(kGroups == 8 && kGBlock == 32, "eight tiles a workgroup, rows tr and tr + 16");
    __shared__ uint32_t sA[kGBlock][kTiledPad];      /* the run's activation words of a block */
    __shared__ uint32_t sB[kTiledCols][kTiledPad];   /* eight decoded tiles of a block */
    __shared__ int sex[kGBlock], stk[kGBlock];       /* each row's expert and activation row */
    const int tid = threadIdx.x, lane = tid & 31, grp = tid >> 5;
    const int tr = tid >> 4, tc = tid & 15;
    const long ib = (long)blockIdx.x * kGBlock;
    const int ncol0 = (int)blockIdx.y * kTiledCols;

    if (tid < kGBlock) {
        const RowEx x = row_expert(P, ib + tid);
        sex[tid] = x.e;
        stk[tid] = (int)x.tok;
    }
    __syncthreads();
    /* Zero rows, and each part's columns past a narrower expert's rows: row tid / 8, sixteen
     * columns a thread. */
    {
        const int r = tid >> 3, e = sex[r];
        if (e != -2) {
            uint16_t* yr = P.y + (ib + r) * P.y_ld;
            const int fc = e >= 0 ? cls_at(P, e & ((1 << P.cshift) - 1)).fc : 0;
            for (int u = 0; u < 16; ++u) {
                const int c = ncol0 + (tid & 7) * 16 + u;
                if (c < P.N && (e == -1 || c % P.fy >= fc)) yr[c] = 0;
            }
        }
    }

    constexpr uint32_t seg = 8u * B;             /* a lane segment's bytes */
    constexpr uint32_t ub = 256u * B;            /* a unit's bytes */

    for (int c = 0; c < kGBlock;) {
        while (c < kGBlock && sex[c] < 0) ++c;
        if (c >= kGBlock) break;
        const int e = sex[c];
        int c1 = c + 1;
        while (c1 < kGBlock && (sex[c1] == e || sex[c1] < 0)) ++c1;

        const Cls C = cls_at(P, e & ((1 << P.cshift) - 1));
        const int idx = e >> P.cshift;
        const uint8_t* W = C.wstr ? (const uint8_t*)C.w + (size_t)idx * (size_t)C.wstr
                                  : (const uint8_t*)C.w[idx];
        const uint8_t* S = C.sstr ? (const uint8_t*)C.s + (size_t)idx * (size_t)C.sstr
                                  : (const uint8_t*)C.s[idx];
        const int nkb = C.k / 128;
        const Form f{ kTrellisMad, B, 0, L, 0, kRowF32, 0 };
        const uint32_t* ab = (const uint32_t*)(W + aux_off(f, C.n, C.k));
        const uint32_t A = ab[0], Bc = ab[1];
        const float* rs = (const float*)S;
        const float* cf = (const float*)(S + cf_off(f, C.n, C.k));

        /* Tile j's first weight row, or -1 where the tile is past N or past this expert's rows
         * of its part (zeroed above). */
        auto tile_row = [&](int j) {
            const int ncol = ncol0 + 16 * j;
            if (ncol >= P.N) return -1;
            const int pp = ncol / P.fy, j0 = ncol - pp * P.fy;
            return j0 < C.fc ? pp * C.fc + j0 : -1;
        };
        /* This group's tile to decode. */
        const int dw = tile_row(grp);
        const int drt = dw >= 0 ? dw / 16 : 0;
        const int drp = drt % P.run_tiles == 0 ? drt + P.run_tiles - 1 : drt - 1;
        /* This thread's rows of the run. */
        bool on[2];
        int tko[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int rr = tr + 16 * i;
            on[i] = rr >= c && rr < c1 && sex[rr] == e;
            tko[i] = stk[rr];
        }
        /* The staging thread's row (tid / 8) and its four words of the block. */
        const int sr = tid >> 3, sw = (tid & 7) * 4;
        const bool son = sr >= c && sr < c1 && sex[sr] == e;
        const int8_t* srow = P.a + (long)stk[sr] * P.a_ld;

        float acc[2][8];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;

        for (int kb = 0; kb < nkb; ++kb) {
#pragma unroll
            for (int w = 0; w < 4; ++w)
                sA[sr][sw + w] = son ? *(const uint32_t*)(srow + kb * 128 + (sw + w) * 4) : 0u;
            if (dw >= 0) {
                uint32_t own[2 * B], up[2 * B];
                const uint32_t* po =
                    (const uint32_t*)(W + ((size_t)drt * nkb + kb) * ub + lane * seg);
                const uint32_t* pu =
                    (const uint32_t*)(W + ((size_t)drp * nkb + kb) * ub + lane * seg);
#pragma unroll
                for (uint32_t d = 0; d < 2 * B; ++d) { own[d] = po[d]; up[d] = pu[d]; }
                unit_words_padded<B, L>(own, up, A, Bc, &sB[grp * 16][lane], Rows16{});
            } else {
#pragma unroll
                for (int q = 0; q < 16; ++q) sB[grp * 16 + q][lane] = 0u;
            }
            __syncthreads();

            int sub[2][8];
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) sub[i][j] = 0;
            if (on[0] || on[1]) {
#pragma unroll 4
                for (int kc = 0; kc < 32; ++kc) {
                    const uint32_t a0 = sA[tr][kc], a1 = sA[tr + 16][kc];
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const uint32_t w = sB[16 * j + tc][kc];
                        sub[0][j] = dot4_ss(w, a0, sub[0][j]);
                        sub[1][j] = dot4_ss(w, a1, sub[1][j]);
                    }
                }
                const float f_kb = cf[kb];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    if (!on[i]) continue;
                    const float sa =
                        __fmul_rn(P.as[(long)tko[i] * P.as_ld + ((kb * 128) >> P.a_shift)], f_kb);
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        acc[i][j] = __fadd_rn(acc[i][j], __fmul_rn((float)sub[i][j], sa));
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int wr = tile_row(j);
            if (wr < 0) continue;
            const float r = rs[wr + tc];
#pragma unroll
            for (int i = 0; i < 2; ++i)
                if (on[i])
                    P.y[(ib + tr + 16 * i) * P.y_ld + ncol0 + 16 * j + tc] =
                        gen_f2bf(__fmul_rn(acc[i][j], r));
        }
        c = c1;
    }
}

/* Opt-in (RADIANCE_MOE_IQR_EXPERT=1), prefill-shaped calls only: the tiled kernel's arithmetic with
 * the work cut by expert instead of by sorted-row block. moe_iqr_tiled_kernel decodes a unit once
 * per run of one expert inside its 32-row block, so an expert whose rows straddle blocks is decoded
 * once per block it touches: about n_expert + T / 32 decodes a column tile, against n_expert at
 * the least. Here workgroup x < n_expert takes expert x's rows off[x] .. off[x + 1] in passes of
 * kERows, each pass decoding the unit once for all its rows, so a tile is decoded
 * sum_e ceil(rows_e / kERows) times. The per-(row, 128-K block) int32 sum and its fold are the
 * tiled kernel's, in the same order, so the output is bit-identical to it. Workgroups past
 * n_expert zero the rows at or past off[n_expert] (the tiled kernel's e == -1 rows outside any
 * expert); a dropped slot or a row past AR inside an expert's range is zeroed by that expert.
 * shortcut: an environment gate while it is compared against the tiled kernel; make it the
 * default (or drop it) once the prefill benches settle. */
constexpr int kERows = 64;

bool moe_expert_on() {
    static const bool on = [] {
        const char* v = std::getenv("RADIANCE_MOE_IQR_EXPERT");
        return v && !std::strcmp(v, "1");
    }();
    return on;
}

/* One 128-K block of a pass for this thread's first RI row slots (tr + 16 i) and eight columns:
 * the exact int32 sums and their fold, in moe_iqr_expert_kernel's order, so a narrower RI changes
 * nothing for the slots it keeps. A pass of nr rows needs RI = ceil(nr / 16) (rows past nr are not
 * stored); the RI = 4 form is the whole kERows pass. */
template <int RI>
__device__ __forceinline__ void expert_pass_dot(const uint32_t (&sA)[kERows][kTiledPad],
                                                const uint32_t (&sB)[kTiledCols][kTiledPad],
                                                int tr, int tc, const bool (&on)[4],
                                                const int (&tko)[4], const MoeP& P, int kb,
                                                float f_kb, float (&acc)[4][8]) {
    int sub[RI][8];
#pragma unroll
    for (int i = 0; i < RI; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) sub[i][j] = 0;
#pragma unroll 4
    for (int kc = 0; kc < 32; ++kc) {
        uint32_t a[RI];
#pragma unroll
        for (int i = 0; i < RI; ++i) a[i] = sA[tr + 16 * i][kc];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t w = sB[16 * j + tc][kc];
#pragma unroll
            for (int i = 0; i < RI; ++i) sub[i][j] = dot4_ss(w, a[i], sub[i][j]);
        }
    }
#pragma unroll
    for (int i = 0; i < RI; ++i) {
        if (!on[i]) continue;
        const float sa = __fmul_rn(P.as[(long)tko[i] * P.as_ld + ((kb * 128) >> P.a_shift)], f_kb);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = __fadd_rn(acc[i][j], __fmul_rn((float)sub[i][j], sa));
    }
}

template <uint32_t B, uint32_t L>
__global__ __launch_bounds__(kGroups * 32, 2) void moe_iqr_expert_kernel(MoeP P) {
    static_assert(kGroups == 8 && kERows == 64, "eight tiles a workgroup, rows tr + 16 i");
    __shared__ uint32_t sA[kERows][kTiledPad];       /* a pass's activation words of a block */
    __shared__ uint32_t sB[kTiledCols][kTiledPad];   /* eight decoded tiles of a block */
    __shared__ int stk[kERows], sval[kERows];        /* each row's activation row, and if it is live */
    const int tid = threadIdx.x, lane = tid & 31, grp = tid >> 5;
    const int tr = tid >> 4, tc = tid & 15;
    const int ncol0 = (int)blockIdx.y * kTiledCols;
    const int bx = (int)blockIdx.x;

    const int nwe = P.n_expert * P.epar;
    if (bx >= nwe) {
        /* Rows off[n_expert] .. T - 1 of this workgroup's kERows: zero, as the tiled kernel does. */
        const long i = (long)(bx - nwe) * kERows + (tid >> 2);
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
    /* Workgroup (e, p) takes passes p, p + epar, ... of expert e, so a hot expert's passes run on
     * epar workgroups at once; each row is still one pass's, summed in the same order. */
    const int e = bx % P.n_expert, p0 = bx / P.n_expert;
    const long lo = P.off[e], hi = P.off[e + 1];
    if (hi - lo < P.rmin || hi - lo > P.rmax) return;   /* the other launch's expert */
    if (lo + (long)p0 * kERows >= hi) return;

    const Cls C = cls_at(P, e & ((1 << P.cshift) - 1));
    const int idx = e >> P.cshift;
    const uint8_t* W = C.wstr ? (const uint8_t*)C.w + (size_t)idx * (size_t)C.wstr
                              : (const uint8_t*)C.w[idx];
    const uint8_t* S = C.sstr ? (const uint8_t*)C.s + (size_t)idx * (size_t)C.sstr
                              : (const uint8_t*)C.s[idx];
    const int nkb = C.k / 128;
    const Form f{ kTrellisMad, B, 0, L, 0, kRowF32, 0 };
    const uint32_t* ab = (const uint32_t*)(W + aux_off(f, C.n, C.k));
    const uint32_t A = ab[0], Bc = ab[1];
    const float* rs = (const float*)S;
    const float* cf = (const float*)(S + cf_off(f, C.n, C.k));
    constexpr uint32_t seg = 8u * B;
    constexpr uint32_t ub = 256u * B;

    auto tile_row = [&](int j) {
        const int ncol = ncol0 + 16 * j;
        if (ncol >= P.N) return -1;
        const int pp = ncol / P.fy, j0 = ncol - pp * P.fy;
        return j0 < C.fc ? pp * C.fc + j0 : -1;
    };
    const int dw = tile_row(grp);
    const int drt = dw >= 0 ? dw / 16 : 0;
    const int drp = drt % P.run_tiles == 0 ? drt + P.run_tiles - 1 : drt - 1;

    for (long base = lo + (long)p0 * kERows; base < hi; base += (long)P.epar * kERows) {
        const int nr = (int)(hi - base < kERows ? hi - base : kERows);
        if (tid < kERows) {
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

        /* The next block's weight words and activation words are loaded into registers before
         * this block's dot products, so their latency hides behind the compute (at two workgroups
         * a CU nothing else does). Same values, same order: bit-identical. */
        uint32_t own[2 * B], up[2 * B], av[8];
        auto load_kb = [&](int kb) {
#pragma unroll
            for (int w = 0; w < 8; ++w)
                av[w] = son ? *(const uint32_t*)(srow + kb * 128 + (sw + w) * 4) : 0u;
            if (dw >= 0) {
                const uint32_t* po =
                    (const uint32_t*)(W + ((size_t)drt * nkb + kb) * ub + lane * seg);
                const uint32_t* pu =
                    (const uint32_t*)(W + ((size_t)drp * nkb + kb) * ub + lane * seg);
#pragma unroll
                for (uint32_t d = 0; d < 2 * B; ++d) { own[d] = po[d]; up[d] = pu[d]; }
            }
        };
        load_kb(0);
        for (int kb = 0; kb < nkb; ++kb) {
#pragma unroll
            for (int w = 0; w < 8; ++w) sA[sr][sw + w] = av[w];
            if (dw >= 0) {
                unit_words_padded<B, L>(own, up, A, Bc, &sB[grp * 16][lane], Rows16{});
            } else {
#pragma unroll
                for (int q = 0; q < 16; ++q) sB[grp * 16 + q][lane] = 0u;
            }
            __syncthreads();
            if (kb + 1 < nkb) load_kb(kb + 1);

            if (any) {
                /* Only the pass's live row slots: rows tr + 16 i past nr are never stored. */
                const float f_kb = cf[kb];
                if (nr <= 16)
                    expert_pass_dot<1>(sA, sB, tr, tc, on, tko, P, kb, f_kb, acc);
                else if (nr <= 32)
                    expert_pass_dot<2>(sA, sB, tr, tc, on, tko, P, kb, f_kb, acc);
                else
                    expert_pass_dot<4>(sA, sB, tr, tc, on, tko, P, kb, f_kb, acc);
            }
            __syncthreads();
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = ncol0 + 16 * j + tc;
            if (col >= P.N) continue;
            const int wr = tile_row(j);
            const float r = wr >= 0 ? rs[wr + tc] : 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int rr = tr + 16 * i;
                if (rr < nr)
                    P.y[(base + rr) * P.y_ld + col] =
                        on[i] && wr >= 0 ? gen_f2bf(__fmul_rn(acc[i][j], r)) : (uint16_t)0;
            }
        }
        __syncthreads();   /* stk / sval are rewritten by the next pass */
    }
}

/* RADIANCE_MOE_EXPERT_R32=1 (off by default): moe_iqr_expert_kernel with 32-row passes, so a
 * thread holds 2 x 8 sums instead of 4 x 8 and the kernel fits three waves a SIMD (and three
 * workgroups a CU: 21.5 KiB of tiles) without the expert kernel's spills. It was measured
 * register-bound on gfx906: at 64-K steps more occupancy lost to the spills it cost. An expert
 * past 32 rows decodes twice as often. Same per-(row, block) int32 sums and fold: bit-identical.
 * shortcut: an environment gate until it is measured against the expert kernel. */
constexpr int kR32Rows = 32;

bool moe_expert_r32_on() {
    static const bool on = [] {
        const char* v = std::getenv("RADIANCE_MOE_EXPERT_R32");
        return v && !std::strcmp(v, "1");
    }();
    return on;
}

template <int RI>
__device__ __forceinline__ void expert_r32_dot(const uint32_t (&sA)[kR32Rows][kTiledPad],
                                               const uint32_t (&sB)[kTiledCols][kTiledPad],
                                               int tr, int tc, const bool (&on)[2],
                                               const int (&tko)[2], const MoeP& P, int kb,
                                               float f_kb, float (&acc)[2][8]) {
    int sub[RI][8];
#pragma unroll
    for (int i = 0; i < RI; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) sub[i][j] = 0;
#pragma unroll 4
    for (int kc = 0; kc < 32; ++kc) {
        uint32_t a[RI];
#pragma unroll
        for (int i = 0; i < RI; ++i) a[i] = sA[tr + 16 * i][kc];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t w = sB[16 * j + tc][kc];
#pragma unroll
            for (int i = 0; i < RI; ++i) sub[i][j] = dot4_ss(w, a[i], sub[i][j]);
        }
    }
#pragma unroll
    for (int i = 0; i < RI; ++i) {
        if (!on[i]) continue;
        const float sa = __fmul_rn(P.as[(long)tko[i] * P.as_ld + ((kb * 128) >> P.a_shift)], f_kb);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = __fadd_rn(acc[i][j], __fmul_rn((float)sub[i][j], sa));
    }
}

template <uint32_t B, uint32_t L>
__global__ __launch_bounds__(kGroups * 32) __attribute__((amdgpu_waves_per_eu(3, 3)))
void moe_iqr_expert_r32_kernel(MoeP P) {
    static_assert(kGroups == 8, "eight tiles a workgroup, rows tr and tr + 16");
    __shared__ uint32_t sA[kR32Rows][kTiledPad];       /* a pass's activation words of a block */
    __shared__ uint32_t sB[kTiledCols][kTiledPad];   /* eight decoded tiles of a block */
    __shared__ int stk[kR32Rows], sval[kR32Rows];        /* each row's activation row, and if it is live */
    const int tid = threadIdx.x, lane = tid & 31, grp = tid >> 5;
    const int tr = tid >> 4, tc = tid & 15;
    const int ncol0 = (int)blockIdx.y * kTiledCols;
    const int bx = (int)blockIdx.x;

    const int nwe = P.n_expert * P.epar;
    if (bx >= nwe) {
        /* Rows off[n_expert] .. T - 1 of this workgroup's kR32Rows: zero, as the tiled kernel does. */
        const long i = (long)(bx - nwe) * kR32Rows + (tid >> 3);
        const long hi = P.off[P.n_expert];
        if (i < P.T && i >= hi && i >= P.off[0]) {
            uint16_t* yr = P.y + i * P.y_ld;
            for (int u = 0; u < 16; ++u) {
                const int c = ncol0 + (tid & 7) * 16 + u;
                if (c < P.N) yr[c] = 0;
            }
        }
        return;
    }
    /* Workgroup (e, p) takes passes p, p + epar, ... of expert e, so a hot expert's passes run on
     * epar workgroups at once; each row is still one pass's, summed in the same order. */
    const int e = bx % P.n_expert, p0 = bx / P.n_expert;
    const long lo = P.off[e], hi = P.off[e + 1];
    if (hi - lo < P.rmin || hi - lo > P.rmax) return;   /* the other launch's expert */
    if (lo + (long)p0 * kR32Rows >= hi) return;

    const Cls C = cls_at(P, e & ((1 << P.cshift) - 1));
    const int idx = e >> P.cshift;
    const uint8_t* W = C.wstr ? (const uint8_t*)C.w + (size_t)idx * (size_t)C.wstr
                              : (const uint8_t*)C.w[idx];
    const uint8_t* S = C.sstr ? (const uint8_t*)C.s + (size_t)idx * (size_t)C.sstr
                              : (const uint8_t*)C.s[idx];
    const int nkb = C.k / 128;
    const Form f{ kTrellisMad, B, 0, L, 0, kRowF32, 0 };
    const uint32_t* ab = (const uint32_t*)(W + aux_off(f, C.n, C.k));
    const uint32_t A = ab[0], Bc = ab[1];
    const float* rs = (const float*)S;
    const float* cf = (const float*)(S + cf_off(f, C.n, C.k));
    constexpr uint32_t seg = 8u * B;
    constexpr uint32_t ub = 256u * B;

    auto tile_row = [&](int j) {
        const int ncol = ncol0 + 16 * j;
        if (ncol >= P.N) return -1;
        const int pp = ncol / P.fy, j0 = ncol - pp * P.fy;
        return j0 < C.fc ? pp * C.fc + j0 : -1;
    };
    const int dw = tile_row(grp);
    const int drt = dw >= 0 ? dw / 16 : 0;
    const int drp = drt % P.run_tiles == 0 ? drt + P.run_tiles - 1 : drt - 1;

    for (long base = lo + (long)p0 * kR32Rows; base < hi; base += (long)P.epar * kR32Rows) {
        const int nr = (int)(hi - base < kR32Rows ? hi - base : kR32Rows);
        if (tid < kR32Rows) {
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

        bool on[2];
        int tko[2];
        bool any = false;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            on[i] = sval[tr + 16 * i] != 0;
            tko[i] = stk[tr + 16 * i];
            any = any || on[i];
        }
        const int sr = tid >> 3, sw = (tid & 7) * 4;
        const bool son = sval[sr] != 0;
        const int8_t* srow = P.a + (long)stk[sr] * P.a_ld;

        float acc[2][8];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;

        /* The next block's weight words and activation words are loaded into registers before
         * this block's dot products, so their latency hides behind the compute (at two workgroups
         * a CU nothing else does). Same values, same order: bit-identical. */
        uint32_t own[2 * B], up[2 * B], av[4];
        auto load_kb = [&](int kb) {
#pragma unroll
            for (int w = 0; w < 4; ++w)
                av[w] = son ? *(const uint32_t*)(srow + kb * 128 + (sw + w) * 4) : 0u;
            if (dw >= 0) {
                const uint32_t* po =
                    (const uint32_t*)(W + ((size_t)drt * nkb + kb) * ub + lane * seg);
                const uint32_t* pu =
                    (const uint32_t*)(W + ((size_t)drp * nkb + kb) * ub + lane * seg);
#pragma unroll
                for (uint32_t d = 0; d < 2 * B; ++d) { own[d] = po[d]; up[d] = pu[d]; }
            }
        };
        load_kb(0);
        for (int kb = 0; kb < nkb; ++kb) {
#pragma unroll
            for (int w = 0; w < 4; ++w) sA[sr][sw + w] = av[w];
            if (dw >= 0) {
                unit_words_padded<B, L>(own, up, A, Bc, &sB[grp * 16][lane], Rows16{});
            } else {
#pragma unroll
                for (int q = 0; q < 16; ++q) sB[grp * 16 + q][lane] = 0u;
            }
            __syncthreads();
            if (kb + 1 < nkb) load_kb(kb + 1);

            if (any) {
                /* Only the pass's live row slots: rows tr + 16 i past nr are never stored. */
                const float f_kb = cf[kb];
                if (nr <= 16)
                    expert_r32_dot<1>(sA, sB, tr, tc, on, tko, P, kb, f_kb, acc);
                else
                    expert_r32_dot<2>(sA, sB, tr, tc, on, tko, P, kb, f_kb, acc);
            }
            __syncthreads();
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = ncol0 + 16 * j + tc;
            if (col >= P.N) continue;
            const int wr = tile_row(j);
            const float r = wr >= 0 ? rs[wr + tc] : 0.0f;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int rr = tr + 16 * i;
                if (rr < nr)
                    P.y[(base + rr) * P.y_ld + col] =
                        on[i] && wr >= 0 ? gen_f2bf(__fmul_rn(acc[i][j], r)) : (uint16_t)0;
            }
        }
        __syncthreads();   /* stk / sval are rewritten by the next pass */
    }
}

/* RADIANCE_MOE_EXPERT_H64=2|3 (off by default): moe_iqr_expert_kernel's work with K staged 64
 * values a step instead of 128, so a workgroup's LDS is 13.6 KiB instead of 26.1 and three fit a
 * CU (the value is the waves a SIMD the kernel is compiled for: 3 lets three workgroups a CU run,
 * 2 keeps two and shows the step change alone). Each 32-thread group still decodes one 16-row
 * tile, now as two row halves x sixteen K words a step, so every thread decodes in every step.
 * The per-(row, 128-K block) int32 sums run across the block's two steps and are folded once, in
 * the expert kernel's order: bit-identical.
 * shortcut: an environment gate until it is measured against the expert kernel. */
constexpr int kH64Pad = 17;              /* 16 words (64 bytes) and one bank of padding */

int moe_expert_h64() {
    static const int v = [] {
        const char* e = std::getenv("RADIANCE_MOE_EXPERT_H64");
        const int n = e ? std::atoi(e) : 0;
        return n == 2 || n == 3 ? n : 0;
    }();
    return v;
}

/* The lane's weight words of tile rows O + Q of one unit into dst[(O + Q) * kH64Pad]. */
template <uint32_t B, uint32_t L, uint32_t O, uint32_t... Q>
__device__ __forceinline__ void unit_words_h64(const uint32_t (&own)[2 * B],
                                               const uint32_t (&up)[2 * B], uint32_t A,
                                               uint32_t Bc, uint32_t* dst,
                                               std::integer_sequence<uint32_t, Q...>) {
    ((dst[(O + Q) * kH64Pad] = weight_word<B, L, O + Q>(own, up, A, Bc)), ...);
}

/* One 64-K step's int32 sums for this thread's first RI row slots and eight columns. */
template <int RI>
__device__ __forceinline__ void expert_h64_dot(const uint32_t (&sA)[kERows][kH64Pad],
                                               const uint32_t (&sB)[kTiledCols][kH64Pad],
                                               int tr, int tc, int (&sub)[4][8]) {
#pragma unroll 4
    for (int kc = 0; kc < 16; ++kc) {
        uint32_t a[RI];
#pragma unroll
        for (int i = 0; i < RI; ++i) a[i] = sA[tr + 16 * i][kc];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t w = sB[16 * j + tc][kc];
#pragma unroll
            for (int i = 0; i < RI; ++i) sub[i][j] = dot4_ss(w, a[i], sub[i][j]);
        }
    }
}

template <uint32_t B, uint32_t L>
__device__ __forceinline__ void expert_h64_body(MoeP P) {
    static_assert(kGroups == 8 && kERows == 64, "eight tiles a workgroup, rows tr + 16 i");
    __shared__ uint32_t sA[kERows][kH64Pad];         /* a pass's activation words of a step */
    __shared__ uint32_t sB[kTiledCols][kH64Pad];     /* eight decoded tiles of a step */
    __shared__ int stk[kERows], sval[kERows];
    const int tid = threadIdx.x, grp = tid >> 5;
    const int rh = (tid >> 4) & 1, l16 = tid & 15;   /* decode: the tile's row half, the K word */
    const int tr = tid >> 4, tc = tid & 15;
    const int ncol0 = (int)blockIdx.y * kTiledCols;
    const int bx = (int)blockIdx.x;

    const int nwe = P.n_expert * P.epar;
    if (bx >= nwe) {
        const long i = (long)(bx - nwe) * kERows + (tid >> 2);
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
    const int e = bx % P.n_expert, p0 = bx / P.n_expert;
    const long lo = P.off[e], hi = P.off[e + 1];
    if (hi - lo < P.rmin || hi - lo > P.rmax) return;
    if (lo + (long)p0 * kERows >= hi) return;

    const Cls C = cls_at(P, e & ((1 << P.cshift) - 1));
    const int idx = e >> P.cshift;
    const uint8_t* W = C.wstr ? (const uint8_t*)C.w + (size_t)idx * (size_t)C.wstr
                              : (const uint8_t*)C.w[idx];
    const uint8_t* S = C.sstr ? (const uint8_t*)C.s + (size_t)idx * (size_t)C.sstr
                              : (const uint8_t*)C.s[idx];
    const int nkb = C.k / 128;
    const Form f{ kTrellisMad, B, 0, L, 0, kRowF32, 0 };
    const uint32_t* ab = (const uint32_t*)(W + aux_off(f, C.n, C.k));
    const uint32_t A = ab[0], Bc = ab[1];
    const float* rs = (const float*)S;
    const float* cf = (const float*)(S + cf_off(f, C.n, C.k));
    constexpr uint32_t seg = 8u * B;
    constexpr uint32_t ub = 256u * B;

    auto tile_row = [&](int j) {
        const int ncol = ncol0 + 16 * j;
        if (ncol >= P.N) return -1;
        const int pp = ncol / P.fy, j0 = ncol - pp * P.fy;
        return j0 < C.fc ? pp * C.fc + j0 : -1;
    };
    const int dw = tile_row(grp);
    const int drt = dw >= 0 ? dw / 16 : 0;
    const int drp = drt % P.run_tiles == 0 ? drt + P.run_tiles - 1 : drt - 1;
    const int nst = 2 * nkb;

    for (long base = lo + (long)p0 * kERows; base < hi; base += (long)P.epar * kERows) {
        const int nr = (int)(hi - base < kERows ? hi - base : kERows);
        if (tid < kERows) {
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
        /* Staging: a row's sixteen words of a step are four threads' four. */
        const int sr = tid >> 2, sw = (tid & 3) * 4;
        const bool son = sval[sr] != 0;
        const int8_t* srow = P.a + (long)stk[sr] * P.a_ld;

        float acc[4][8];
        int sub[4][8];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j) { acc[i][j] = 0.0f; sub[i][j] = 0; }

        /* Step s = 2 kb + h. Its loads are issued a step ahead, into registers. */
        uint32_t own[2 * B], up[2 * B], av[4];
        auto load_st = [&](int s) {
            const int kb = s >> 1, h = s & 1;
#pragma unroll
            for (int w = 0; w < 4; ++w)
                av[w] = son ? *(const uint32_t*)(srow + kb * 128 + h * 64 + (sw + w) * 4) : 0u;
            if (dw >= 0) {
                const int lane = 16 * h + l16;
                const uint32_t* po =
                    (const uint32_t*)(W + ((size_t)drt * nkb + kb) * ub + lane * seg);
                const uint32_t* pu =
                    (const uint32_t*)(W + ((size_t)drp * nkb + kb) * ub + lane * seg);
#pragma unroll
                for (uint32_t d = 0; d < 2 * B; ++d) { own[d] = po[d]; up[d] = pu[d]; }
            }
        };
        load_st(0);
        for (int s = 0; s < nst; ++s) {
            const int kb = s >> 1, h = s & 1;
#pragma unroll
            for (int w = 0; w < 4; ++w) sA[sr][sw + w] = av[w];
            if (dw >= 0) {
                if (rh == 0)
                    unit_words_h64<B, L, 0>(own, up, A, Bc, &sB[grp * 16][l16], Rows8{});
                else
                    unit_words_h64<B, L, 8>(own, up, A, Bc, &sB[grp * 16][l16], Rows8{});
            } else {
#pragma unroll
                for (int q = 0; q < 8; ++q) sB[grp * 16 + rh * 8 + q][l16] = 0u;
            }
            __syncthreads();
            if (s + 1 < nst) load_st(s + 1);

            if (any) {
                /* Only the pass's live row slots: rows tr + 16 i past nr are never stored. */
                if (nr <= 16)
                    expert_h64_dot<1>(sA, sB, tr, tc, sub);
                else if (nr <= 32)
                    expert_h64_dot<2>(sA, sB, tr, tc, sub);
                else
                    expert_h64_dot<4>(sA, sB, tr, tc, sub);
                if (h == 1) {
                    /* The block's exact sums, folded once in the expert kernel's order. */
                    const float f_kb = cf[kb];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (on[i]) {
                            const float sa = __fmul_rn(
                                P.as[(long)tko[i] * P.as_ld + ((kb * 128) >> P.a_shift)], f_kb);
#pragma unroll
                            for (int j = 0; j < 8; ++j)
                                acc[i][j] = __fadd_rn(acc[i][j], __fmul_rn((float)sub[i][j], sa));
                        }
#pragma unroll
                        for (int j = 0; j < 8; ++j) sub[i][j] = 0;
                    }
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = ncol0 + 16 * j + tc;
            if (col >= P.N) continue;
            const int wr = tile_row(j);
            const float r = wr >= 0 ? rs[wr + tc] : 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int rr = tr + 16 * i;
                if (rr < nr)
                    P.y[(base + rr) * P.y_ld + col] =
                        on[i] && wr >= 0 ? gen_f2bf(__fmul_rn(acc[i][j], r)) : (uint16_t)0;
            }
        }
        __syncthreads();   /* stk / sval are rewritten by the next pass */
    }
}

template <uint32_t B, uint32_t L>
__global__ __launch_bounds__(kGroups * 32) __attribute__((amdgpu_waves_per_eu(2, 2)))
void moe_iqr_expert_h64w2_kernel(MoeP P) { expert_h64_body<B, L>(P); }

template <uint32_t B, uint32_t L>
__global__ __launch_bounds__(kGroups * 32) __attribute__((amdgpu_waves_per_eu(3, 3)))
void moe_iqr_expert_h64w3_kernel(MoeP P) { expert_h64_body<B, L>(P); }

/* RADIANCE_MOE_EXPERT_1W=1 (with RADIANCE_MOE_IQR_EXPERT=1; off by default): moe_iqr_expert_kernel's
 * work in one-wave workgroups, two column tiles (32 columns) and kW1Rows rows a pass. gfx906 has no
 * back-off barrier, so the compiler puts s_waitcnt vmcnt(0) before every s_barrier, draining the
 * next block's prefetch at the end of each 128-K block; a workgroup of one wave needs no s_barrier
 * (its __syncthreads lower to LDS waits only), so block kb + 1's loads fly during block kb's dot.
 * Same per-(row, block) int32 sums and fold order as the expert kernel: bit-identical.
 * shortcut: an environment gate while it is measured against the expert kernel. */
constexpr int kW1Rows = 32;
constexpr int kW1Cols = 2 * 16;

bool moe_expert_1w_on() {
    static const bool on = [] {
        const char* v = std::getenv("RADIANCE_MOE_EXPERT_1W");
        return v && !std::strcmp(v, "1");
    }();
    return on;
}

/* One 128-K block for this thread's first RI row slots (tr + 4 i) and two columns (16 j + tc). */
template <int RI>
__device__ __forceinline__ void expert1w_pass_dot(const uint32_t (&sA)[kW1Rows][kTiledPad],
                                                  const uint32_t (&sB)[kW1Cols][kTiledPad],
                                                  int tr, int tc, const bool (&on)[8],
                                                  const int (&tko)[8], const MoeP& P, int kb,
                                                  float f_kb, float (&acc)[8][2]) {
    int sub[RI][2];
#pragma unroll
    for (int i = 0; i < RI; ++i) { sub[i][0] = 0; sub[i][1] = 0; }
#pragma unroll 4
    for (int kc = 0; kc < 32; ++kc) {
        uint32_t a[RI];
#pragma unroll
        for (int i = 0; i < RI; ++i) a[i] = sA[tr + 4 * i][kc];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint32_t w = sB[16 * j + tc][kc];
#pragma unroll
            for (int i = 0; i < RI; ++i) sub[i][j] = dot4_ss(w, a[i], sub[i][j]);
        }
    }
#pragma unroll
    for (int i = 0; i < RI; ++i) {
        if (!on[i]) continue;
        const float sa = __fmul_rn(P.as[(long)tko[i] * P.as_ld + ((kb * 128) >> P.a_shift)], f_kb);
#pragma unroll
        for (int j = 0; j < 2; ++j) acc[i][j] = __fadd_rn(acc[i][j], __fmul_rn((float)sub[i][j], sa));
    }
}

template <uint32_t B, uint32_t L>
__global__ __launch_bounds__(64) __attribute__((amdgpu_waves_per_eu(2, 2))) void moe_iqr_expert1w_kernel(MoeP P) {
    __shared__ uint32_t sA[kW1Rows][kTiledPad];
    __shared__ uint32_t sB[kW1Cols][kTiledPad];
    __shared__ int stk[kW1Rows], sval[kW1Rows];
    const int tid = threadIdx.x, lane = tid & 31, grp = tid >> 5;
    const int tr = tid >> 4, tc = tid & 15;
    const int ncol0 = (int)blockIdx.y * kW1Cols;
    const int bx = (int)blockIdx.x;

    const int nwe = P.n_expert * P.epar;
    if (bx >= nwe) {
        const long i = (long)(bx - nwe) * kW1Rows + (tid >> 1);
        const long hi = P.off[P.n_expert];
        if (i < P.T && i >= hi && i >= P.off[0]) {
            uint16_t* yr = P.y + i * P.y_ld;
            for (int u = 0; u < 16; ++u) {
                const int c = ncol0 + (tid & 1) * 16 + u;
                if (c < P.N) yr[c] = 0;
            }
        }
        return;
    }
    const int e = bx % P.n_expert, p0 = bx / P.n_expert;
    const long lo = P.off[e], hi = P.off[e + 1];
    if (lo + (long)p0 * kW1Rows >= hi) return;

    const Cls C = cls_at(P, e & ((1 << P.cshift) - 1));
    const int idx = e >> P.cshift;
    const uint8_t* W = C.wstr ? (const uint8_t*)C.w + (size_t)idx * (size_t)C.wstr
                              : (const uint8_t*)C.w[idx];
    const uint8_t* S = C.sstr ? (const uint8_t*)C.s + (size_t)idx * (size_t)C.sstr
                              : (const uint8_t*)C.s[idx];
    const int nkb = C.k / 128;
    const Form f{ kTrellisMad, B, 0, L, 0, kRowF32, 0 };
    const uint32_t* ab = (const uint32_t*)(W + aux_off(f, C.n, C.k));
    const uint32_t A = ab[0], Bc = ab[1];
    const float* rs = (const float*)S;
    const float* cf = (const float*)(S + cf_off(f, C.n, C.k));
    constexpr uint32_t seg = 8u * B;
    constexpr uint32_t ub = 256u * B;

    auto tile_row = [&](int j) {
        const int ncol = ncol0 + 16 * j;
        if (ncol >= P.N) return -1;
        const int pp = ncol / P.fy, j0 = ncol - pp * P.fy;
        return j0 < C.fc ? pp * C.fc + j0 : -1;
    };
    const int dw = tile_row(grp);
    const int drt = dw >= 0 ? dw / 16 : 0;
    const int drp = drt % P.run_tiles == 0 ? drt + P.run_tiles - 1 : drt - 1;

    for (long base = lo + (long)p0 * kW1Rows; base < hi; base += (long)P.epar * kW1Rows) {
        const int nr = (int)(hi - base < kW1Rows ? hi - base : kW1Rows);
        if (tid < kW1Rows) {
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

        bool on[8];
        int tko[8];
        bool any = false;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            on[i] = sval[tr + 4 * i] != 0;
            tko[i] = stk[tr + 4 * i];
            any = any || on[i];
        }
        const int sr = tid >> 1, sw = (tid & 1) * 16;
        const bool son = sval[sr] != 0;
        const int8_t* srow = P.a + (long)stk[sr] * P.a_ld;

        float acc[8][2];
#pragma unroll
        for (int i = 0; i < 8; ++i) { acc[i][0] = 0.0f; acc[i][1] = 0.0f; }

        uint32_t own[2 * B], up[2 * B], av[16];
        auto load_kb = [&](int kb) {
#pragma unroll
            for (int w = 0; w < 16; ++w)
                av[w] = son ? *(const uint32_t*)(srow + kb * 128 + (sw + w) * 4) : 0u;
            if (dw >= 0) {
                const uint32_t* po =
                    (const uint32_t*)(W + ((size_t)drt * nkb + kb) * ub + lane * seg);
                const uint32_t* pu =
                    (const uint32_t*)(W + ((size_t)drp * nkb + kb) * ub + lane * seg);
#pragma unroll
                for (uint32_t d = 0; d < 2 * B; ++d) { own[d] = po[d]; up[d] = pu[d]; }
            }
        };
        load_kb(0);
        for (int kb = 0; kb < nkb; ++kb) {
#pragma unroll
            for (int w = 0; w < 16; ++w) sA[sr][sw + w] = av[w];
            if (dw >= 0) {
                unit_words_padded<B, L>(own, up, A, Bc, &sB[grp * 16][lane], Rows16{});
            } else {
#pragma unroll
                for (int q = 0; q < 16; ++q) sB[grp * 16 + q][lane] = 0u;
            }
            __syncthreads();
            if (kb + 1 < nkb) load_kb(kb + 1);

            if (any) {
                const float f_kb = cf[kb];
                if (nr <= 4)
                    expert1w_pass_dot<1>(sA, sB, tr, tc, on, tko, P, kb, f_kb, acc);
                else if (nr <= 8)
                    expert1w_pass_dot<2>(sA, sB, tr, tc, on, tko, P, kb, f_kb, acc);
                else if (nr <= 16)
                    expert1w_pass_dot<4>(sA, sB, tr, tc, on, tko, P, kb, f_kb, acc);
                else
                    expert1w_pass_dot<8>(sA, sB, tr, tc, on, tko, P, kb, f_kb, acc);
            }
            __syncthreads();
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int col = ncol0 + 16 * j + tc;
            if (col >= P.N) continue;
            const int wr = tile_row(j);
            const float r = wr >= 0 ? rs[wr + tc] : 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int rr = tr + 4 * i;
                if (rr < nr)
                    P.y[(base + rr) * P.y_ld + col] =
                        on[i] && wr >= 0 ? gen_f2bf(__fmul_rn(acc[i][j], r)) : (uint16_t)0;
            }
        }
        __syncthreads();
    }
}

/* RADIANCE_MOE_EXPERT_1W128 (with RADIANCE_MOE_IQR_EXPERT=1; off by default; takes precedence over
 * RADIANCE_MOE_EXPERT_1W): moe_iqr_expert_kernel's work in one-wave workgroups that keep all eight
 * column tiles (128 columns), so an activation word staged in LDS is still read by 128 columns, the
 * reuse moe_iqr_expert1w_kernel gave up at 32 columns. One wave needs no s_barrier, so the next
 * step's weight and activation loads fly while this step's dot runs (gfx906 drains vmcnt at every
 * s_barrier).
 *
 * LDS is what one wave cannot afford at 128 columns: a whole 128-K block of eight decoded tiles is
 * sB[128][33] (16.9 KB), and gfx906 has 64 KB a CU, so three waves a CU. So K is staged a quarter
 * at a time (32 K bytes, 8 words a column): sB[128][9] + sA[R][9], about 5 KB a wave. The quarter
 * also fits the decode: a lane of a unit holds 4 K bytes of its 16 tile rows (lanes 8 q .. 8 q + 7
 * are quarter q), so a quarter of eight tiles is 64 lane segments, one a thread: thread t decodes
 * tile t >> 3, segment 8 q + (t & 7).
 *
 * Thread (tr = t >> 4, tc = t & 15) owns rows tr + 4 i (i < RI) of an R = 4 RI row pass and
 * columns 16 j + tc (j < 8). Its int32 sums run over the four quarters of a block, exact, and fold
 * once a block: acc + (float)sub * (a_scale * cf[kb]), the expert kernel's chain and order, so the
 * output is bit-identical to it whatever R and the occupancy target are.
 *
 * The value picks the build, as rows-a-pass / waves-a-SIMD target:
 *   1 or 16/2  16 rows, two waves a SIMD (128 VGPRs; acc + sub alone are 64)
 *   16/1       16 rows, one wave a SIMD (256 VGPRs: no spills; latency hidden by the prefetch)
 *   8/2        8 rows, two waves a SIMD (half the registers; a hot expert takes twice the passes,
 *              each decoding its tiles again)
 * Anything else leaves it off. The quarter's K loop is unrolled 1 for 16/2 and 4 for the others:
 * the fewest spills each (on ROCm 6.4 for gfx906, <3,16>: 16/2 47 spilled VGPRs, as many as the
 * expert kernel's 44; 16/1 197 VGPRs, none spilled; 8/2 128 VGPRs, none spilled).
 * shortcut: an environment gate while it is measured against the expert kernel. */
constexpr int kQ1Pad = 9;                /* 8 words (32 K bytes) and one bank of padding */

/* 0 = off, else 1 + the variant: 1 = 16/2, 2 = 16/1, 3 = 8/2. */
int moe_expert_1w128() {
    static const int v = [] {
        const char* e = std::getenv("RADIANCE_MOE_EXPERT_1W128");
        if (!e) return 0;
        if (!std::strcmp(e, "1") || !std::strcmp(e, "16/2")) return 1;
        if (!std::strcmp(e, "16/1")) return 2;
        if (!std::strcmp(e, "8/2")) return 3;
        return 0;
    }();
    return v;
}

/* The thread's segment words of tile rows Q of one unit into dst[Q * kQ1Pad]. */
template <uint32_t B, uint32_t L, uint32_t... Q>
__device__ __forceinline__ void unit_words_q1(const uint32_t (&own)[2 * B],
                                              const uint32_t (&up)[2 * B], uint32_t A,
                                              uint32_t Bc, uint32_t* dst,
                                              std::integer_sequence<uint32_t, Q...>) {
    ((dst[Q * kQ1Pad] = weight_word<B, L, Q>(own, up, A, Bc)), ...);
}

/* One quarter's eight K words for this thread's first NI row slots (tr + 4 i) and eight columns,
 * into the block's exact int32 sums. */
template <int NI, int RI, int KU>
__device__ __forceinline__ void expert1w128_quarter(const uint32_t (&sA)[4 * RI][kQ1Pad],
                                                    const uint32_t (&sB)[kTiledCols][kQ1Pad],
                                                    int tr, int tc, int (&sub)[RI][8]) {
#pragma unroll KU
    for (int kc = 0; kc < 8; ++kc) {
        uint32_t a[NI];
#pragma unroll
        for (int i = 0; i < NI; ++i) a[i] = sA[tr + 4 * i][kc];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t w = sB[16 * j + tc][kc];
#pragma unroll
            for (int i = 0; i < NI; ++i) sub[i][j] = dot4_ss(w, a[i], sub[i][j]);
        }
    }
}

template <uint32_t B, uint32_t L, int RI, int KU>
__device__ __forceinline__ void expert1w128_body(const MoeP& P) {
    constexpr int R = 4 * RI;                       /* rows a pass */
    constexpr int WPT = R / 8;                      /* activation words a thread a quarter */
    constexpr int TPR = 8 / WPT;                    /* staging threads a row */
    constexpr int ZT = 64 / R;                      /* zeroing threads a row */
    __shared__ uint32_t sA[R][kQ1Pad];              /* a pass's activation words of a quarter */
    __shared__ uint32_t sB[kTiledCols][kQ1Pad];     /* eight decoded tiles of a quarter */
    __shared__ int stk[R], sval[R];
    const int tid = threadIdx.x;
    const int tr = tid >> 4, tc = tid & 15;
    const int dj = tid >> 3, dl = tid & 7;          /* the tile and segment this thread decodes */
    const int ncol0 = (int)blockIdx.y * kTiledCols;
    const int bx = (int)blockIdx.x;

    const int nwe = P.n_expert * P.epar;
    if (bx >= nwe) {
        /* Rows off[n_expert] .. T - 1 of this workgroup's R: zero, as the tiled kernel does. */
        const long i = (long)(bx - nwe) * R + tid / ZT;
        const long hi = P.off[P.n_expert];
        if (i < P.T && i >= hi && i >= P.off[0]) {
            uint16_t* yr = P.y + i * P.y_ld;
            for (int u = 0; u < kTiledCols / ZT; ++u) {
                const int c = ncol0 + (tid % ZT) * (kTiledCols / ZT) + u;
                if (c < P.N) yr[c] = 0;
            }
        }
        return;
    }
    const int e = bx % P.n_expert, p0 = bx / P.n_expert;
    const long lo = P.off[e], hi = P.off[e + 1];
    if (hi - lo < P.rmin || hi - lo > P.rmax) return;   /* the other launch's expert */
    if (lo + (long)p0 * R >= hi) return;

    const Cls C = cls_at(P, e & ((1 << P.cshift) - 1));
    const int idx = e >> P.cshift;
    const uint8_t* W = C.wstr ? (const uint8_t*)C.w + (size_t)idx * (size_t)C.wstr
                              : (const uint8_t*)C.w[idx];
    const uint8_t* S = C.sstr ? (const uint8_t*)C.s + (size_t)idx * (size_t)C.sstr
                              : (const uint8_t*)C.s[idx];
    const int nkb = C.k / 128;
    const int nst = nkb * 4;                        /* quarter steps */
    const Form f{ kTrellisMad, B, 0, L, 0, kRowF32, 0 };
    const uint32_t* ab = (const uint32_t*)(W + aux_off(f, C.n, C.k));
    const uint32_t A = ab[0], Bc = ab[1];
    const float* rs = (const float*)S;
    const float* cf = (const float*)(S + cf_off(f, C.n, C.k));
    constexpr uint32_t seg = 8u * B;
    constexpr uint32_t ub = 256u * B;

    auto tile_row = [&](int j) {
        const int ncol = ncol0 + 16 * j;
        if (ncol >= P.N) return -1;
        const int pp = ncol / P.fy, j0 = ncol - pp * P.fy;
        return j0 < C.fc ? pp * C.fc + j0 : -1;
    };
    const int dw = tile_row(dj);
    const int drt = dw >= 0 ? dw / 16 : 0;
    const int drp = drt % P.run_tiles == 0 ? drt + P.run_tiles - 1 : drt - 1;
    /* This thread's decode segment, the unit's start for kb = 0 and segment 0. */
    const uint8_t* wown = W + (size_t)drt * nkb * ub + (size_t)dl * seg;
    const uint8_t* wup = W + (size_t)drp * nkb * ub + (size_t)dl * seg;

    for (long base = lo + (long)p0 * R; base < hi; base += (long)P.epar * R) {
        const int nr = (int)(hi - base < R ? hi - base : R);
        if (tid < R) {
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

        bool on[RI];
        int tko[RI];
        bool any = false;
#pragma unroll
        for (int i = 0; i < RI; ++i) {
            on[i] = sval[tr + 4 * i] != 0;
            tko[i] = stk[tr + 4 * i];
            any = any || on[i];
        }
        /* The staging thread's row and its WPT words of a quarter. */
        const int sr = tid / TPR, sw = (tid % TPR) * WPT;
        const bool son = sval[sr] != 0;
        const int8_t* srow = P.a + (long)stk[sr] * P.a_ld + sw * 4;

        float acc[RI][8];
        int sub[RI][8];
#pragma unroll
        for (int i = 0; i < RI; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j) { acc[i][j] = 0.0f; sub[i][j] = 0; }

        /* Step s = 4 kb + q. Its loads are issued a step ahead, into registers. */
        uint32_t own[2 * B], up[2 * B], av[WPT];
        auto load_st = [&](int s) {
            const int kb = s >> 2, q = s & 3;
#pragma unroll
            for (int w = 0; w < WPT; ++w)
                av[w] = son ? *(const uint32_t*)(srow + kb * 128 + (8 * q + w) * 4) : 0u;
            if (dw >= 0) {
                const size_t o = (size_t)kb * ub + (size_t)(8 * q) * seg;
                const uint32_t* po = (const uint32_t*)(wown + o);
                const uint32_t* pu = (const uint32_t*)(wup + o);
#pragma unroll
                for (uint32_t d = 0; d < 2 * B; ++d) { own[d] = po[d]; up[d] = pu[d]; }
            }
        };
        load_st(0);
        for (int s = 0; s < nst; ++s) {
            const int kb = s >> 2, q = s & 3;
#pragma unroll
            for (int w = 0; w < WPT; ++w) sA[sr][sw + w] = av[w];
            if (dw >= 0) {
                unit_words_q1<B, L>(own, up, A, Bc, &sB[dj * 16][dl], Rows16{});
            } else {
#pragma unroll
                for (int r = 0; r < 16; ++r) sB[dj * 16 + r][dl] = 0u;
            }
            __syncthreads();
            if (s + 1 < nst) load_st(s + 1);

            if (any) {
                /* Only the pass's live row slots: rows tr + 4 i past nr are never stored. */
                if constexpr (RI == 4) {
                    if (nr <= 4)
                        expert1w128_quarter<1, RI, KU>(sA, sB, tr, tc, sub);
                    else if (nr <= 8)
                        expert1w128_quarter<2, RI, KU>(sA, sB, tr, tc, sub);
                    else
                        expert1w128_quarter<4, RI, KU>(sA, sB, tr, tc, sub);
                } else {
                    if (nr <= 4)
                        expert1w128_quarter<1, RI, KU>(sA, sB, tr, tc, sub);
                    else
                        expert1w128_quarter<RI, RI, KU>(sA, sB, tr, tc, sub);
                }
                if (q == 3) {
                    /* The block's exact sums, folded once in the expert kernel's order. */
                    const float f_kb = cf[kb];
#pragma unroll
                    for (int i = 0; i < RI; ++i) {
                        if (on[i]) {
                            const float sa = __fmul_rn(
                                P.as[(long)tko[i] * P.as_ld + ((kb * 128) >> P.a_shift)], f_kb);
#pragma unroll
                            for (int j = 0; j < 8; ++j)
                                acc[i][j] = __fadd_rn(acc[i][j], __fmul_rn((float)sub[i][j], sa));
                        }
#pragma unroll
                        for (int j = 0; j < 8; ++j) sub[i][j] = 0;
                    }
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = ncol0 + 16 * j + tc;
            if (col >= P.N) continue;
            const int wr = tile_row(j);
            const float r = wr >= 0 ? rs[wr + tc] : 0.0f;
#pragma unroll
            for (int i = 0; i < RI; ++i) {
                const int rr = tr + 4 * i;
                if (rr < nr)
                    P.y[(base + rr) * P.y_ld + col] =
                        on[i] && wr >= 0 ? gen_f2bf(__fmul_rn(acc[i][j], r)) : (uint16_t)0;
            }
        }
        __syncthreads();   /* stk / sval are rewritten by the next pass */
    }
}

template <uint32_t B, uint32_t L>
__global__ __launch_bounds__(64) __attribute__((amdgpu_waves_per_eu(2, 2)))
void moe_iqr_expert1w128_kernel(MoeP P) { expert1w128_body<B, L, 4, 1>(P); }

template <uint32_t B, uint32_t L>
__global__ __launch_bounds__(64) __attribute__((amdgpu_waves_per_eu(1, 1)))
void moe_iqr_expert1w128w1_kernel(MoeP P) { expert1w128_body<B, L, 4, 4>(P); }

template <uint32_t B, uint32_t L>
__global__ __launch_bounds__(64) __attribute__((amdgpu_waves_per_eu(2, 2)))
void moe_iqr_expert1w128r8_kernel(MoeP P) { expert1w128_body<B, L, 2, 4>(P); }

int launch(const RadArgs* a, RadStream stream, int ncls) {
    const RadTensor* Aq = gen_opt(a, 0);
    const RadTensor* As = gen_opt(a, 1);
    const RadTensor* sorted = gen_opt(a, 4);
    const RadTensor* off = gen_opt(a, 5);
    const RadTensor* Wc[4] = { gen_opt(a, 2), gen_opt(a, 6), ncls == 4 ? gen_opt(a, 8) : nullptr,
                               ncls == 4 ? gen_opt(a, 10) : nullptr };
    const RadTensor* Wsc[4] = { gen_opt(a, 3), gen_opt(a, 7), ncls == 4 ? gen_opt(a, 9) : nullptr,
                                ncls == 4 ? gen_opt(a, 11) : nullptr };
    const RadTensor* Y = gen_opt(a, ncls == 4 ? 12 : 8);
    if (!Aq || !As || !sorted || !off || !Y || !Aq->data || !As->data || !sorted->data ||
        !off->data || !Y->data)
        return GEN_NO(RAD_E_INVAL);
    if (Aq->dtype != RAD_I8 || As->dtype != RAD_F32 || Y->dtype != RAD_BF16 ||
        sorted->dtype != RAD_I32 || off->dtype != RAD_I32)
        return GEN_NO(RAD_E_DTYPE);
    if (!gen_contig(sorted) || !gen_contig(off)) return GEN_NO(RAD_E_STRIDE);

    static const char* const kNk[4][2] = { { "N", "K" }, { "N_1", "K_1" }, { "N_2", "K_2" },
                                           { "N_3", "K_3" } };
    long long Nc[4], Kc[4];
    Nc[0] = gen_geti_or(a, "N", 0);
    Kc[0] = gen_geti_or(a, "K", 0);
    for (int q = 1; q < ncls; ++q) {
        Nc[q] = gen_geti_or(a, ncls == 4 ? kNk[q][0] : "N_odd", Nc[0]);
        Kc[q] = gen_geti_or(a, ncls == 4 ? kNk[q][1] : "K_odd", Kc[0]);
    }
    const long long parts = gen_geti_or(a, "parts", 1);
    const long long n_expert = gen_geti_or(a, "n_expert", 0);
    const long long top_k = gen_geti_or(a, "top_k", 0);
    if (parts <= 0 || parts > 255 || n_expert <= 0 || n_expert > 4096 || top_k <= 0)
        return GEN_NO(RAD_E_SHAPE);
    if (gen_geti_or(a, "group", 128) != 128) return GEN_NO(RAD_E_SHAPE);
    const long long a_group = gen_geti_or(a, "a_group", 128);
    if (a_group != 128 && a_group != 256) return GEN_NO(RAD_E_UNSUPPORTED);

    const uint32_t wdt = Wc[0] ? Wc[0]->dtype : 0u;
    if (!is_weight_dtype(wdt)) return GEN_NO(RAD_E_DTYPE);
    const uint32_t wd = wdt & kWordMask;
    const Form fm = form(wd);
    if (fm.kind != kTrellisMad || fm.scale != kRowF32 || fm.lrb != 0 || fm.lrun < 4 ||
        fm.bits < 2 || fm.bits > 7 || fm.L < fm.bits || fm.L > 16)
        return GEN_NO(RAD_E_DTYPE);
    const long long run = 1LL << fm.lrun;

    MoeP P{};
    Cls cl[4]{};
    long long N = 0, K = 0;
    for (int q = 0; q < ncls; ++q) {
        const long long cnt = (n_expert + ncls - 1 - q) / ncls;
        if (!Wc[q] || !Wsc[q] || Nc[q] <= 0 || Kc[q] <= 0) return GEN_NO(RAD_E_INVAL);
        if (Wc[q]->dtype != wdt || Wsc[q]->dtype != (RAD_GPU_DT_IQR_S | wd))
            return GEN_NO(RAD_E_DTYPE);
        /* One entry an expert: a pointer table or a stacked tensor (see Cls). */
        if (Wc[q]->rank != 3 || Wsc[q]->rank != 3 || Wc[q]->shape[0] < cnt ||
            Wsc[q]->shape[0] < cnt || (cnt > 0 && (!Wc[q]->data || !Wsc[q]->data)))
            return GEN_NO(RAD_E_SHAPE);
        long long str[2] = { 0, 0 };
        const RadTensor* ws[2] = { Wc[q], Wsc[q] };
        /* The IQR dtypes are plugin-private (rad_dtype_bits answers 0), so a stacked entry is
         * one expert's stored bytes, as the layout hook sized it. */
        const long long ent[2] = { weight_bytes(fm, Nc[q], Kc[q]), scale_bytes(fm, Nc[q], Kc[q]) };
        for (int i = 0; i < 2; ++i) {
            if (ws[i]->stride[0] == 0) continue;
            if (ws[i]->stride[0] < 0) return GEN_NO(RAD_E_STRIDE);
            const long long bits = rad_dtype_bits(ws[i]->dtype);
            if (bits > 0 && (bits * ws[i]->stride[0]) % 8) return GEN_NO(RAD_E_STRIDE);
            str[i] = bits > 0 ? bits * ws[i]->stride[0] / 8 : ent[i];
        }
        cl[q].wstr = str[0];
        cl[q].sstr = str[1];
        /* A part is whole 16-row tiles and whole trellis runs; K whole 128s and scale groups. */
        if (Kc[q] % a_group || Kc[q] % 128 || Nc[q] % (16 * parts) || (Nc[q] / parts) % run)
            return GEN_NO(RAD_E_SHAPE);
        cl[q].w = (const void* const*)Wc[q]->data;
        cl[q].s = (const void* const*)Wsc[q]->data;
        cl[q].n = (int)Nc[q];
        cl[q].k = (int)Kc[q];
        cl[q].fc = (int)(Nc[q] / parts);
        if (Nc[q] > N) N = Nc[q];
        if (Kc[q] > K) K = Kc[q];
    }
    for (int q = ncls; q < 4; ++q) cl[q] = cl[0];
    P.w0 = cl[0].w; P.w1 = cl[1].w; P.w2 = cl[2].w; P.w3 = cl[3].w;
    P.s0 = cl[0].s; P.s1 = cl[1].s; P.s2 = cl[2].s; P.s3 = cl[3].s;
    P.ws0 = cl[0].wstr; P.ws1 = cl[1].wstr; P.ws2 = cl[2].wstr; P.ws3 = cl[3].wstr;
    P.ss0 = cl[0].sstr; P.ss1 = cl[1].sstr; P.ss2 = cl[2].sstr; P.ss3 = cl[3].sstr;
    P.n0 = cl[0].n; P.n1 = cl[1].n; P.n2 = cl[2].n; P.n3 = cl[3].n;
    P.k0 = cl[0].k; P.k1 = cl[1].k; P.k2 = cl[2].k; P.k3 = cl[3].k;
    P.fc0 = cl[0].fc; P.fc1 = cl[1].fc; P.fc2 = cl[2].fc; P.fc3 = cl[3].fc;
    if (N % (16 * parts)) return GEN_NO(RAD_E_SHAPE);

    long long T = 0, AR = 0, Ms = 0;
    const long long y_ld = gen_rows_pitch(Y, N, &T);
    const long long a_ld = gen_rows_pitch(Aq, K, &AR);
    const long long as_ld = gen_rows_pitch(As, K / a_group, &Ms);
    if (y_ld < 0 || a_ld < 0 || as_ld < 0 || T <= 0 || AR <= 0 || Ms < AR)
        return GEN_NO(RAD_E_STRIDE);
    if (gen_numel(sorted) < T || gen_numel(off) < n_expert + 1) return GEN_NO(RAD_E_SHAPE);
    const char* ord = gen_gets(a, "a_order");
    const bool a_sorted = ord && !std::strcmp(ord, "sorted");
    if (ord && !a_sorted && std::strcmp(ord, "token")) return GEN_NO(RAD_E_UNSUPPORTED);
    /* The activation holds every row the output's rows read (libr4d's rule). */
    if (AR < (a_sorted ? T : (T + top_k - 1) / top_k)) return GEN_NO(RAD_E_SHAPE);
    if (T > 0x7fffffffLL) return GEN_NO(RAD_E_SHAPE);

    P.a = (const int8_t*)Aq->data; P.a_ld = (long)a_ld;
    P.as = (const float*)As->data; P.as_ld = (long)as_ld;
    P.sorted = (const int32_t*)sorted->data;
    P.off = (const int32_t*)off->data;
    P.y = (uint16_t*)Y->data; P.y_ld = (long)y_ld;
    P.T = (long)T; P.AR = (long)AR;
    P.N = (int)N; P.fy = (int)(N / parts); P.parts = (int)parts;
    {
        /* RADIANCE_MOE_EXPERT_PAR (1..16, default 1): workgroups an expert in moe_iqr_expert_kernel. */
        static const int epar = [] {
            const char* v = std::getenv("RADIANCE_MOE_EXPERT_PAR");
            const int n = v ? std::atoi(v) : 1;
            return n < 1 ? 1 : n > 16 ? 16 : n;
        }();
        P.epar = epar;
    }
    P.rmin = 0;
    P.rmax = 0x7fffffffffffffffL;
    P.n_expert = (int)n_expert; P.top_k = (int)top_k;
    P.cshift = ncls == 4 ? 2 : 1;
    P.a_sorted = a_sorted ? 1 : 0;
    P.a_shift = a_group == 256 ? 8 : 7;
    P.run_tiles = (int)(run / 16);

    /* Fewer sorted rows than experts (a decode step): most rows are the only one of their
     * expert, so a row a workgroup and each group its own weight tile. Otherwise (prefill) the
     * grouped kernel: 32 rows and one tile a workgroup, the tile decoded once a run. */
    const bool grouped = T >= n_expert;
    const bool tiled = grouped && moe_tiled_on();
    const bool expert = tiled && moe_expert_on();
    const int q1v = expert ? moe_expert_1w128() : 0;
    const bool expert1w128 = q1v != 0;
    const long long q1rows = q1v == 3 ? 8 : 16;
    /* RADIANCE_MOE_EXPERT_1W128_SPLIT=S (with RADIANCE_MOE_EXPERT_1W128; off by default): split the
     * call by each expert's row count instead of giving every expert to one kernel. Experts with at
     * most S rows go to the one-wave kernel (epar 1; with S <= its rows a pass, one pass and one
     * decode each, where it is fastest), the rest to moe_iqr_expert_kernel (its 64-row passes
     * decode a hot expert's tiles a quarter as often). Two launches on one stream; every row is
     * written by exactly one of them, each bit-identical to the expert kernel, so the call is too.
     * The one-wave launch also zeroes the rows outside every expert. */
    static const long long q1split = [] {
        const char* v = std::getenv("RADIANCE_MOE_EXPERT_1W128_SPLIT");
        const long long n = v ? std::atoll(v) : 0;
        return n > 0 ? n : 0;
    }();
    const bool split = expert1w128 && q1split > 0;
    const bool expert1w = expert && !expert1w128 && moe_expert_1w_on();
    const long long tiles = N / 16;
    const dim3 grid = expert1w128
        ? dim3((unsigned)(n_expert * P.epar + (T + q1rows - 1) / q1rows),
               (unsigned)((N + kTiledCols - 1) / kTiledCols))
        : expert1w
        ? dim3((unsigned)(n_expert * P.epar + (T + kW1Rows - 1) / kW1Rows),
               (unsigned)((N + kW1Cols - 1) / kW1Cols))
        : expert
        ? dim3((unsigned)(n_expert * P.epar + (T + kERows - 1) / kERows),
               (unsigned)((N + kTiledCols - 1) / kTiledCols))
        : tiled
        ? dim3((unsigned)((T + kGBlock - 1) / kGBlock), (unsigned)((N + kTiledCols - 1) / kTiledCols))
        : grouped
        ? dim3((unsigned)((T + kGBlock - 1) / kGBlock), (unsigned)tiles)
        : dim3((unsigned)T, (unsigned)((tiles + kGroups - 1) / kGroups));
    if (grid.y > 65535) return GEN_NO(RAD_E_SHAPE);
    const dim3 block(expert1w || expert1w128 ? 64 : kGroups * 32);
    hipStream_t st = (hipStream_t)stream;
    MoeP P1 = P, P2 = P;
    dim3 grid1 = grid, grid2 = grid;
    const dim3 block2(kGroups * 32);
    if (split) {
        P1.epar = 1;
        P1.rmax = q1split;
        grid1 = dim3((unsigned)(n_expert + (T + q1rows - 1) / q1rows), grid.y);
        P2.rmin = q1split + 1;
        grid2 = dim3((unsigned)(n_expert * P.epar), grid.y);   /* no zeroing workgroups */
    }
    const int h64 = moe_expert_h64();
    const bool r32 = moe_expert_r32_on();
#define GEN_MOEIQR_CASE(b_, l_)                                                                    \
    else if (fm.bits == b_ && fm.L == l_) {                                                       \
        if (q1v == 1) GEN_KLAUNCH(GEN_KNAME(moe_iqr_expert1w128_kernel<b_, l_>), grid1, block, st, P1); \
        else if (q1v == 2) GEN_KLAUNCH(GEN_KNAME(moe_iqr_expert1w128w1_kernel<b_, l_>), grid1, block, st, P1); \
        else if (q1v == 3) GEN_KLAUNCH(GEN_KNAME(moe_iqr_expert1w128r8_kernel<b_, l_>), grid1, block, st, P1); \
        else if (expert1w) GEN_KLAUNCH(GEN_KNAME(moe_iqr_expert1w_kernel<b_, l_>), grid, block, st, P); \
        else if (expert && h64 == 3) GEN_KLAUNCH(GEN_KNAME(moe_iqr_expert_h64w3_kernel<b_, l_>), grid, block, st, P); \
        else if (expert && h64 == 2) GEN_KLAUNCH(GEN_KNAME(moe_iqr_expert_h64w2_kernel<b_, l_>), grid, block, st, P); \
        else if (expert) GEN_KLAUNCH(GEN_KNAME(moe_iqr_expert_kernel<b_, l_>), grid, block, st, P); \
        else if (tiled) GEN_KLAUNCH(GEN_KNAME(moe_iqr_tiled_kernel<b_, l_>), grid, block, st, P); \
        else if (grouped) GEN_KLAUNCH(GEN_KNAME(moe_iqr_grouped_kernel<b_, l_>), grid, block, st, P); \
        else GEN_KLAUNCH(GEN_KNAME(moe_iqr_kernel<b_, l_, 1>), grid, block, st, P);               \
        if (split && r32) GEN_KLAUNCH(GEN_KNAME(moe_iqr_expert_r32_kernel<b_, l_>), grid2, block2, st, P2); \
        else if (split && h64 == 3) GEN_KLAUNCH(GEN_KNAME(moe_iqr_expert_h64w3_kernel<b_, l_>), grid2, block2, st, P2); \
        else if (split && h64 == 2) GEN_KLAUNCH(GEN_KNAME(moe_iqr_expert_h64w2_kernel<b_, l_>), grid2, block2, st, P2); \
        else if (split) GEN_KLAUNCH(GEN_KNAME(moe_iqr_expert_kernel<b_, l_>), grid2, block2, st, P2); \
    }
    if (false) {}
    GEN_MOEIQR_CASE(2, 16) GEN_MOEIQR_CASE(3, 16) GEN_MOEIQR_CASE(4, 16)
    GEN_MOEIQR_CASE(5, 16) GEN_MOEIQR_CASE(6, 16) GEN_MOEIQR_CASE(7, 16)
    GEN_MOEIQR_CASE(2, 15)
    else return GEN_NO(RAD_E_DTYPE);
#undef GEN_MOEIQR_CASE
    return hipGetLastError() == hipSuccess ? RAD_OK : GEN_NO(RAD_E_DEVICE);
}

}  // namespace

extern "C" int gen_rad_moe_gemm_iqr(const RadArgs* a, RadStream s) { return launch(a, s, 2); }
/* Four classes by expert number mod 4 (moe_gemm_q_mod4, a four-rank split): the same kernel. */
extern "C" int gen_rad_moe_gemm_iqr_mod4(const RadArgs* a, RadStream s) { return launch(a, s, 4); }
