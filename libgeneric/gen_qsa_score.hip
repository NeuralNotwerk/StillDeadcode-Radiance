/* gen_qsa_score.hip -- the QSA indexer's block score on any AMD GPU (qsa_score).
 *
 *   score[m][b] = ( sum over heads h of relu( q[m][h] . bk[bt[seq(m)][b]] ) ) / sqrt(n)
 *
 * for b below min(nc[seq], the table's width, the score plane's width); a negative page id scores
 * -inf, and rows no sequence of `cu` holds are not written (libref/ref_qsa.cpp). A page id at or
 * past the key store's end also scores -inf rather than reading outside it.
 *
 * One 32-lane group a block: the row's queries sit in LDS for the workgroup, each lane reads its
 * n/32 of the block key once for all heads, and a head's dot is one 32-lane reduction. The groups
 * of a workgroup take consecutive blocks of one query row, and the grid strides over the rest, so
 * a long history is not one workgroup a block. Nothing depends on the hardware wave width: the
 * reductions are gen_wave_sum32's xor steps inside a 32-lane group.
 */
#include "gen_plugin.h"
#include "gen_common.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {

constexpr int kThr = 256;
constexpr int kGroups = kThr / 32;
constexpr int kMaxH = 8;
constexpr int kMaxGridX = 128;

struct ScoreP {
    const uint16_t* q; long q_rs;
    const uint16_t* bk; long bk_rs; long pages;
    const int32_t* bt; long bt_rs, bt_cs;
    const int32_t* cu; int n_seq;
    const int32_t* nc; long nc_s;
    float* o; long o_rs, o_cs;
    long M, nb;
    int heads;
    float rn;
};

template <int V>
__global__ __launch_bounds__(kThr) void qsa_score_kernel(ScoreP P) {
    __shared__ float qs[kMaxH * 256];
    const long m = blockIdx.y;
    const int lane = threadIdx.x & 31, grp = threadIdx.x >> 5;
    /* The sequence holding row m: cu is ascending, so the last start at or below m. Uniform
     * across the workgroup, so the exit is before the barrier for every thread or none. */
    if (m < P.cu[0] || m >= P.cu[P.n_seq]) return;
    int lo = 0, hi = P.n_seq;              /* invariant: cu[lo] <= m, answer in [lo, hi) */
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (P.cu[mid] <= m) lo = mid; else hi = mid;
    }
    const int s = lo;
    long nbs = P.nc[s * P.nc_s];
    if (nbs > P.nb) nbs = P.nb;
    if (nbs <= 0) return;

    /* The row's queries, every head, in LDS: lane l of a group reads element v * 32 + l. */
    const uint16_t* qr = P.q + m * P.q_rs;
    for (int i = threadIdx.x; i < P.heads * V * 32; i += kThr) qs[i] = gen_bf2f(qr[i]);
    __syncthreads();

    const long stride = (long)gridDim.x * kGroups;
    for (long b = (long)blockIdx.x * kGroups + grp; b < nbs; b += stride) {
        const long pg = P.bt[s * P.bt_rs + b * P.bt_cs];
        float* out = P.o + m * P.o_rs + b * P.o_cs;
        if (pg < 0 || pg >= P.pages) {
            if (lane == 0) *out = -INFINITY;
            continue;
        }
        const uint16_t* kr = P.bk + pg * P.bk_rs;
        float kv[V];
#pragma unroll
        for (int v = 0; v < V; ++v) kv[v] = gen_bf2f(kr[v * 32 + lane]);
        float sum = 0.0f;
        for (int h = 0; h < P.heads; ++h) {
            const float* qh = qs + h * (V * 32);
            float d = 0.0f;
#pragma unroll
            for (int v = 0; v < V; ++v) d = __fadd_rn(d, __fmul_rn(qh[v * 32 + lane], kv[v]));
            d = gen_wave_sum32(d);
            sum = __fadd_rn(sum, fmaxf(d, 0.0f));
        }
        if (lane == 0) *out = __fdiv_rn(sum, P.rn);
    }
}

/* RADIANCE_QSA_SCORE_TILED=1 (off by default): one sequence, n = 128, four heads as a tiled
 * product in fp16 pairs (v_dot2_f32_f16 on gfx906).
 *
 * The kernel above reads a block's key again for every query row: at a 768-row step over 32768
 * blocks that is 6.4 GB of key reads a call, four two-byte loads a lane from four cache lines,
 * and each head's dot ends in a five-step 32-lane reduction. Here a workgroup takes 32 rows by
 * 64 blocks. The 64 keys are gathered through the page table once into LDS as fp16 pairs (16
 * KiB) and serve all 32 rows; the rows' queries follow a quarter of n at a time (8 KiB), the
 * next quarter loaded into registers while the current one is summed, so the barrier's wait for
 * outstanding loads finds none. Thread (tr, tc) holds rows tr and tr + 16 against blocks
 * tc + 16 j, every head: 32 sums, and a step of two K values is 12 LDS reads for 32 dot2.
 *
 * Both operands are bf16, exact in fp16 for 2^-14 <= |x| <= 65504 and clamped to +-65504 above
 * (sc_h16). A sum is in K
 * order, two products a step, so a score agrees with the kernel above to f32 rounding and not
 * bit for bit: the block selection can differ where two scores tie that closely. */
constexpr int kTR = 32;      /* rows a tile: thread rows tr and tr + 16 */
constexpr int kTC = 64;      /* blocks a tile: thread blocks tc + 16 j */
constexpr int kTN = 128;     /* n */
constexpr int kTH = 4;       /* heads */
constexpr int kTQ = 16;      /* fp16 pairs of a query staged a step: a quarter of n */
constexpr int kTMaxGridX = 256;

bool score_tiled_on() {
    static const bool on = [] {
        const char* v = std::getenv("RADIANCE_QSA_SCORE_TILED");
        return v && !std::strcmp(v, "1");
    }();
    return on;
}

/* bf16 bits -> fp16 bits through the card's own f32 -> fp16 conversion (v_cvt_f16_f32, one
 * instruction; the bit-level form of gen_hc.hip's hc_h16 took 15 a value, 40% of this kernel).
 * A bf16 value has eight significant bits, so the conversion is exact for 2^-14 <= |x| <= 65504;
 * above that the clamp gives +-65504, so no finite value becomes inf (and inf itself becomes
 * 65504); below 2^-14 the result is the nearest fp16 subnormal or zero, an error under 2^-24. A
 * NaN becomes -65504: the reference's relu drops a NaN dot, so neither is meaningful. */
__device__ __forceinline__ uint32_t sc_h16(uint32_t bf) {
    float x = __uint_as_float(bf << 16);
    x = fminf(fmaxf(x, -65504.0f), 65504.0f);
    return (uint32_t)__builtin_bit_cast(uint16_t, (_Float16)x);
}
/* A word of two bf16 -> a word of two fp16. */
__device__ __forceinline__ uint32_t sc_h16x2(uint32_t w) {
    return sc_h16(w & 0xffffu) | (sc_h16(w >> 16) << 16);
}
#if !defined(__gfx906__)
__device__ __forceinline__ float sc_h2f(uint32_t h) {
    const uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    if (e == 0) return __uint_as_float(s | __float_as_uint((float)m * 0x1p-24f));
    if (e == 31) return __uint_as_float(s | 0x7f800000u | (m << 13));
    return __uint_as_float(s | ((e + 112u) << 23) | (m << 13));
}
#endif
/* acc + a.lo * b.lo + a.hi * b.hi. */
__device__ __forceinline__ float sc_dot2(uint32_t a, uint32_t b, float acc) {
#if defined(__gfx906__)
    typedef __fp16 h2 __attribute__((ext_vector_type(2)));
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(h2, a), __builtin_bit_cast(h2, b), acc,
                                  false);
#else
    return __fadd_rn(acc, __fadd_rn(__fmul_rn(sc_h2f(a & 0xffffu), sc_h2f(b & 0xffffu)),
                                    __fmul_rn(sc_h2f(a >> 16), sc_h2f(b >> 16))));
#endif
}

__global__ __launch_bounds__(kThr) void qsa_score_tiled_kernel(ScoreP P) {
    __shared__ uint32_t sK[kTC][kTN / 2];
    __shared__ uint32_t sQ[kTR][kTH][kTQ];
    const int t = threadIdx.x, tr = t >> 4, tc = t & 15;
    const long m0 = (long)blockIdx.y * kTR;
    /* One sequence: its rows are [cu[0], cu[1]). Uniform, so every thread leaves or none. */
    const long mlo = P.cu[0], mhi = P.cu[1];
    if (m0 + kTR <= mlo || m0 >= mhi) return;
    long nbs = P.nc[0];
    if (nbs > P.nb) nbs = P.nb;

    /* A sixteenth of a row's quarter: eight threads a (row, head) pair of halves. */
    const int qr = t >> 3, qh = (t >> 1) & 3, qhalf = t & 1;
    const long qm = m0 + qr;
    const bool qlive = qm >= mlo && qm < mhi;
    const uint16_t* qsrc = P.q + qm * P.q_rs + qh * kTN + qhalf * kTQ;
    auto load_q = [&](int kq, uint32_t w[8]) {
#pragma unroll
        for (int i = 0; i < 8; ++i) w[i] = 0u;
        if (qlive) __builtin_memcpy(w, qsrc + kq * (2 * kTQ), 32);
    };

    for (long b0 = (long)blockIdx.x * kTC; b0 < nbs; b0 += (long)gridDim.x * kTC) {
        {   /* Keys: a block's 64 pairs are four threads' sixteen. */
            const int c = t >> 2, part = t & 3;
            const long b = b0 + c;
            uint32_t w[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) w[i] = 0u;
            long pg = -1;
            if (b < nbs) pg = P.bt[b * P.bt_cs];
            if (pg >= 0 && pg < P.pages)
                __builtin_memcpy(w, P.bk + pg * P.bk_rs + part * 32, 64);
#pragma unroll
            for (int i = 0; i < 16; ++i) sK[c][part * 16 + i] = sc_h16x2(w[i]);
        }
        bool live[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const long b = b0 + tc + 16 * j;
            long pg = -1;
            if (b < nbs) pg = P.bt[b * P.bt_cs];
            live[j] = pg >= 0 && pg < P.pages;
        }
        float acc[2][kTH][4];
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int h = 0; h < kTH; ++h)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[r][h][j] = 0.0f;

        uint32_t qw[8];
        load_q(0, qw);
        for (int kq = 0; kq < kTN / (2 * kTQ); ++kq) {
#pragma unroll
            for (int i = 0; i < 8; ++i) sQ[qr][qh][qhalf * 8 + i] = sc_h16x2(qw[i]);
            __syncthreads();
            if (kq + 1 < kTN / (2 * kTQ)) load_q(kq + 1, qw);
#pragma unroll 2
            for (int kp = 0; kp < kTQ; ++kp) {
                uint32_t a[2][kTH];
#pragma unroll
                for (int r = 0; r < 2; ++r)
#pragma unroll
                    for (int h = 0; h < kTH; ++h) a[r][h] = sQ[tr + 16 * r][h][kp];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t b = sK[tc + 16 * j][kq * kTQ + kp];
#pragma unroll
                    for (int r = 0; r < 2; ++r)
#pragma unroll
                        for (int h = 0; h < kTH; ++h)
                            acc[r][h][j] = sc_dot2(a[r][h], b, acc[r][h][j]);
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const long m = m0 + tr + 16 * r;
            if (m < mlo || m >= mhi) continue;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const long b = b0 + tc + 16 * j;
                if (b >= nbs) continue;
                float sum = 0.0f;
#pragma unroll
                for (int h = 0; h < kTH; ++h) sum = __fadd_rn(sum, fmaxf(acc[r][h][j], 0.0f));
                P.o[m * P.o_rs + b * P.o_cs] = live[j] ? __fdiv_rn(sum, P.rn) : -INFINITY;
            }
        }
    }
}

bool rows_dense(const RadTensor* t) {
    long long acc = 1;
    for (int i = (int)t->rank - 1; i >= 1; --i) {
        if (t->shape[i] != 1 && t->stride[i] != acc) return false;
        acc *= t->shape[i];
    }
    return true;
}

}  // namespace

extern "C" int gen_rad_qsa_score(const RadArgs* a, RadStream stream) {
    if (a->n_t < 6) return GEN_NO(RAD_E_INVAL);
    const RadTensor *q = &a->t[0], *bk = &a->t[1], *bt = &a->t[2], *cu = &a->t[3];
    const RadTensor *nc = &a->t[4], *o = &a->t[5];
    for (int i = 0; i < 6; ++i)
        if (!a->t[i].data) return GEN_NO(RAD_E_INVAL);
    const long long n = gen_geti_or(a, "n", 0), heads = gen_geti_or(a, "heads", 0);
    if (n <= 0 || n % 32 || n > 256 || heads <= 0 || heads > kMaxH) return GEN_NO(RAD_E_SHAPE);
    if (q->dtype != RAD_BF16 || bk->dtype != RAD_BF16 || o->dtype != RAD_F32 ||
        bt->dtype != RAD_I32 || cu->dtype != RAD_I32 || nc->dtype != RAD_I32)
        return GEN_NO(RAD_E_DTYPE);
    if (bt->rank != 2 || o->rank != 2 || bk->rank < 2) return GEN_NO(RAD_E_SHAPE);
    const long long M = o->shape[0];
    const long long nb = bt->shape[1] < o->shape[1] ? bt->shape[1] : o->shape[1];
    const long long n_seq = gen_numel(cu) - 1, pages = bk->shape[0];
    if (M <= 0 || nb <= 0 || n_seq <= 0 || pages <= 0) return GEN_NO(RAD_E_SHAPE);
    if (bt->shape[0] < n_seq || gen_numel(nc) < n_seq || gen_numel(bk) / pages != n)
        return GEN_NO(RAD_E_SHAPE);
    if (!rows_dense(bk) || !gen_contig(cu)) return GEN_NO(RAD_E_STRIDE);
    long long qrows = 0;
    const long long q_rs = gen_rows_pitch(q, heads * n, &qrows);
    if (q_rs < 0 || qrows < M) return GEN_NO(RAD_E_STRIDE);
    if (M > 65535 || n_seq > 0x7fffffffLL) return GEN_NO(RAD_E_SHAPE);

    ScoreP P{};
    P.q = (const uint16_t*)q->data; P.q_rs = (long)q_rs;
    P.bk = (const uint16_t*)bk->data; P.bk_rs = (long)bk->stride[0]; P.pages = (long)pages;
    P.bt = (const int32_t*)bt->data; P.bt_rs = (long)bt->stride[0]; P.bt_cs = (long)bt->stride[1];
    P.cu = (const int32_t*)cu->data; P.n_seq = (int)n_seq;
    P.nc = (const int32_t*)nc->data; P.nc_s = nc->rank >= 1 ? (long)nc->stride[nc->rank - 1] : 1;
    P.o = (float*)o->data; P.o_rs = (long)o->stride[0]; P.o_cs = (long)o->stride[1];
    P.M = (long)M; P.nb = (long)nb; P.heads = (int)heads;
    P.rn = std::sqrt((float)n);

    if (score_tiled_on() && n_seq == 1 && n == kTN && heads == kTH) {
        long long tx = (nb + kTC - 1) / kTC;
        if (tx > kTMaxGridX) tx = kTMaxGridX;
        const dim3 tgrid((unsigned)tx, (unsigned)((M + kTR - 1) / kTR));
        GEN_KLAUNCH(GEN_KNAME(qsa_score_tiled_kernel), tgrid, dim3(kThr), (hipStream_t)stream, P);
        return hipGetLastError() == hipSuccess ? RAD_OK : GEN_NO(RAD_E_DEVICE);
    }

    long long gx = (nb + kGroups - 1) / kGroups;
    if (gx > kMaxGridX) gx = kMaxGridX;
    const dim3 grid((unsigned)gx, (unsigned)M);
    hipStream_t st = (hipStream_t)stream;
    switch (n / 32) {
        case 1: GEN_KLAUNCH(GEN_KNAME(qsa_score_kernel<1>), grid, dim3(kThr), st, P); break;
        case 2: GEN_KLAUNCH(GEN_KNAME(qsa_score_kernel<2>), grid, dim3(kThr), st, P); break;
        case 3: GEN_KLAUNCH(GEN_KNAME(qsa_score_kernel<3>), grid, dim3(kThr), st, P); break;
        case 4: GEN_KLAUNCH(GEN_KNAME(qsa_score_kernel<4>), grid, dim3(kThr), st, P); break;
        case 5: GEN_KLAUNCH(GEN_KNAME(qsa_score_kernel<5>), grid, dim3(kThr), st, P); break;
        case 6: GEN_KLAUNCH(GEN_KNAME(qsa_score_kernel<6>), grid, dim3(kThr), st, P); break;
        case 7: GEN_KLAUNCH(GEN_KNAME(qsa_score_kernel<7>), grid, dim3(kThr), st, P); break;
        default: GEN_KLAUNCH(GEN_KNAME(qsa_score_kernel<8>), grid, dim3(kThr), st, P); break;
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : GEN_NO(RAD_E_DEVICE);
}
