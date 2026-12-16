/* qsa_g8_bench.hip -- parity and timing of the gated sparse attention at QSA prefill on gfx906:
 * attn_qsa_g8_kernel (one wave a row and KV head, 8 heads) against attn_paged_kernel<256, KV, GHQ>
 * (one wave a row and head), on the same synthetic step, and both against an fp64 reference.
 *
 * Build (standalone, no Radiance install needed):
 *   hipcc --offload-arch=gfx906 -O3 -std=c++17 -Iabi -Ikernelcommon -Ilibv20 -Icore -I. \
 *         libv20/tools/qsa_g8_bench.hip -o qsa_g8_bench
 * Run:
 *   ./qsa_g8_bench [rows=384] [keys=2052] [kv=bf16|i8] [dead=0|1] [iters=20]
 *
 * The step is Qwen4-35B-A3B's at one rank: 16 query heads over 2 KV heads, head_dim 256, 4-token
 * pages, one row a query with its own selection of up to 513 pages from a 10K-token pool. Each
 * row's selection is drawn from a shared hot set, so neighbouring rows overlap as they do in a
 * real prefill. dead=1 puts a -1 page in some rows (the kernel skips them).
 *
 * Reported: microseconds a call for each kernel; the outputs' agreement (bf16 out: max abs
 * difference and how many differ; int8 codes: how many differ and by at most how much; scales:
 * max relative difference); and each kernel's max abs error against the fp64 reference on the
 * bf16 out, over a sample of rows. The two kernels sum in different orders, so expect differences
 * of a bf16 ulp in a few outputs and the odd int8 code off by one, and both kernels at the same
 * distance from the reference. */
#include "libv20/v20_attn_paged.hip"

#include <hip/hip_fp16.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); std::exit(1); } } while (0)

static uint16_t h_bf16(float f) {
    uint32_t u; std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
static float h_f32(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; std::memcpy(&f, &u, 4); return f; }
static uint16_t h_f16(float f) { return __half_as_ushort(__float2half(f)); }
static float h_f16f(uint16_t h) { return __half2float(__ushort_as_half(h)); }

int main(int argc, char** argv) {
    const int  R     = argc > 1 ? std::atoi(argv[1]) : 384;
    const int  NK    = argc > 2 ? std::atoi(argv[2]) : 2052;
    const bool I8    = argc > 3 && std::string(argv[3]) == "i8";
    const bool DEAD  = argc > 4 && std::atoi(argv[4]) != 0;
    const int  ITERS = argc > 5 ? std::atoi(argv[5]) : 20;

    constexpr int HD = 256, QH = 16, KVH = 2, BS = 4;
    const int SP   = 513;                       /* selection pitch: topk + 1 */
    const int NB   = 2600;                      /* pool pages: a 10.4K-token context */
    const int HOT  = 900;                       /* pages the step's rows draw from */
    if (NK > SP * BS || NK <= 0 || R <= 0) { std::fprintf(stderr, "keys must be 1..%d\n", SP * BS); return 2; }

    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    /* KV pool */
    const long long so = I8 ? (2 * HD + 4) : 2 * HD;           /* elements (bf16) or bytes (i8) */
    const long long sh = so * BS, sb = sh * KVH;
    const size_t kv_bytes = (size_t)NB * (size_t)sb * (I8 ? 1 : 2);
    std::vector<uint8_t> kv(kv_bytes);
    /* Real-valued K and V, kept for the reference (after the cache's own rounding). */
    std::vector<float> kref((size_t)NB * KVH * BS * HD), vref((size_t)NB * KVH * BS * HD);
    for (int b = 0; b < NB; ++b)
        for (int h = 0; h < KVH; ++h)
            for (int t = 0; t < BS; ++t) {
                const size_t ri = (((size_t)b * KVH + h) * BS + t) * HD;
                float kx[HD], vx[HD];
                for (int d = 0; d < HD; ++d) { kx[d] = nd(rng); vx[d] = nd(rng); }
                if (I8) {
                    int8_t* row = (int8_t*)kv.data() + (size_t)b * sb + (size_t)h * sh + (size_t)t * so;
                    float ka = 0, va = 0;
                    for (int d = 0; d < HD; ++d) { ka = std::max(ka, std::fabs(kx[d])); va = std::max(va, std::fabs(vx[d])); }
                    const uint16_t ks16 = h_f16(ka / 127.0f), vs16 = h_f16(va / 127.0f);
                    const float ks = h_f16f(ks16), vs = h_f16f(vs16);
                    for (int d = 0; d < HD; ++d) {
                        const int kq = (int)std::lrint(std::max(-127.0f, std::min(127.0f, kx[d] / ks)));
                        const int vq = (int)std::lrint(std::max(-127.0f, std::min(127.0f, vx[d] / vs)));
                        row[d] = (int8_t)kq; row[HD + d] = (int8_t)vq;
                        kref[ri + d] = (float)kq * ks; vref[ri + d] = (float)vq * vs;
                    }
                    std::memcpy(row + 2 * HD, &ks16, 2);
                    std::memcpy(row + 2 * HD + 2, &vs16, 2);
                } else {
                    uint16_t* row = (uint16_t*)kv.data() + (size_t)b * sb + (size_t)h * sh + (size_t)t * so;
                    for (int d = 0; d < HD; ++d) {
                        row[d] = h_bf16(kx[d]); row[HD + d] = h_bf16(vx[d]);
                        kref[ri + d] = h_f32(row[d]); vref[ri + d] = h_f32(row[HD + d]);
                    }
                }
            }

    /* Selections: each row 513 distinct pages from the hot set, a few rows with a dead page. */
    std::vector<int> hot(NB);
    for (int i = 0; i < NB; ++i) hot[i] = i;
    std::shuffle(hot.begin(), hot.end(), rng);
    hot.resize(HOT);
    std::vector<int32_t> sel((size_t)R * SP), su(R);
    for (int r = 0; r < R; ++r) {
        std::vector<int> pick = hot;
        std::shuffle(pick.begin(), pick.end(), rng);
        for (int i = 0; i < SP; ++i) sel[(size_t)r * SP + i] = pick[i];
        if (DEAD && (r % 5) == 0) sel[(size_t)r * SP + (r * 7) % ((NK + BS - 1) / BS)] = -1;
        su[r] = NK - (r % 4);                   /* 2049..2052 at the default: a partial last page */
        if (su[r] <= 0) su[r] = NK;
    }

    /* Q: [R, QH, 256] bf16, pitch 4096; gate: separate [R, QH, 256] bf16. */
    const long long q_rs = (long long)QH * HD, q_hs = HD;
    std::vector<uint16_t> q((size_t)R * QH * HD), gate((size_t)R * QH * HD);
    for (auto& x : q) x = h_bf16(nd(rng));
    for (auto& x : gate) x = h_bf16(nd(rng));

    /* device */
    void* d_kv; int32_t *d_sel, *d_su; uint16_t *d_q, *d_gate, *d_out[2]; uint8_t* d_q8[2]; float* d_sc[2];
    CK(hipMalloc(&d_kv, kv_bytes));
    CK(hipMemcpy(d_kv, kv.data(), kv_bytes, hipMemcpyHostToDevice));
    CK(hipMalloc(&d_sel, sel.size() * 4)); CK(hipMemcpy(d_sel, sel.data(), sel.size() * 4, hipMemcpyHostToDevice));
    CK(hipMalloc(&d_su, su.size() * 4));   CK(hipMemcpy(d_su, su.data(), su.size() * 4, hipMemcpyHostToDevice));
    CK(hipMalloc(&d_q, q.size() * 2));     CK(hipMemcpy(d_q, q.data(), q.size() * 2, hipMemcpyHostToDevice));
    CK(hipMalloc(&d_gate, gate.size() * 2)); CK(hipMemcpy(d_gate, gate.data(), gate.size() * 2, hipMemcpyHostToDevice));
    for (int i = 0; i < 2; ++i) {
        CK(hipMalloc(&d_out[i], (size_t)R * QH * HD * 2));
        CK(hipMalloc(&d_q8[i], (size_t)R * QH * HD));
        CK(hipMalloc(&d_sc[i], (size_t)R * QH * 2 * 4));
        CK(hipMemset(d_out[i], 0xff, (size_t)R * QH * HD * 2));
        CK(hipMemset(d_q8[i], 0x55, (size_t)R * QH * HD));
        CK(hipMemset(d_sc[i], 0, (size_t)R * QH * 2 * 4));
    }

    AttnArgs A{};
    A.q = d_q; A.kv = d_kv; A.bt = d_sel; A.su = d_su;
    A.total_q = R; A.num_seqs = R; A.uniform_qlen = 1;
    A.q_heads = QH; A.kv_heads = KVH; A.gqa = QH / KVH;
    A.waves_per_blk = pick_waves_for_gqa(QH / KVH);
    A.g_groups = (A.gqa + A.waves_per_blk - 1) / A.waves_per_blk;
    A.block_size = BS; A.max_blocks = SP; A.window = 0; A.causal = 1; A.splits = 1;
    A.scale = 1.0f / 16.0f;
    A.q_rs = q_rs; A.q_hs = q_hs; A.o_rs = (long long)QH * HD; A.o_hs = HD;
    A.kv_sb = sb; A.kv_sh = sh; A.kv_so = so; A.bt_rs = SP; A.bt_cs = 1;
    A.gate = d_gate; A.g_ld = HD; A.q8_ld = HD; A.s_ld = 2; A.q8_align4 = 1; A.q8_align2 = 1;

    hipStream_t s; CK(hipStreamCreate(&s));
    auto run = [&](int which) {
        AttnArgs a = A;
        a.out = d_out[which]; a.q8 = d_q8[which]; a.q8_scale = d_sc[which];
        int rc;
        if (which == 0) rc = I8 ? launch_attn_hd<256, true, ATTN_GHQ>(a, s) : launch_attn_hd<256, false, ATTN_GHQ>(a, s);
        else            rc = I8 ? launch_qsa_g8<true>(a, s) : launch_qsa_g8<false>(a, s);
        if (rc != 0) { std::fprintf(stderr, "kernel %d refused: %d (RADIANCE_V20_QSA_G8=0 set?)\n", which, rc); std::exit(1); }
    };
    float us[2];
    for (int w = 0; w < 2; ++w) {
        run(w); CK(hipStreamSynchronize(s));
        hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
        CK(hipEventRecord(e0, s));
        for (int i = 0; i < ITERS; ++i) run(w);
        CK(hipEventRecord(e1, s)); CK(hipEventSynchronize(e1));
        float ms; CK(hipEventElapsedTime(&ms, e0, e1));
        us[w] = ms * 1000.0f / ITERS;
    }

    std::vector<uint16_t> out[2]; std::vector<int8_t> q8[2]; std::vector<float> sc[2];
    for (int i = 0; i < 2; ++i) {
        out[i].resize((size_t)R * QH * HD); q8[i].resize((size_t)R * QH * HD); sc[i].resize((size_t)R * QH * 2);
        CK(hipMemcpy(out[i].data(), d_out[i], out[i].size() * 2, hipMemcpyDeviceToHost));
        CK(hipMemcpy(q8[i].data(), d_q8[i], q8[i].size(), hipMemcpyDeviceToHost));
        CK(hipMemcpy(sc[i].data(), d_sc[i], sc[i].size() * 4, hipMemcpyDeviceToHost));
    }

    /* agreement */
    double out_max = 0; long long out_ne = 0, q8_ne = 0; int q8_max = 0; double sc_rel = 0; long long nan_n = 0;
    for (size_t i = 0; i < out[0].size(); ++i) {
        const float a = h_f32(out[0][i]), b = h_f32(out[1][i]);
        if (std::isnan(a) || std::isnan(b)) { ++nan_n; continue; }
        if (out[0][i] != out[1][i]) ++out_ne;
        out_max = std::max(out_max, (double)std::fabs(a - b));
        if (q8[0][i] != q8[1][i]) { ++q8_ne; q8_max = std::max(q8_max, std::abs((int)q8[0][i] - (int)q8[1][i])); }
    }
    for (size_t i = 0; i < sc[0].size(); ++i)
        sc_rel = std::max(sc_rel, (double)std::fabs(sc[0][i] - sc[1][i]) / std::max(1e-30, (double)std::fabs(sc[0][i])));

    /* fp64 reference on sampled rows: sigmoid(gate) * bf16(attention), as the epilogue computes it */
    double err[2] = {0, 0};
    const int nsamp = std::min(R, 24);
    for (int si = 0; si < nsamp; ++si) {
        const int r = (int)((long long)si * R / nsamp);
        for (int h = 0; h < QH; ++h) {
            const int kh = h / (QH / KVH);
            std::vector<double> sco; std::vector<size_t> idx;
            for (int j = 0; j < su[r]; ++j) {
                const int pg = sel[(size_t)r * SP + j / BS];
                if (pg < 0) continue;
                const size_t ri = (((size_t)pg * KVH + kh) * BS + j % BS) * HD;
                double d = 0;
                for (int e = 0; e < HD; ++e) d += (double)h_f32(q[((size_t)r * QH + h) * HD + e]) * kref[ri + e];
                sco.push_back(d * A.scale); idx.push_back(ri);
            }
            double mx = -1e300; for (double x : sco) mx = std::max(mx, x);
            double l = 0; for (double& x : sco) { x = std::exp(x - mx); l += x; }
            for (int e = 0; e < HD; ++e) {
                double o = 0;
                for (size_t k = 0; k < sco.size(); ++k) o += sco[k] * vref[idx[k] + e];
                o /= l;
                const double g = h_f32(gate[((size_t)r * QH + h) * HD + e]);
                const double y = o / (1.0 + std::exp(-g));
                for (int w = 0; w < 2; ++w)
                    err[w] = std::max(err[w], std::fabs(y - (double)h_f32(out[w][((size_t)r * QH + h) * HD + e])));
            }
        }
    }

    const double keys = (double)R * QH * NK;
    std::printf("rows %d  keys %d  kv %s  dead %d\n", R, NK, I8 ? "i8" : "bf16", DEAD ? 1 : 0);
    std::printf("  per-head attn_paged_kernel   %9.1f us   (%.2f G head-keys/s)\n", us[0], keys / us[0] * 1e-3);
    std::printf("  attn_qsa_g8_kernel           %9.1f us   (%.2f G head-keys/s)   x%.2f\n", us[1], keys / us[1] * 1e-3, us[0] / us[1]);
    std::printf("  agreement: out max|d| %.3g, %lld of %zu bf16 differ; int8 codes %lld differ (max %d); scale rel %.3g; NaN %lld\n",
                out_max, out_ne, out[0].size(), q8_ne, q8_max, sc_rel, nan_n);
    std::printf("  vs fp64 reference (%d rows): per-head max|e| %.3g, g8 max|e| %.3g\n", nsamp, err[0], err[1]);
    const bool ok = nan_n == 0 && q8_max <= 1 && err[1] <= 2.0 * err[0] + 1e-3;
    std::printf("  %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
