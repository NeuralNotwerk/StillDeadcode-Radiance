/* qsa_score_bench.hip -- timing and agreement of the QSA indexer's block score at prefill sizes:
 * qsa_score_tiled_kernel (RADIANCE_QSA_SCORE_TILED=1) against qsa_score_kernel<4>, on the same
 * synthetic queries, keys and page table (one sequence, n = 128, four heads).
 *
 * Build (standalone, no Radiance install needed):
 *   hipcc --offload-arch=gfx906 -O3 -std=c++17 -Iabi -Ikernelcommon -Icore -I. -Ilibgeneric \
 *         libgeneric/tools/qsa_score_bench.hip -o qsa_score_bench
 * Run:
 *   ./qsa_score_bench [M=768] [blocks=32768] [iters=10]
 *
 * The table holds a shuffled page per block, a negative id every 97th block and an id past the
 * store every 1009th (both score -inf), and the sequence's rows are [3, M - 5), so the rows no
 * sequence holds must stay unwritten. The two kernels sum in different orders, so the scores
 * agree to f32 rounding and not bit for bit. Reported: microseconds a call for each, the largest
 * |difference| over the finite scores against the largest |score|, whether the -inf and unwritten
 * cells are the same cells, and in how many rows the best block and the best 16 blocks are the
 * same. PASS: the same cells, and the largest difference under 1e-4 of the largest score. */
#include "libgeneric/gen_qsa_score.hip"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); std::exit(1); } } while (0)

static uint16_t h_bf16(float f) {
    uint32_t u; std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

int main(int argc, char** argv) {
    const long M      = argc > 1 ? std::atol(argv[1]) : 768;
    const long blocks = argc > 2 ? std::atol(argv[2]) : 32768;
    const int ITERS   = argc > 3 ? std::atoi(argv[3]) : 10;
    const int n = 128, heads = 4;
    if (M < 16 || blocks < 1) { std::fprintf(stderr, "need M >= 16 and blocks >= 1\n"); return 2; }

    std::mt19937 rng(9173);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<uint16_t> hq((size_t)M * heads * n), hk((size_t)blocks * n);
    for (auto& v : hq) v = h_bf16(nd(rng));
    for (auto& v : hk) v = h_bf16(nd(rng));
    std::vector<int32_t> hbt((size_t)blocks);
    std::iota(hbt.begin(), hbt.end(), 0);
    std::shuffle(hbt.begin(), hbt.end(), rng);
    for (long b = 0; b < blocks; ++b) {
        if (b % 97 == 96) hbt[b] = -1;
        if (b % 1009 == 1008) hbt[b] = (int32_t)blocks + 7;
    }
    const int32_t hcu[2] = { 3, (int32_t)(M - 5) }, hnc[1] = { (int32_t)blocks };

    uint16_t *dq, *dk; int32_t *dbt, *dcu, *dnc; float* dO[2];
    const size_t obytes = (size_t)M * blocks * 4;
    CK(hipMalloc((void**)&dq, hq.size() * 2));
    CK(hipMalloc((void**)&dk, hk.size() * 2));
    CK(hipMalloc((void**)&dbt, hbt.size() * 4));
    CK(hipMalloc((void**)&dcu, sizeof hcu));
    CK(hipMalloc((void**)&dnc, sizeof hnc));
    for (auto& o : dO) { CK(hipMalloc((void**)&o, obytes)); CK(hipMemset(o, 0x5a, obytes)); }
    CK(hipMemcpy(dq, hq.data(), hq.size() * 2, hipMemcpyHostToDevice));
    CK(hipMemcpy(dk, hk.data(), hk.size() * 2, hipMemcpyHostToDevice));
    CK(hipMemcpy(dbt, hbt.data(), hbt.size() * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(dcu, hcu, sizeof hcu, hipMemcpyHostToDevice));
    CK(hipMemcpy(dnc, hnc, sizeof hnc, hipMemcpyHostToDevice));

    ScoreP P{};
    P.q = dq; P.q_rs = heads * n;
    P.bk = dk; P.bk_rs = n; P.pages = blocks;
    P.bt = dbt; P.bt_rs = blocks; P.bt_cs = 1;
    P.cu = dcu; P.n_seq = 1;
    P.nc = dnc; P.nc_s = 1;
    P.M = M; P.nb = blocks; P.heads = heads;
    P.rn = std::sqrt((float)n);
    P.o_rs = blocks; P.o_cs = 1;

    auto run = [&](int which) {
        ScoreP R = P;
        R.o = dO[which];
        if (which == 0) {
            long gx = (blocks + kGroups - 1) / kGroups;
            if (gx > kMaxGridX) gx = kMaxGridX;
            qsa_score_kernel<4><<<dim3((unsigned)gx, (unsigned)M), dim3(kThr), 0, 0>>>(R);
        } else {
            long tx = (blocks + kTC - 1) / kTC;
            if (tx > kTMaxGridX) tx = kTMaxGridX;
            qsa_score_tiled_kernel<<<dim3((unsigned)tx, (unsigned)((M + kTR - 1) / kTR)),
                                     dim3(kThr), 0, 0>>>(R);
        }
    };
    double us[2];
    for (int w = 0; w < 2; ++w) {
        run(w);
        CK(hipDeviceSynchronize());
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < ITERS; ++i) run(w);
        CK(hipDeviceSynchronize());
        us[w] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / ITERS;
    }
    std::vector<float> a((size_t)M * blocks), b((size_t)M * blocks);
    CK(hipMemcpy(a.data(), dO[0], obytes, hipMemcpyDeviceToHost));
    CK(hipMemcpy(b.data(), dO[1], obytes, hipMemcpyDeviceToHost));

    uint32_t sentinel; std::memset(&sentinel, 0x5a, 4);
    auto bits = [](float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; };
    long cells_differ = 0, best_same = 0, best16_same = 0, live_rows = 0;
    double max_diff = 0.0, max_score = 0.0;
    const long k16 = std::min<long>(16, blocks);
    std::vector<int32_t> ia(blocks), ib(blocks);
    for (long m = 0; m < M; ++m) {
        const float* ra = a.data() + m * blocks;
        const float* rb = b.data() + m * blocks;
        bool written = false;
        for (long c = 0; c < blocks; ++c) {
            const bool sa = bits(ra[c]) == sentinel, sb = bits(rb[c]) == sentinel;
            const bool na = std::isinf(ra[c]), nb = std::isinf(rb[c]);
            if (sa != sb || na != nb) { ++cells_differ; continue; }
            if (sa || na) continue;
            written = true;
            max_diff = std::max(max_diff, (double)std::fabs(ra[c] - rb[c]));
            max_score = std::max(max_score, (double)std::fabs(ra[c]));
        }
        if (!written) continue;
        ++live_rows;
        auto top = [&](const float* r, std::vector<int32_t>& ix) {
            std::iota(ix.begin(), ix.end(), 0);
            std::partial_sort(ix.begin(), ix.begin() + k16, ix.end(),
                              [r](int32_t x, int32_t y) { return r[x] > r[y] || (r[x] == r[y] && x < y); });
        };
        top(ra, ia); top(rb, ib);
        best_same += ia[0] == ib[0];
        std::sort(ia.begin(), ia.begin() + k16); std::sort(ib.begin(), ib.begin() + k16);
        best16_same += std::equal(ia.begin(), ia.begin() + k16, ib.begin());
    }
    const double mac = (double)(M - 8) * blocks * heads * n;
    std::printf("M=%ld blocks=%ld n=%d heads=%d, %d iterations\n", M, blocks, n, heads, ITERS);
    std::printf("  a group a block  %10.1f us  %6.2fe12 MAC/s\n", us[0], mac / us[0] / 1e6);
    std::printf("  tiled fp16 pairs %10.1f us  %6.2fe12 MAC/s  %5.2fx\n", us[1], mac / us[1] / 1e6,
                us[0] / us[1]);
    std::printf("  largest |difference| %.3g, largest |score| %.3g\n", max_diff, max_score);
    std::printf("  -inf or unwritten cells that differ: %ld\n", cells_differ);
    std::printf("  rows with the same best block: %ld of %ld; the same best 16: %ld of %ld\n",
                best_same, live_rows, best16_same, live_rows);
    const bool ok = cells_differ == 0 && live_rows == M - 8 && max_diff <= 1e-4 * max_score;
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
