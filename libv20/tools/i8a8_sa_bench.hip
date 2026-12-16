/* i8a8_sa_bench.hip -- parity and timing of the plain int8 GEMM at prefill sizes on gfx906:
 * i8a8_sa_kernel (one output column a lane, activations as scalars) against i8a8_tiled_kernel
 * (RADIANCE_V20_I8A8_PREFETCH's pf argument both ways), on the same synthetic operands.
 *
 * Build (standalone, no Radiance install needed):
 *   hipcc --offload-arch=gfx906 -O3 -std=c++17 -ffp-contract=off -Iabi -Ikernelcommon -Ilibv20 \
 *         -Icore -I. libv20/tools/i8a8_sa_bench.hip -o i8a8_sa_bench
 * Run:
 *   ./i8a8_sa_bench [M=768] [N=12288] [K=2048] [iters=20]
 *
 * Reported: microseconds a call for the tiled kernel without and with its prefetch and for the
 * scalar-activation kernel, and whether the three bf16 outputs are bit-identical (they must be:
 * each (row, column, group) int32 sum is exact and the fold is the same expression). Exit status
 * 1 if any output differs. */
#include "libv20/v20_gemm_iqr.hip"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
    const int M     = argc > 1 ? std::atoi(argv[1]) : 768;
    const int N     = argc > 2 ? std::atoi(argv[2]) : 12288;
    const int K     = argc > 3 ? std::atoi(argv[3]) : 2048;
    const int ITERS = argc > 4 ? std::atoi(argv[4]) : 20;
    if (M < 17 || N < 1 || K < 128 || K % 128) { std::fprintf(stderr, "need M > 16, K a multiple of 128\n"); return 2; }
    const int G = K / 128;

    std::mt19937 rng(4321);
    std::uniform_int_distribution<int> code(-127, 127);
    std::uniform_real_distribution<float> sc(0.001f, 0.02f);
    std::vector<int8_t> hA((size_t)M * K), hB((size_t)N * K);
    std::vector<float> hAS((size_t)M * G);
    std::vector<uint16_t> hBS((size_t)N * G);
    for (auto& v : hA) v = (int8_t)code(rng);
    for (auto& v : hB) v = (int8_t)code(rng);
    for (auto& v : hAS) v = sc(rng);
    for (auto& v : hBS) v = h_bf16(sc(rng));

    int8_t *dA, *dB; float* dAS; uint16_t *dBS, *dY[3];
    CK(hipMalloc((void**)&dA, hA.size()));
    CK(hipMalloc((void**)&dB, hB.size()));
    CK(hipMalloc((void**)&dAS, hAS.size() * 4));
    CK(hipMalloc((void**)&dBS, hBS.size() * 2));
    for (auto& y : dY) CK(hipMalloc((void**)&y, (size_t)M * N * 2));
    CK(hipMemcpy(dA, hA.data(), hA.size(), hipMemcpyHostToDevice));
    CK(hipMemcpy(dB, hB.data(), hB.size(), hipMemcpyHostToDevice));
    CK(hipMemcpy(dAS, hAS.data(), hAS.size() * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(dBS, hBS.data(), hBS.size() * 2, hipMemcpyHostToDevice));

    const dim3 grid((unsigned)((N + 63) / 64), (unsigned)((M + 63) / 64)), block(256);
    auto run = [&](int which) {
        if (which == 2)
            i8a8_sa_kernel<<<grid, block, 0, 0>>>(dA, dAS, dB, dBS, dY[2], M, N, G, K, G, K, G, N);
        else
            i8a8_tiled_kernel<64, true, true><<<grid, block, 0, 0>>>(
                dA, dAS, dB, dBS, dY[which], M, N, G, K, G, K, G, N, which);
    };
    const char* name[3] = { "tiled pf=0", "tiled pf=1", "scalar-A  " };
    double us[3];
    for (int w = 0; w < 3; ++w) {
        for (int i = 0; i < 3; ++i) run(w);
        CK(hipDeviceSynchronize());
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < ITERS; ++i) run(w);
        CK(hipDeviceSynchronize());
        us[w] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / ITERS;
    }
    std::vector<uint16_t> hY[3];
    for (int w = 0; w < 3; ++w) {
        hY[w].resize((size_t)M * N);
        CK(hipMemcpy(hY[w].data(), dY[w], hY[w].size() * 2, hipMemcpyDeviceToHost));
    }
    long diff1 = 0, diff2 = 0;
    for (size_t i = 0; i < hY[0].size(); ++i) {
        diff1 += hY[1][i] != hY[0][i];
        diff2 += hY[2][i] != hY[0][i];
    }
    const double mac = 2.0 * (double)M * N * K;   /* a multiply and an add each */
    std::printf("M=%d N=%d K=%d, %d iterations\n", M, N, K, ITERS);
    for (int w = 0; w < 3; ++w)
        std::printf("  %s  %9.1f us  %6.2f TOPS  %5.2fx\n", name[w], us[w], mac / us[w] / 1e6,
                    us[0] / us[w]);
    std::printf("  outputs differing from tiled pf=0: pf=1 %ld, scalar-A %ld of %zu\n", diff1, diff2,
                hY[0].size());
    const bool ok = diff1 == 0 && diff2 == 0;
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
