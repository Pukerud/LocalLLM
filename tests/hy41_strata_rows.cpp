// CPU-only test of index arithmetic and reduction order in gsq_half_mv.
// Not a CUDA execution, a cuBLAS test or a model quality comparison.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <immintrin.h>
#include <vector>

struct float2 { float x, y; };
struct __half2 { std::uint16_t x, y; };
static_assert(sizeof(__half2) == 4);
struct Dim { int x, y; } threadIdx{}, blockIdx{}, blockDim{256, 1};
float2 __half22float2(__half2 a) { return {_cvtsh_ss(a.x), _cvtsh_ss(a.y)}; }
static float partial[20][32];
static int call;
// Execute larger lanes first. At each shuffle instruction the matching value
// from the higher lane has already been recorded before that lane's addition.
static float __shfl_down_sync(uint32_t mask, float v, int d) {
    const int lane = threadIdx.x & 31;
    if (mask != 0xffffffffu || call >= 20 || d != (16 >> (call % 5))) std::abort();
    auto* stage = partial[call++];
    stage[lane] = v;
    return lane + d < 32 ? stage[lane + d] : v;
}
#define __global__
#include "short_kernel.inc"
#undef __global__

int main() {
    constexpr int rows = 16;
    int checked = 0;
    unsigned state = 921;
    auto random = [&]() { state = 1664525u * state + 1013904223u; return (float(state >> 8) - 8388608.f) / 4194304.f; };
    double error = 0, total = 0, worst = 0;
    for (int n = 0; n < 96; ++n) {
        int width = 0;
        if (fread(&width, 4, 1, stdin) != 1 || (width != 1536 && width != 8192 && width != 16384)) return 1;
        const int pairs = width / 2;
        std::vector<__half2> w(rows * pairs);
        if (fread(w.data(), sizeof(__half2), w.size(), stdin) != w.size()) return 2;
        std::vector<float2> x(8 * pairs);
        for (auto& a : x) a = {random(), random()};
        for (int cols = 1; cols <= 8; ++cols) {
            std::vector<float> y(rows * (cols + 4), NAN);
            for (blockIdx.y = 0; blockIdx.y < (cols + 3) / 4; ++blockIdx.y) {
                for (blockIdx.x = 0; blockIdx.x <= rows / 8; ++blockIdx.x) {
                    for (threadIdx.x = 255; threadIdx.x >= 0; --threadIdx.x) {
                        call = 0;
                        if (cols == 1) gsq_half_mv<1>(w.data(), x.data(), y.data(), pairs, rows, cols);
                        else gsq_half_mv<4>(w.data(), x.data(), y.data(), pairs, rows, cols);
                    }
                }
            }
#ifdef GSQ_WIDTH_SCREEN
            if (cols == 1) {
                std::vector<float> proposed(rows * 2, NAN);
                for (blockIdx.x = 0; blockIdx.x <= rows / 8; ++blockIdx.x) {
                    for (threadIdx.x = 255; threadIdx.x >= 0; --threadIdx.x) {
                        call = 0;
                        switch (pairs) {
                        case 768: gsq_width_mv<768>(w.data(), x.data(), proposed.data(), rows); break;
                        case 4096: gsq_width_mv<4096>(w.data(), x.data(), proposed.data(), rows); break;
                        case 8192: gsq_width_mv<8192>(w.data(), x.data(), proposed.data(), rows); break;
                        default: return 6;
                        }
                    }
                }
                if (std::memcmp(y.data(), proposed.data(), rows * sizeof(float))) return 7;
                for (int i = rows; i < 2 * rows; ++i) if (!std::isnan(proposed[i])) return 8;
            }
#endif
            for (int i = 0; i < cols * rows; ++i) {
                double ref = 0, scale = 0;
                for (int k = 0; k < pairs; ++k) {
                    const auto a = __half22float2(w[(i % rows) * pairs + k]);
                    const auto v = x[(i / rows) * pairs + k];
                    const double p = double(a.x) * v.x, q = double(a.y) * v.y;
                    ref += p + q;
                    scale += std::abs(p) + std::abs(q);
                }
                const double diff = double(y[i]) - ref;
                if (!std::isfinite(diff) || scale == 0 || std::abs(diff) > 1e-6 + 2e-5 * scale) return 3;
                error += diff * diff;
                total += ref * ref;
                worst = std::max(worst, std::abs(diff));
                ++checked;
            }
            for (int i = cols * rows; i < (int)y.size(); ++i) if (!std::isnan(y[i])) return 4;
        }
    }
    if (fgetc(stdin) != EOF || checked != 55296 || total <= 0 || std::sqrt(error / total) > 2e-6) return 5;
#ifdef GSQ_WIDTH_SCREEN
    std::printf("WIDTH_HOST_OK: %d T=1 outputs bit-identical\n", 96 * rows);
#endif
    std::printf("HOST_WARP_OK: %d results, L2_rel %.9g, max_abs %.9g; no CUDA execution\n",
                checked, std::sqrt(error / total), worst);
}
