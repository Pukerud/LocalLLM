// Private CPU experiment. The original sampler.cpp is compiled unchanged.
#include "strata/hy4flash_gguf/sampler.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include "gsq_sample.inc"

#if !defined(__x86_64__) || !defined(__SSE2__) || defined(__FAST_MATH__) || __FINITE_MATH_ONLY__
#error This experiment requires the reviewed IEEE x86-64 build
#endif

namespace strata::hy4_flash {
namespace {
#include "gsq_rng.inc"

bool gsq_interior(double prefix, double after, double target, double total) {
    const double margin = 0x1p-20 * total;
    return prefix + margin < target && target + margin < after;
}

// A negative result always means run the original algorithm from the start.
static int gsq_try_draw(const SamplerConfig& cfg, const float* logits, std::int64_t n,
                        std::uint64_t& state, GsqChoices& scratch) {
    static_assert(std::numeric_limits<float>::is_iec559 && std::numeric_limits<float>::digits == 24);
    static_assert(std::numeric_limits<double>::is_iec559 && std::numeric_limits<double>::digits == 53);
    if (!logits || n != 120832 || cfg.top_k != 0 || (_mm_getcsr() & ~0x3fu) != 0x1f80u ||
        cfg.temperature != .9f || cfg.top_p != 1.f || cfg.repeat_penalty != 1.f) return -1;
    // Check every input, even an excluded EOS. Scaling preserves monotonicity
    // but can introduce new ties, so rank scaled values, not the input logits.
    const int best = gsq_argmax(logits, cfg.excluded_token);
    if (best < 0) return -1;
    const float mx = logits[best] / cfg.temperature;
    if (!std::isfinite(mx)) return -1;
    std::uint64_t trial = state;
    const double u = next_unit(trial);
    if (!(u > 0. && u < 1.)) return -1; // next_unit casts to float, possibly 1

    constexpr int bins = 2048;
    double mass[bins]{};
    scratch.resize(n);
    for (int i = 0; i < n; ++i) {
        if (i == cfg.excluded_token) continue;
        const float x = logits[i] / cfg.temperature;
        if (!std::isfinite(x)) return -1;
        // Clamp the BIN only, before integer conversion. Even the last bin
        // contributes its entire expf mass; no top-k or tail approximation.
        const int b = static_cast<int>(64.f * std::min(mx - x, (bins - 1) / 64.f));
        scratch[i] = {x, b};
        mass[b] += static_cast<double>(std::exp(x - mx));
    }
    double total = 0.;
    for (double w : mass) total += w;
    if (!(total >= 1. && total <= n)) return -1;
    const double target = u * total;
    int bin = 0;
    double prefix = 0.;
    while (bin < bins && prefix + mass[bin] <= target) prefix += mass[bin++];
    if (bin == bins) return -1;

    // Stable compaction into the same buffer; original token IDs break ties.
    int count = 0;
    for (int i = 0; i < n; ++i)
        if (i != cfg.excluded_token && scratch[i].second == bin)
            scratch[count++] = {scratch[i].first, i};
    scratch.resize(count);
    const auto order = [](const auto& a, const auto& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    };
    if (!std::is_sorted(scratch.begin(), scratch.end(), order)) {
        if (count > 4096) gsq_full_order(scratch);
        else std::sort(scratch.begin(), scratch.end(), order);
    }
    // Prefixes use only positive additions. The error proof in README.md
    // includes the reference's per-token rounding of normalized probabilities.
    for (const auto& c : scratch) {
        const double after = prefix + static_cast<double>(std::exp(c.first - mx));
        if (target < after) {
            if (!gsq_interior(prefix, after, target, total)) return -1;
            state = trial;
            return c.second;
        }
        prefix = after;
    }
    return -1;
}
} // namespace

std::int64_t Sampler::pick_draw(const float* logits, std::int64_t n,
                                const std::vector<std::int32_t>& history) {
    const int id = gsq_try_draw(cfg_, logits, n, state_, cand_);
    if (id >= 0) return id;
    return pick(logits, n, history);
}
} // namespace strata::hy4_flash
