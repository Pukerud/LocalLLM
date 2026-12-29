// Development-only HY4.1 fast paths. Never prune the full-vocabulary draw.
#include <limits>
#if defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace {
#if defined(__SSE2__)
// Four independent lanes, strict improvement within a lane, first ID on ties
// across lanes. Check even the excluded token for NaN/Inf, as in the original.
int gsq_argmax(const float* logits, int excluded) {
    const auto blocked = _mm_set1_epi32(excluded);
    const auto exp = _mm_set1_epi32(0x7f800000);
    auto invalid = _mm_setzero_si128();
    auto ids = _mm_setr_epi32(0, 1, 2, 3);
    auto best_ids = ids;
    auto best = _mm_set1_ps(-std::numeric_limits<float>::infinity());
    for (int i = 0; i < 120832; i += 4) {
        const auto x = _mm_loadu_ps(logits+i);
        const auto bits = _mm_castps_si128(x);
        invalid = _mm_or_si128(invalid, _mm_cmpeq_epi32(_mm_and_si128(exp, bits), exp));
        const auto better = _mm_andnot_si128(_mm_cmpeq_epi32(ids, blocked), _mm_castps_si128(_mm_cmpgt_ps(x, best)));
        best_ids = _mm_or_si128(_mm_and_si128(better, ids), _mm_andnot_si128(better, best_ids));
        best = _mm_castsi128_ps(_mm_or_si128(_mm_and_si128(better, bits), _mm_andnot_si128(better, _mm_castps_si128(best))));
        ids = _mm_add_epi32(ids, _mm_set1_epi32(4));
    }
    if (_mm_movemask_epi8(invalid)) return -1;
    int winners[4];
    _mm_storeu_si128(reinterpret_cast<__m128i*>(winners), best_ids);
    int first = winners[0];
    for (int id : winners)
        if (logits[id] > logits[first] || (logits[id] == logits[first] && id < first)) first = id;
    return first;
}
#endif

// Input pairs are in ascending token order. A stable radix order of the
// descending IEEE-754 logits therefore preserves the secondary ID comparison,
// including -0 == +0. Never change actual floats or softmax accumulation order.
using GsqChoices = std::vector<std::pair<float, std::int32_t>>;
static std::uint32_t gsq_key(float x) {
    std::uint32_t u;
    static_assert(sizeof(x) == sizeof(u) && std::numeric_limits<float>::is_iec559);
    std::memcpy(&u, &x, sizeof(u));
    if (u == 0x80000000u) u = 0;
    return (u >> 31) ? u : (u ^ 0x7fffffffu);
}

static void gsq_full_order(GsqChoices& choices) {
    // One private scratch row per scheduler thread. No cache of draws, logits
    // or conversation state is consumed by the next call.
    thread_local GsqChoices scratch;
    scratch.resize(choices.size());
    std::uint32_t counts[4][256]{};
    for (const auto& pair : choices) {
        const auto key = gsq_key(pair.first);
        for (int pass = 0; pass < 4; ++pass) ++counts[pass][(key >> (pass*8)) & 255];
    }
    for (int pass = 0; pass < 4; ++pass) {
        auto& next = counts[pass];
        std::uint32_t cursor = 0;
        for (auto& n : next) {
            const auto start = cursor;
            cursor += n;
            n = start;
        }
        for (const auto& pair : choices) scratch[next[(gsq_key(pair.first) >> (pass*8)) & 255]++] = pair;
        choices.swap(scratch);
    }
}
} // namespace
