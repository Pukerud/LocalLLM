// CPU only. -fno-access-control on this test TU lets the test observe the full
// RNG state, without modifying the header or either separately linked object.
#include "strata/hy4flash_gguf/sampler.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cerrno>
#include <cfenv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <emmintrin.h>
#include <limits>
#include <random>
#include <stdexcept>
#include <unistd.h>
#ifdef DRAW_PROBE
#include "gsq_draw.cpp"
#endif

using namespace strata::hy4_flash;
constexpr int vocab = 120832;
constexpr int eos = 120025;
using Row = std::vector<float>;
static const std::vector<std::int32_t> history{0, 7, eos, 1, 7, 9, vocab-1};
static void check(bool ok) { if (!ok) throw std::runtime_error("CPU draw check failed"); }

static SamplerConfig config(std::uint64_t seed = 921, int exclude = -1) {
    SamplerConfig c{};
    c.temperature = .9f;
    c.seed = seed;
    c.excluded_token = exclude;
    return c;
}

static void record(std::int64_t id, std::uint64_t state) {
    check(std::fwrite(&id, sizeof(id), 1, stdout) == 1 && std::fwrite(&state, sizeof(state), 1, stdout) == 1);
}

#ifdef DRAW_PROBE
static int hits = 0, misses = 0;
#endif

static std::int64_t pick(Sampler& sampler, const Row& row) {
#ifdef USE_DRAW
    return sampler.pick_draw(row.data(), row.size(), history);
#else
    return sampler.pick(row.data(), row.size(), history);
#endif
}

// Require a commitment (1), an unchanged RNG and fallback (0), or test either (-1).
static void draw(Sampler& sampler, const Row& row, [[maybe_unused]] int expect = -1, bool invalid = false) {
    const auto start = sampler.state_;
#ifdef DRAW_PROBE
    auto state = start;
    GsqChoices scratch;
    int selected = gsq_try_draw(sampler.cfg_, row.data(), row.size(), state, scratch);
    check(expect == -1 || expect == (selected >= 0));
    if (selected < 0) { ++misses; check(state == start); }
    else { ++hits; check(state == start + 0x9e3779b97f4a7c15ull); }
#endif
    auto id = pick(sampler, row);
    check(invalid ? (id == -1 && sampler.state_ == start) :
          (id >= 0 && id < (int)row.size() && id != sampler.cfg_.excluded_token));
#ifdef DRAW_PROBE
    if (selected >= 0) check(selected == id && state == sampler.state_);
#endif
    record(id, sampler.state_);
}

static void cases() {
    const float inf = std::numeric_limits<float>::infinity();
    const float max = std::numeric_limits<float>::max();
    Row row(vocab, -80.f);
    row[7] = 0.f;
    for (auto seed : {0ull - 0x9e3779b97f4a7c15ull, 63433462ull}) {
#ifdef DRAW_PROBE
        std::uint64_t state = seed;
        check(next_unit(state) == (seed == 63433462ull ? 1.f : 0.f));
#endif
        Sampler s(config(seed));
        draw(s, row, 0);
        draw(s, row, 1);
    }
    // Two dominant tokens. Place the first reference CDF endpoint very close
    // to, then clearly outside, each side of the draw's safety interval.
    for (double shift : {0., -0x1p-22, 0x1p-22, -0x1p-19, 0x1p-19}) {
        const double p = 0.61850464344024658203125 + shift; // seed 8
        row[2] = float(.9f * std::log((1.-p)/p));
        Sampler s(config(8));
        draw(s, row, std::abs(shift) > 0x1p-20);
    }
    row[2] = -80.f;
    for (int i : {0, 1, 7, eos, vocab-1}) {
        Sampler s(config(8, i));
        float saved = row[i];
        for (float v : {inf, -inf, std::numeric_limits<float>::quiet_NaN()}) {
            row[i] = v;
            draw(s, row, 0, true);
        }
        row[i] = max;
        draw(s, row, i == 7 ? -1 : 1);
        row[i] = saved;
    }
    for (float x : {max, -max}) {
        row[10] = x;
        Sampler s(config());
        draw(s, row, 0);
    }
    row[10] = -80.f;
    for (int mode = 0; mode < 7; ++mode) {
        auto cfg = config();
        if (mode == 0) cfg.temperature = 0;
        if (mode == 1) cfg.temperature = std::nextafter(.9f, 1.f);
        if (mode == 2) cfg.top_k = 20;
        if (mode == 3) cfg.top_p = .999f;
        if (mode == 4) cfg.repeat_penalty = 1.05f;
        if (mode == 5) row.pop_back();
        if (mode == 6) row.resize(vocab+1);
        Sampler s(cfg);
        draw(s, row, 0);
    }
    row.resize(vocab);
    auto csr = _mm_getcsr();
    for (unsigned flag : {0x40u, 0x8000u, 0x2000u, 0x4000u, 0x6000u}) {
        _mm_setcsr(csr | flag);
        Sampler s(config());
        draw(s, row, 0);
        _mm_setcsr(csr);
    }
    // Interleave two real samplers with different seeds and EOS policies.
    Sampler a(config()), b(config(42, eos));
    std::mt19937 rand(173);
    const float high = std::nextafter(1.f, 0.f), low = std::nextafter(high, 0.f);
    check(low < high && low/.9f == high/.9f);
    for (int pass = 0; pass < 256; ++pass) {
        for (int i = 0; i < vocab; ++i) {
            float v = (int(rand()%1000001) - 500000) * .000031f;
            switch (pass % 12) {
            case 0: v = i%2 ? +0.f : -0.f; break;
            case 1: v = (int(rand()%64)-32) * std::numeric_limits<float>::denorm_min(); break;
            case 2: v = (int(rand()%51)-25) * .25f; break;
            case 3: v = -.9f * (rand()%12000) / 100.f; break; // clipped bin, subnormal expf and zeroes
            case 4: v = v * .0004f; break; // unsorted, all in one bin
            case 5: v = std::nextafter(-.9f * (i%2049) / 64.f, rand()%2 ? inf : -inf); break;
            case 6: v = i%3 ? high : low; break; // division creates ties
            case 7: v = i == 2 ? max : v; break;
            case 8: v = i == eos ? 80.f : v; break;
            default: break;
            }
            row[i] = v;
        }
        for (auto* slot : {&a, &b}) draw(*slot, row, pass%12 == 7 ? 0 : -1);
    }
#ifdef DRAW_PROBE
    check(hits > 300 && misses > 80);
    std::fprintf(stderr, "PROBE %d %d\n", hits, misses);
    hits = misses = 0;
    const double left = .25 + 0x1p-20, right = .75 - 0x1p-20;
    for (double t : {left, right}) {
        check(!gsq_interior(.25, .75, t, 1.));
        check(gsq_interior(.25, .75, std::nextafter(t, .5), 1.));
        check(!gsq_interior(.25, .75, std::nextafter(t, t == left ? 0. : 1.), 1.));
    }
#endif
    // Boundary after 32,768 equal masses, with the next 65,536 in a different bin.
    for (double shift : {0., -0x1p-22, 0x1p-22, -0x1p-19, 0x1p-19}) {
        const double p = 0.61850464344024658203125 + shift;
        std::fill(row.begin(), row.end(), -200.f);
        std::fill_n(row.begin(), 32768, 0.f);
        std::fill_n(row.begin()+32768, 65536, float(.9f * std::log(.5*(1.-p)/p)));
        Sampler s(config(8));
        draw(s, row, std::abs(shift) > 0x1p-20);
    }
    // Sticky flags are not sampler state. Preserve control bits and preexisting
    // flags; record newly raised flags separately rather than claiming identity.
    std::fill(row.begin(), row.end(), 0.f);
    row[9] = -72.f;
    Sampler flags(config(8));
    _mm_setcsr(0x1f81u);
    errno = 0;
    auto token = pick(flags, row);
    int err = errno;
    unsigned raised = _mm_getcsr();
    check((raised & ~0x3fu) == 0x1f80u && (raised & 1u) && token >= 0 && token < vocab);
    std::fprintf(stderr, "SIDE %u %d %d\n", raised & 0x3fu, std::fetestexcept(FE_ALL_EXCEPT), err);
    record(token, flags.state_);
    _mm_setcsr(csr);
    Sampler alternating(config());
    std::fill(row.begin(), row.end(), -150.f);
    for (int i = 0; i < 128; ++i) {
        row[7] = i%2 ? 0.f : max;
        draw(alternating, row, i%2);
    }
#ifdef DRAW_PROBE
    check(hits >= 66 && misses >= 67);
    std::fprintf(stderr, "EXTRA %d %d\n", hits, misses);
#endif
}

static void benchmark() {
    std::mt19937 rnd(921);
    for (const char* mode : {"uniform", "peaked", "ties", "flat", "greedy", "top20"}) {
        auto cfg = config();
        if (*mode == 'g') cfg.temperature = 0.f;
        if (std::strcmp(mode, "top20") == 0) cfg.top_k = 20;
        std::array<Row, 4> rows;
        for (auto& row : rows) {
            row.resize(vocab);
            for (auto& x : row) {
                x = (int(rnd()%1000001)-500000)*.000031f;
                if (*mode == 'f') x = 0;
                if (std::strcmp(mode,"ties") == 0) x = std::round(x*4.f)*.25f;
            }
            if (*mode == 'p') row[rnd()%vocab] = 25.f;
        }
        Sampler sampler(cfg);
        for (int i = 0; i < 64; ++i) {
            const auto start = std::chrono::steady_clock::now();
            auto id = pick(sampler, rows[i%4]);
            const auto end = std::chrono::steady_clock::now();
            check(id >= 0 && id < vocab);
            record(id, sampler.state_);
            std::fprintf(stderr, "%s %d %lld\n", mode, i,
                         (long long)std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count());
        }
    }
}

int main(int argc, char** argv) {
    check(getuid() == 1000 && geteuid() == 1000 && getenv("CUDA_VISIBLE_DEVICES") &&
          !*getenv("CUDA_VISIBLE_DEVICES") && getenv("NVIDIA_VISIBLE_DEVICES") &&
          std::string(getenv("NVIDIA_VISIBLE_DEVICES")) == "void" && argc == 2);
    if (std::string(argv[1]) == "cases") cases();
    else { check(std::string(argv[1]) == "time"); benchmark(); }
}
