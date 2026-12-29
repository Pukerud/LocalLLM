// Synthetic CPU rows, compiled identically against baseline and candidate.
#ifdef GSQ_LINK_OBJECT
#include "strata/hy4flash_gguf/sampler.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#else
#include "sampler.cpp"
#endif
#include <limits>
#include <random>
#include <stdexcept>
#include <unistd.h>

using namespace strata::hy4_flash;
constexpr int vocab = 120832;
static void check(bool ok) { if (!ok) throw std::runtime_error("sampler mismatch"); }

static void result(int id) { check(std::fwrite(&id, sizeof(id), 1, stdout) == 1); }

int main() {
    check(getuid() == 1000 && geteuid() == 1000 && getenv("CUDA_VISIBLE_DEVICES") &&
          !*getenv("CUDA_VISIBLE_DEVICES") && getenv("NVIDIA_VISIBLE_DEVICES") &&
          std::string(getenv("NVIDIA_VISIBLE_DEVICES")) == "void");
    std::mt19937 rng(921);
    std::vector<float> row(vocab);
    std::vector<std::int32_t> history{0, 2, 7, 7, 120025, vocab-1};
    const float inf = std::numeric_limits<float>::infinity();
    for (int exclude : {-1, 0, 1, 2, 3, 120025, vocab-1}) {
        SamplerConfig cfg{};
        cfg.seed = 921;
        cfg.excluded_token = exclude;
        Sampler greedy(cfg);
        std::fill(row.begin(), row.end(), -std::numeric_limits<float>::max());
        check(greedy.pick(row.data(), vocab, history) == (exclude == 0 ? 1 : 0));
        row[vocab-1] = -0.f;
        row[11] = 0.f;
        row[7] = -0.f;
        check(greedy.pick(row.data(), vocab, history) == 7);
        for (int idx : {0, 1, 2, 3, 120025, vocab-1}) {
            for (float v : {inf, -inf, std::numeric_limits<float>::quiet_NaN()}) {
                row[idx] = v;
                check(greedy.pick(row.data(), vocab, history) == -1);
            }
            row[idx] = 0;
        }
    }
    for (int pass = 0; pass < 10; ++pass) {
        for (auto& f : row) {
            if (pass == 0) f = rng()%2 ? -0.f : 0.f;
            else if (pass == 1) f = (int(rng()%64)-32)*std::numeric_limits<float>::denorm_min();
            else if (pass%2 == 0) f = (int(rng()%51)-25)*.25f;
            else f = (int(rng()%1000001)-500000)*.000031f;
        }
#ifdef CHECK_ORDER
        // Token equality alone can miss a change deep in a probability tail.
        GsqChoices expected;
        for (int j = 0; j < vocab; ++j) if (j != (pass%2 ? 120025 : -1)) expected.emplace_back(row[j], j);
        GsqChoices actual = expected;
        std::sort(expected.begin(), expected.end(), [](auto a, auto b) {
            return a.first > b.first || (a.first == b.first && a.second < b.second);
        });
        gsq_full_order(actual);
        check(actual == expected);
#endif
        for (int kind = 0; kind < 6; ++kind) {
            SamplerConfig cfg{};
            cfg.seed = 921+pass;
            cfg.excluded_token = pass%2 ? 120025 : -1;
            cfg.temperature = kind == 0 ? 0.f : .9f;
            cfg.top_p = kind == 2 ? .92f : 1.f;
            cfg.top_k = kind == 3 ? 20 : (kind == 4 ? 64 : 0);
            cfg.repeat_penalty = kind == 5 ? 1.05f : 1.f;
            Sampler sampler(cfg);
            for (int rep = 0; rep < 4; ++rep) {
                const int id = sampler.pick(row.data(), vocab, history);
                check(id >= 0 && id < vocab && id != cfg.excluded_token);
                result(id);
            }
        }
    }
    // Measure only sampler.pick(), not data setup or I/O. Four rotating rows.
    std::vector<std::vector<float>> inputs(4, row);
    for (auto& r : inputs) for (auto& f : r) f = (int(rng()%1000001)-500000)*.000031f;
    for (const char* name : {"full", "greedy", "top20"}) {
        SamplerConfig cfg{};
        cfg.temperature = name[0] == 'g' ? 0.f : .9f;
        cfg.top_k = name[0] == 't' ? 20 : 0;
        cfg.seed = 921;
        Sampler sampler(cfg);
        for (int i = 0; i < 68; ++i) {
            const auto start = std::chrono::steady_clock::now();
            const auto id = sampler.pick(inputs[i%4].data(), vocab, history);
            const auto end = std::chrono::steady_clock::now();
            check(id >= 0 && id < vocab);
            result(id);
            if (i >= 4) std::fprintf(stderr, "%s %.6f\n", name, std::chrono::duration<double, std::milli>(end-start).count());
        }
    }
}
