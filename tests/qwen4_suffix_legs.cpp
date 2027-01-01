// Host-only shape replay, Strata .74 MIT (scripts/hy41-strata/LICENSE.strata).
// No model, inference inputs, engine, GPU runtime, files or network. Only the
// lengths and continuation structure come from the signed-stock fixture.
#include "strata/spec/suffix_drafter.hpp"
#include "strata/core/q4_opt.hpp"
#include "reference.hpp"
#include <array>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <sys/resource.h>
#include <unistd.h>
#include <vector>

#ifdef NDEBUG
#error This test needs assertions
#endif

namespace {
using namespace strata::spec;
using Clock = std::chrono::steady_clock;
using Ids = std::vector<int64_t>;
constexpr size_t capacity = 1048576 + 4096;
constexpr size_t legs = 65;
struct Leg {
    Ids prompt, output;
};
using Trace = std::array<Leg, legs>;

Trace shapes() {
    std::mt19937 rng(74123);
    auto more = [&](Ids prefix, size_t end) {
        assert(prefix.size() < end);
        while (prefix.size() < end) {
            size_t i = prefix.size();
            int64_t t = i >= 97 && i % 137 < 26 ? prefix[i-97] : int64_t(rng() % 248320);
            prefix.push_back(t);
        }
        return prefix;
    };
    Trace trace;
    size_t i = 0;
    // A continuation is the preceding prompt plus all output so far. Batch
    // windows beyond the admission token do not touch this solo index.
    auto add = [&](Ids prompt, size_t emitted) {
        assert(i < legs);
        auto& l = trace[i++];
        l = {std::move(prompt), more({}, emitted)};
        auto full = l.prompt;
        full.insert(full.end(), l.output.begin(), l.output.end());
        return full;
    };
    for (size_t tail : {179,177,178,177,174}) {
        add(more({},3508),192);
        add(more({},28588),192);
        add(add(more({},3515),2),1);
        for (int j=0; j<3; ++j) add(more({},3515),1);
        add(add(more({},3508),2),1);
        for (int j=0; j<2; ++j) add(more({},3508),1);
        auto long_prefix = add(more({},28588),1);
        add(more(std::move(long_prefix),28780-tail),tail);
    }
    assert(i == legs);
    return trace;
}

template<class D> void initialize(D& d) {
    // The mixed warm-up ended in a 28,780-token history, NOT an empty index.
    std::mt19937 rng(90210);
    d.reset();
    for (int i=0; i<28780; ++i) d.append(int32_t(rng() % 248320));
}

void parity(const Trace& trace, ReferenceDrafter& a, SuffixDrafter& b) {
    initialize(a); initialize(b);
    size_t checked = 0, nonempty = 0;
    for (auto& l : trace) {
        assert(a.history() == b.history());
        a.reset(); b.reset();
        assert(!b.size() && !b.last_match());
        for (auto* ids : {&l.prompt, &l.output}) {
            for (int32_t token : *ids) {
                a.append(token); b.append(token);
                std::array<int32_t,5> x{}, y{};
                const int n = a.propose(3,x.data()+1);
                assert(n == b.propose(3,y.data()+1) && x == y && a.last_match() == b.last_match());
                nonempty += n != 0;
                ++checked;
            }
        }
        assert(a.history() == b.history() && b.size() == l.prompt.size() + l.output.size());
    }
    assert(nonempty > 0);
    std::printf("parity %zu %zu %zu\n", trace.size(),checked,nonempty);
}

struct Sample { long long reset, append; };
template<class D> void pass(const Trace& trace, D& d, const std::vector<unsigned char>& cache,
                            int disturbance, int group, int turn, int arm) {
    initialize(d);
    std::array<Sample,legs> samples;
    size_t previous = 28780, i = 0;
    for (const auto& l : trace) {
        assert(d.size()==previous && previous <= 32768);
        if (disturbance) {
            const volatile unsigned char* p = cache.data();
            for (size_t j=0; j<cache.size(); j+=64) (void)p[j];
        }
        auto begin = Clock::now();
        d.reset();
        auto split = Clock::now();
        for (int64_t t : l.prompt) d.append(int32_t(t));
        auto end = Clock::now();
        samples[i++] = {std::chrono::duration_cast<std::chrono::nanoseconds>(split-begin).count(),
                        std::chrono::duration_cast<std::chrono::nanoseconds>(end-split).count()};
        assert(d.size()==l.prompt.size() && d.history().back()==l.prompt.back());
        for (int64_t t : l.output) d.append(int32_t(t));
        previous = l.prompt.size()+l.output.size();
    }
    assert(i==legs && d.size()==28780);
    for (size_t j=0; j<legs; ++j)
        std::printf("leg %d %d %d %d %zu %lld %lld\n",disturbance,group,turn,arm,j,samples[j].reset,samples[j].append);
}

bool flag(const char* name, const char* value) {
    auto p = std::getenv(name);
    return p && std::strcmp(p, value) == 0;
}
} // namespace

int main(int argc, char**) {
    rlimit core{};
    if (argc!=1 || getuid()!=1000 || geteuid()!=1000 || getrlimit(RLIMIT_CORE,&core)!=0 || core.rlim_cur!=0 ||
        !flag("CUDA_VISIBLE_DEVICES","") || !flag("NVIDIA_VISIBLE_DEVICES","void") ||
        !(flag("STRATA_Q4_OPT","0") || flag("STRATA_Q4_OPT","1"))) return 2;
    const auto trace = shapes();
    ReferenceDrafter a(3,64,capacity);
    SuffixDrafter b(3,64,capacity);
    parity(trace,a,b);
    const bool enabled = strata::core::q4_opt_enabled();
    if (enabled) {
        const std::vector<unsigned char> cache(64u<<20,1);
        for (int disturbance : {0,1}) {
            for (int group=0; group<2; ++group) {
                int turn=0;
                for (int arm : {0,1,1,0}) {
                    if (arm) pass(trace,b,cache,disturbance,group,turn,arm);
                    else pass(trace,a,cache,disturbance,group,turn,arm);
                    ++turn;
                }
                assert(a.history()==b.history());
            }
        }
    }
    std::printf("complete %d\n",int(enabled));
}
