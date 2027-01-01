// CPU-only differential check of Strata .74; see scripts/hy41-strata/LICENSE.strata.
// Generated test headers grant SuffixInspector read access. No CUDA or inference.
#include "strata/spec/suffix_drafter.hpp"
#include "strata/spec/draft_policy.hpp"
#include "strata/spec/window_rule.hpp"
#include "strata/core/q4_opt.hpp"
#include "reference.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

namespace strata::spec {
struct SuffixInspector {
    static constexpr size_t slots = size_t{1} << 22;
    static_assert(sizeof(SuffixDrafter::Slot) == 32);
    template<class D> static void clean(const D& d) {
        assert(!d.size() && d.history().empty() && !d.last_match());
        for (const auto& s : d.table_) {
            assert(!s.key && !s.n);
            for (auto p : s.pos) assert(!p);
        }
    }
    // Find distinct trigrams using the actual key function. Every key
    // is odd. Mix homes just before and after wrap, not just one bucket.
    static std::array<std::vector<int32_t>,3> collisions() {
        SuffixDrafter probe(3, 64, 16);
        std::array<std::vector<int32_t>,3> ids;
        for (int i = 0; i < 50000000; ++i) {
            probe.hist_ = {0, 1 + i/248320, i%248320};
            const size_t j = ((probe.key_at(2)+1) & (slots-1))/2;
            if (j < ids.size() && ids[j].size() < 24) {
                ids[j].insert(ids[j].end(), probe.hist_.begin(), probe.hist_.end());
                if (ids[0].size()==24 && ids[1].size()==24 && ids[2].size()==24) break;
            }
        }
        for (const auto& group:ids) assert(group.size()==24);
        return ids;
    }
    static void wrapped(const SuffixDrafter& d, const std::vector<size_t>& homes) {
        for (size_t j = 0; j < homes.size(); ++j) {
            const auto& s = d.table_[(d.mask_+j)&d.mask_];
            assert(s.key && (s.key & d.mask_) == homes[j] && s.n == 1);
        }
    }
};
} // namespace strata::spec

namespace {
using namespace strata::spec;
constexpr size_t capacity = 1048576 + 4096;
using Ids = std::vector<int32_t>;
using Clock = std::chrono::steady_clock;
size_t probes = 0, nonempty = 0;

Ids synthetic(size_t n, int period=0, unsigned seed=74123) {
    std::mt19937 rng(seed + n);
    Ids ids(n);
    for (size_t i=0; i<n; ++i) {
        if (period) ids[i] = i % period;
        else if (i >= 97 && i % 137 < 26) ids[i] = ids[i-97];
        else ids[i] = rng() % 248320;
    }
    return ids;
}

void compare(ReferenceDrafter& a, SuffixDrafter& b, const Ids& ids) {
    assert(a.history() == b.history() && a.size() == b.size());
    for (size_t i=0; i<ids.size(); ++i) {
        a.append(ids[i]); b.append(ids[i]);
        std::array<int32_t,18> left{}, right{};
        const int cap = i % 17;
        const int n = a.propose(cap, left.data()+1);
        assert(n == b.propose(cap, right.data()+1) && n <= cap && left == right);
        assert(a.last_match() == b.last_match() && a.size() == b.size());
        ++probes; nonempty += n > 0;
        if (i % 11 == 0) {
            int32_t extra[] = {ids[i], 0, 248319};
            const int k = a.propose_after(extra, i%4, 3, left.data()+1);
            assert(k == b.propose_after(extra, i%4, 3, right.data()+1) && left == right);
            assert(a.last_match() == b.last_match() && a.size() == b.size());
            ++probes; nonempty += k > 0;
        }
    }
    assert(a.history() == b.history());
}

void parity() {
    ReferenceDrafter a(3,64,capacity);
    SuffixDrafter b(3,64,capacity);
    auto reset = [&] {
        a.reset(); b.reset();
        SuffixInspector::clean(a); SuffixInspector::clean(b);
    };
    reset();
    auto groups = SuffixInspector::collisions();
    auto& collision = groups[0];
    constexpr size_t last = SuffixInspector::slots-1;
    compare(a,b,collision);
    SuffixInspector::wrapped(b,std::vector<size_t>(8,last));
    reset();
    // Start at home 1, so the first clearing pass visits only the tail
    // of the run. Other keys from home 'last' probe past 1 into that tail.
    Ids mixed;
    for (int j : {1,2,0}) mixed.insert(mixed.end(),groups[j].begin(),groups[j].end());
    compare(a,b,mixed);
    std::vector<size_t> homes(24,last);
    std::fill_n(homes.begin()+2,8,1);
    std::fill_n(homes.begin()+10,8,3);
    SuffixInspector::wrapped(b,homes);
    reset();
    std::reverse(collision.begin(), collision.end());
    compare(a,b,collision);
    reset();
    for (int n : {0,1,2,3,4,3508,3515,28588,32767,32768,32769,1048576,3508}) {
        compare(a,b,synthetic(n));
        reset();
    }
    for (int p : {1,2,3,64}) {
        compare(a,b,synthetic(32768,p));
        reset();
    }
    // A slot can exchange the entire index with the solo drafter. No
    // side storage may depend on which drafter originally appended the IDs.
    ReferenceDrafter x(3,64,capacity);
    SuffixDrafter y(3,64,capacity);
    auto history = synthetic(3515);
    a.append(history.data(),history.size()); b.append(history.data(),history.size());
    compare(x,y,synthetic(28588,7));
    std::swap(a,x); std::swap(b,y);
    compare(a,b,synthetic(192,7)); reset();
    compare(x,y,history); x.reset(); y.reset();
    SuffixInspector::clean(x); SuffixInspector::clean(y);
    // A swap crosses the fast-path threshold in each direction. Include
    // the last admission token in the old history and reset twice.
    for (int n : {32767,32768}) {
        const auto prompt = synthetic(n);
        const auto other = synthetic(65535-n,0,90210);
        a.append(prompt.data(),prompt.size()); b.append(prompt.data(),prompt.size());
        x.append(other.data(),other.size()); y.append(other.data(),other.size());
        compare(a,b,{248319}); compare(x,y,{0});
        std::swap(a,x); std::swap(b,y);
        reset(); reset();
        compare(x,y,{0,1,2,0,1,2}); x.reset(); y.reset();
        SuffixInspector::clean(x); SuffixInspector::clean(y);
    }
    // Different layout and matching rules, including a saturated tiny table.
    for (const auto& cfg : {std::array<int,3>{3,64,8}, {4,64,10000}, {3,32,int(capacity)}}) {
        ReferenceDrafter r(cfg[0],cfg[1],cfg[2]);
        SuffixDrafter t(cfg[0],cfg[1],cfg[2]);
        compare(r,t,synthetic(3515)); r.reset(); t.reset();
        SuffixInspector::clean(t);
    }
    assert(nonempty > 100000);
    std::printf("parity Q4=%d proposals=%zu nonempty=%zu wrapped=8 mixed=24\n",
                int(strata::core::q4_opt_enabled()), probes, nonempty);
}

// The drafter and policy are distinct. Construct two valid, synthetic
// histories of policy observations. Only the price of a prior T4 differs.
// This is not a reconstruction of the cause of a particular live result.
int policy_case(double t4) {
    DraftPolicy policy(4);
    assert(!policy.fixed());
    policy.set_sizes(0x1e);
    WindowRuleIn window;
    window.cap = 2;
    const int start = choose_window(window);
    assert(start == 1);
    policy.observe(false,1,0,0,8);
    SuffixDrafter s(3,64,capacity);
    int32_t out[3]{};
    for (int k=1; k<=3; ++k) {
        s.reset();
        const auto ids = synthetic(32,k);
        s.append(ids.data(),ids.size());
        assert(s.propose(3,out) == k && s.last_match() >= 24);
        const auto p = policy.choose(start,k,s.last_match());
        assert(p.lookup && p.t == k+1 && !p.pad);
        policy.observe(true,p.t,k,s.last_match(),k==1 ? 14 : k==2 ? 18.5 : t4);
    }
    s.reset();
    for (int t : {1,2,3,4,5,6,1,2,3}) s.append(t);
    const int k = s.propose(3,out);
    assert(k == 3 && s.last_match() == 3 && out[0]==4 && out[1]==5 && out[2]==6);
    const auto p = policy.choose(start,k,s.last_match());
    assert(p.lookup == (p.t > 1));
    return p.t-1;
}

// Evict the working set from this host's 16 MiB L3 before each timed pass.
// This is a fixed cache disturbance, not a guarantee of cold data on all hosts.
std::vector<unsigned char> disturbance(64u << 20, 1);
struct Cost { double reset, append, total; };
template<class D> Cost measure(D& d, const std::vector<int64_t>& ids) {
    volatile unsigned char* bytes = disturbance.data();
    for (size_t i=0; i<disturbance.size(); i+=64) (void)bytes[i];
    const auto begin = Clock::now();
    d.reset();
    const auto middle = Clock::now();
    for (int64_t t : ids) d.append(int32_t(t));
    const auto end = Clock::now();
    assert(d.size() == ids.size() && d.history().back() == ids.back());
    auto ms = [](auto dt) { return std::chrono::duration<double,std::milli>(dt).count(); };
    return {ms(middle-begin), ms(end-middle), ms(end-begin)};
}

void timing() {
    ReferenceDrafter a(3,64,capacity);
    SuffixDrafter b(3,64,capacity);
    for (auto [prev,next] : {std::pair{3508,3508}, {3515,3515}, {3508,28588}, {28588,3508},
                            {28588,28588}, {32768,3508}, {32769,3508}, {131072,3508}, {1048576,3508},
                            // Solo prompt + 192 outputs, then batch prompt + one admission token.
                            {3700,28588}, {28780,3515}, {3516,3515}, {3509,3508}, {28589,3508}}) {
        // Reset cost depends on the OLD history. Use independent sequences
        // even at equal lengths, so reindexing cannot depend on warm keys.
        const auto before = synthetic(prev);
        const auto after = synthetic(next,0,90210);
        const std::vector<int64_t> input(after.begin(),after.end());
        auto pass = [&](auto& d) {
            d.reset();
            d.append(before.data(),before.size());
            return measure(d,input);
        };
        pass(a); pass(b);  // unscored warm-up
        for (int round=0; round<6; ++round) {
            for (int arm : {0,1,1,0}) {
                const auto c = arm ? pass(b) : pass(a);
                std::printf("sample %d %d %d %d %.6f %.6f %.6f\n",prev,next,round,arm,c.reset,c.append,c.total);
            }
            assert(a.history() == b.history() && a.history() == after);
        }
    }
}
} // namespace

int main() {
    parity();
    assert(policy_case(21.2) == 3 && policy_case(21.3) == 0);
    std::puts("synthetic policy: same 3-token proposal, T4 costs 21.2/21.3 ms -> 3/0 offered");
    if (strata::core::q4_opt_enabled()) timing();
    std::puts("PASS CPU suffix only; no model or CUDA execution");
}
