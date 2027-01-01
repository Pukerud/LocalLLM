// CPU-only simulator for the pinned Strata admission sites. No actual CUDA
// addresses, calls, libraries or tokens. Only ordinary host test buffers.
// Pinned Strata excerpts (MIT, scripts/hy41-strata/LICENSE.strata) are
// supplied by check_qwen4_admission.py, not copied into the repository.
#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <cassert>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <sys/mman.h>
#include <thread>
#include <vector>
#include <cuda_runtime.h>
#include "strata/core/conversation_memory.hpp"
#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/q4_opt.hpp"
#include "strata/kernels/kv_fp8.hpp"
#include "strata/platform/aux_cpus.hpp"
#include "strata/platform/home_cpus.hpp"
#include "strata/platform/thread_name.hpp"
#include "threads.inc"
#include "copy_flags.inc"
#include "slot_stages.inc"

namespace fake {
using Map = strata::kernels::KvStreamMap;
thread_local int dev = 0;
const auto caller = std::this_thread::get_id();
// Same-address and distinct-address views both occur with CUDA mapped host
// memory. Use inaccessible aliases for the latter; only fake copies translate.
struct Mapping { uint8_t *cpu, *alias; size_t bytes; int device; };
std::vector<Mapping> mappings;
template<class T> T* translate(T* p, size_t bytes) {
    const auto a = reinterpret_cast<uintptr_t>(p);
    for (const auto& m : mappings) {
        const auto b = reinterpret_cast<uintptr_t>(m.alias);
        if (a >= b && a-b < m.bytes) {
            assert(dev == m.device && bytes <= m.bytes-(a-b));
            return m.cpu + (a-b);
        }
    }
    return p;
}
struct Stream { int device; void* dst; const void* src; size_t bytes; };
Stream streams[8]{};
std::atomic<int> created{0};
// Direct copies use one private stream per logical device. Retain the
// addresses as submitted, not just the byte counts. A legacy-stream wait
// snapshots the record at that point, even when the next layer reuses it.
struct Transfer {
    void* dst;
    const void* src;
    size_t bytes;
    bool operator==(const Transfer&) const = default;
};
struct Event { bool created = false; size_t at = 0; } events[4];
bool direct = false, queued = false;
std::vector<int> barriers;
int fail_record = -1, fail_order = -1;
struct Trace {
    std::vector<Transfer> submitted;
    std::vector<size_t> ordered;
    std::vector<std::pair<size_t,Map>> refresh;
    size_t executed = 0;
    cudaStream_t stream = nullptr;
    std::vector<int64_t> calls;
    int syncs = 0, copies = 0, resets = 0, waits = 0;
    Map pending{};
    std::thread::id owner{};
};
std::array<Trace,4> log;
std::barrier together(4);
bool rendezvous = false;
int fail_copy = -1, fail_sync = -1, fail_dev = -1, throw_copy = -1, fail_wait = -1;
bool fail_get = false;
int fail_return = 0; // 1: stage worker, 2: caller
std::optional<uint64_t> room = uint64_t{13} << 30;
void drained() {
    for (const auto& t : log) assert(!t.pending.page_table && t.executed == t.submitted.size() && t.refresh.empty());
    for (const auto& s : streams) assert(!s.bytes);
}
void clear(bool wait, bool record=false, bool batch=false) {
    drained();
    for (auto& t : log) t = Trace{};
    direct = record; queued = batch;
    barriers.clear();
    fail_record = fail_order = -1;
    rendezvous = wait;
    fail_copy = fail_sync = fail_dev = throw_copy = fail_wait = -1;
    fail_get = false;
    fail_return = 0;
    auto pool = strata::core::segment_pool();
    assert(!pool || pool->live_requested() == 0);
}
void retire(Map& m) {
    if (!m.page_table) return;
    std::fill_n(m.page_table, m.n_blocks, -1);
    std::fill_n(m.slot_block, m.n_slots, -1);
    std::fill_n(m.slot_stamp, m.n_slots, -1);
    std::fill_n(m.slot_ref, m.n_slots, 0);
    std::fill_n(m.ctl, strata::kernels::kKvCtlInts, 0);
    m = {};
}
// One legal ordering, not a timing model. Don't make a legacy wait into
// a host barrier or let the next record extend a preceding wait.
void complete(Trace& t, size_t through) {
    assert(through <= t.submitted.size());
    while (t.executed < through) {
        const auto& x = t.submitted[t.executed++];
        std::memcpy(translate(x.dst,x.bytes), translate(x.src,x.bytes), x.bytes);
    }
}
} // namespace fake

namespace strata::core {
std::optional<uint64_t> available_host_bytes() { return fake::room; }
strata::kernels::QsaAttnPools qsa_attn_pools(const QsaState&) { std::abort(); }
}
namespace strata::kernels {
int64_t loop_extra_qsa_slots(int64_t, int64_t, int64_t) { return 0; }
int64_t loop_extra_gdn_slots(int64_t, int64_t, int64_t) { return 0; }
void kv_ring_restore(const QsaAttnPools&, const KvHostPools&, int, int64_t, int64_t, int64_t,
                     const QsaShapes&, void*) { std::abort(); }
void kv_stream_reset(const KvStreamMap& m, void* stream) {
    auto& t = fake::log[fake::dev];
    assert(!stream && !t.pending.page_table && m.page_table);
    // The real reset can exit the process on launch failure. It must not
    // occur on a worker or before every stage returned from its early copy.
    assert(std::this_thread::get_id() == fake::caller);
    if (fake::rendezvous) for (auto& part : fake::log) assert(part.syncs >= 4);
    if (fake::direct) {
        const size_t at = t.submitted.size();
        if (fake::queued) assert(!t.ordered.empty() && t.ordered.back()==at && !t.executed);
        else assert(t.executed==at);
        t.refresh.emplace_back(at,m);
    } else t.pending = m;  // completion delayed to the next device barrier
    t.calls.push_back(-3);
    ++t.resets;
}
}

extern "C" {
cudaError_t cudaGetDevice(int* d) { *d = fake::dev; return fake::fail_get ? cudaErrorUnknown : cudaSuccess; }
cudaError_t cudaSetDevice(int d) {
    assert(d >= 0 && d < 4);
    if (d == fake::fail_dev) return cudaErrorInvalidDevice;
    if (d == 0 && fake::dev == 1 && fake::fail_return == (std::this_thread::get_id() == fake::caller ? 2 : 1))
        return cudaErrorInvalidDevice;
    fake::dev = d;
    return cudaSuccess;
}
cudaError_t cudaGetLastError() { return cudaSuccess; }
const char* cudaGetErrorString(cudaError_t) { return "synthetic copy failure"; }
cudaError_t cudaStreamCreateWithFlags(cudaStream_t* stream, unsigned flags) {
    assert(flags == cudaStreamNonBlocking);
    const int i = fake::created++;
    assert(i < 8);
    fake::streams[i].device = fake::dev;
    *stream = reinterpret_cast<cudaStream_t>(&fake::streams[i]);
    return cudaSuccess;
}
cudaError_t cudaMemcpyAsync(void* dest, const void* src, size_t bytes, cudaMemcpyKind kind, cudaStream_t stream) {
    auto& s = *reinterpret_cast<fake::Stream*>(stream);
    auto& t = fake::log[fake::dev];
    assert(s.device == fake::dev && kind == cudaMemcpyDefault && dest && src && dest != src && bytes && !s.bytes);
    t.calls.push_back(bytes);
    ++t.copies;
    if (fake::dev == 1 && t.copies == fake::fail_copy) return cudaErrorMemoryAllocation;
    if (fake::dev == 2 && t.copies == fake::throw_copy) throw std::bad_alloc();
    if (fake::direct) {
        assert(fake::caller == std::this_thread::get_id() && (!t.stream || t.stream == stream));
        if (fake::queued) assert((fake::barriers == std::vector<int>{0,1,2,3}));
        t.stream = stream;
        t.submitted.push_back({dest,src,bytes});
    } else {
        s.dst = fake::translate(dest, bytes); s.src = fake::translate(src, bytes); s.bytes = bytes;
    }
    return cudaSuccess;
}
cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
    auto& s = *reinterpret_cast<fake::Stream*>(stream);
    auto& t = fake::log[fake::dev];
    assert(s.device == fake::dev && !fake::queued);
    if (fake::direct) {
        assert(t.stream == stream && t.executed+1 == t.submitted.size());
        fake::complete(t,t.submitted.size());
    } else {
        assert(s.bytes);
        std::memcpy(s.dst, s.src, s.bytes);
        s.bytes = 0;
    }
    ++t.waits;
    t.calls.push_back(-2);
    return fake::dev == 2 && t.waits == fake::fail_wait ? cudaErrorUnknown : cudaSuccess;
}
cudaError_t cudaDeviceSynchronize() {
    auto& t = fake::log[fake::dev];
    if (!t.syncs) {
        t.owner = std::this_thread::get_id();
        if (fake::rendezvous) fake::together.arrive_and_wait();
    }
    const auto expected = t.syncs < 4 ? t.owner : fake::caller;
    assert(expected == std::this_thread::get_id());
    t.calls.push_back(-1);
    if (fake::direct) {
        fake::barriers.push_back(fake::dev);
        for (auto& [at,map] : t.refresh) {
            fake::complete(t,at);
            fake::retire(map);
        }
        t.refresh.clear();
        fake::complete(t,t.submitted.size());
    } else fake::retire(t.pending);
    ++t.syncs;
    return fake::dev == 3 && t.syncs == fake::fail_sync ? cudaErrorUnknown : cudaSuccess;
}
cudaError_t cudaEventCreateWithFlags(cudaEvent_t* out, unsigned flags) {
    auto& ev = fake::events[fake::dev];
    assert(fake::queued && flags == cudaEventDisableTiming && !ev.created);
    ev.created = true;
    *out = reinterpret_cast<cudaEvent_t>(&ev);
    return cudaSuccess;
}
cudaError_t cudaEventRecord(cudaEvent_t handle, cudaStream_t stream) {
    auto& t = fake::log[fake::dev];
    auto& ev = fake::events[fake::dev];
    assert(fake::queued && ev.created && handle == reinterpret_cast<cudaEvent_t>(&ev));
    assert(stream && stream == t.stream && !t.executed && t.calls.back() > 0);
    t.calls.push_back(-4);
    if (fake::dev == fake::fail_record) return cudaErrorUnknown;
    ev.at = t.submitted.size();
    return cudaSuccess;
}
cudaError_t cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t handle, unsigned flags) {
    auto& t = fake::log[fake::dev];
    auto& ev = fake::events[fake::dev];
    assert(fake::queued && !stream && !flags && ev.created && handle == reinterpret_cast<cudaEvent_t>(&ev));
    assert(t.calls.back()==-4 && ev.at==t.submitted.size() && !t.executed);
    t.calls.push_back(-5);
    if (fake::dev == fake::fail_order) return cudaErrorUnknown;
    t.ordered.push_back(ev.at);
    return cudaSuccess;
}
// Reject everything else, including a host wait on an ordering event.
cudaError_t cudaStreamDestroy(cudaStream_t) { std::abort(); }
cudaError_t cudaEventDestroy(cudaEvent_t) { std::abort(); }
cudaError_t cudaEventSynchronize(cudaEvent_t) { std::abort(); }
cudaError_t cudaMemGetInfo(size_t*, size_t*) { std::abort(); }
cudaError_t cudaMalloc(void**, size_t) { std::abort(); }
cudaError_t cudaMallocHost(void**, size_t) { std::abort(); }
cudaError_t cudaFree(void*) { std::abort(); }
cudaError_t cudaFreeHost(void*) { std::abort(); }
cudaError_t cudaPointerGetAttributes(cudaPointerAttributes*, const void*) { std::abort(); }
}

namespace {
using namespace slot_stages;
struct GpuStage { int dev = 0; Session ss; };
struct Options { int batch=4, batch_groups=2, max_context=1048576, kv_resident=32768; std::string kv="int8"; };
struct Slot { bool active=false, cached=true; std::vector<int32_t> ids; };
using ConvCheckpoint = strata::core::ConversationCheckpoint;
// Reserve the original address extents but only touch the tested prefixes
// and suffix canaries. No file, GPU or pinned memory backs these mappings.
struct Payload {
    std::vector<std::span<uint8_t>> allocations, buffers;
    std::array<strata::core::QsaState,10> states{};
    uint8_t* reserve(size_t n, int access=PROT_READ|PROT_WRITE) {
        auto p = mmap(nullptr,n,access,MAP_PRIVATE|MAP_ANONYMOUS|MAP_NORESERVE,-1,0);
        assert(p != MAP_FAILED);
        return allocations.emplace_back(static_cast<uint8_t*>(p), n).data();
    }
    ~Payload() { for (auto a : allocations) assert(munmap(a.data(),a.size()) == 0); }
    void track(uint8_t* p, size_t n) {
        buffers.emplace_back(p, n+64);
        std::memset(p+n,0xc7,64);
    }
    template<class T> void make(T*& ptr, size_t n) {
        auto p = reserve(n*sizeof(T)+64);
        track(p,n*sizeof(T));
        ptr = reinterpret_cast<T*>(p);
    }
    void init(Session& s, int k, size_t cap, bool resident) {
        s.k = 8;
        s.max_cells = 1048576;
        s.layer_lo = cuts[k]; s.layer_hi = cuts[k+1];
        s.qsa_ord0 = s.layer_lo/4; s.qsa_alloc = (s.layer_hi-s.layer_lo)/4;
        s.gdn_ord0 = 3*s.qsa_ord0; s.gdn_alloc = 3*s.qsa_alloc;
        make(s.gdn_state, s.gdn_alloc*548864);
        make(s.ple_hist, 73728);
        s.qsa_states = states.data();
        for (int j = s.qsa_ord0; j < s.qsa_ord0+s.qsa_alloc; ++j) {
            auto& x = states[j];
            x.kv_mode = 1; x.kv_int8 = true; x.max_cells = s.max_cells;
            x.n_pages = 262144; x.n_slots = 8192; x.idx_pooled_rows = 262146;
            const size_t cells = (cap+3)/4*4;
            const size_t codes = x.n_pages*4*2*256, scales = codes/64*2;
            if (resident) {
                make(x.k_q, x.n_slots*2048); make(x.v_q, x.n_slots*2048);
                make(x.k_scale, x.n_slots*32); make(x.v_scale, x.n_slots*32);
            }
            x.host_allocation_bytes = x.n_pages*4224+1024;
            auto h = x.host_cpu_base = reserve(x.host_allocation_bytes);
            auto d = x.host_device_base = j%2 ? reserve(x.host_allocation_bytes,PROT_NONE) : h;
            fake::mappings.push_back({h,d,x.host_allocation_bytes,k});
            x.host.k_q = reinterpret_cast<int8_t*>(d);
            x.host.v_q = reinterpret_cast<int8_t*>(d+codes);
            x.host.k_scale = reinterpret_cast<uint16_t*>(d+2*codes);
            x.host.v_scale = reinterpret_cast<uint16_t*>(d+2*codes+scales);
            track(h,512*cells); track(h+codes,512*cells);
            track(h+2*codes,16*cells); track(h+2*codes+scales,16*cells);
            make(x.idx_tail, 384); make(x.idx_dead, 128); make(x.idx_block_pos, 1);
            x.idx_pooled_allocation_bytes = x.idx_pooled_rows*128*sizeof(float);
            auto pooled = reserve(x.idx_pooled_allocation_bytes);
            x.idx_pooled = x.idx_pooled_allocation = reinterpret_cast<float*>(pooled);
            track(pooled,(cap/4+1)*512);
            auto& m = x.map;
            m.n_blocks = x.n_pages; m.n_slots = x.n_slots;
            make(m.page_table, m.n_blocks); x.page_table = m.page_table;
            make(m.slot_block, m.n_slots); make(m.slot_stamp, m.n_slots); make(m.slot_ref, m.n_slots);
            make(m.ctl, 16); make(m.miss_block, m.n_slots); make(m.miss_slot, m.n_slots);
        }
    }
    void fill(unsigned salt) {
        for (auto& a : buffers) {
            ++salt;
            for (size_t i=0; i<a.size()-64; ++i) a[i] = uint8_t(i*97 + (i>>8)*31 + salt*47);
        }
    }
    void check() const {
        for (auto v : buffers) assert(std::all_of(v.end()-64, v.end(), [](auto c) { return c==0xc7; }));
    }
    // The image reference evicts all pages. The resident control instead
    // copies page data and map, keeps the target's counters and leaves both
    // miss arrays untouched. Arbitrary test bytes, not a valid live cache.
    void expected_residency(const Payload& from) {
        for (size_t j=0;j<states.size();++j) {
            const auto& a=from.states[j];
            auto& b=states[j];
            if (!a.k_q) continue;
            std::memcpy(b.k_q,a.k_q,32768*512); std::memcpy(b.v_q,a.v_q,32768*512);
            std::memcpy(b.k_scale,a.k_scale,32768*16); std::memcpy(b.v_scale,a.v_scale,32768*16);
            std::memcpy(b.map.page_table,a.map.page_table,1048576);
            std::memcpy(b.map.slot_block,a.map.slot_block,32768);
            std::memcpy(b.map.slot_stamp,a.map.slot_stamp,32768);
            std::memcpy(b.map.slot_ref,a.map.slot_ref,32768);
            std::memcpy(b.map.ctl,a.map.ctl,16);
            std::fill_n(b.map.ctl+4,12,193);
        }
    }
    void prepare(unsigned salt) {
        fill(salt);
        for (auto& a:states) if (a.map.ctl) std::fill_n(a.map.ctl+4,12,193);
    }
    void snapshot(const Payload& from) {
        assert(buffers.size()==from.buffers.size());
        for (size_t i=0;i<buffers.size();++i) {
            auto a=buffers[i], b=from.buffers[i];
            assert(a.size()==b.size());
            std::memcpy(a.data(),b.data(),b.size());
        }
    }
    void compare(const Payload& other) const {
        assert(buffers.size()==other.buffers.size());
        for (size_t i=0;i<buffers.size();++i) {
            const auto a = buffers[i], b = other.buffers[i];
            assert(a.size()==b.size() && std::memcmp(a.data(),b.data(),a.size())==0);
        }
    }
};
struct Fixture {
    Geometry g = strata::core::kCompiledGeometry;
    Options o;
    Session ss;
    std::vector<std::unique_ptr<GpuStage>> stages;
    Slots bslot_ss{4};
    Slot bs[4];
    Payload src[4], data[4][4];
    StageThreads ckpt_threads;
    std::vector<int32_t> live, req_imgs, live_imgs;
    bool slot_copy_direct=false, batch_df2=false, batch_mtp=false, use_df2=false, use_mtp=false;
    bool geni=false, piped=true, inflight=false, in_prompt_read=false;
    bool pipe_inflight() const { return inflight; }
    int stock = 0, parks = 0, publications = 0;
    void park_slot(int b) { assert(b>=0 && b<4 && !bs[b].active); ++parks; }
    explicit Fixture(size_t cap, bool resident=false) {
        for (int k=0; k<4; ++k) {
            if (k) { stages.push_back(std::make_unique<GpuStage>()); stages.back()->dev=k; }
            src[k].init(k ? stages[k-1]->ss : ss, k, cap, resident);
            auto& v = bslot_ss[k]; v.resize(4);
            for (int b=0; b<4; ++b) {
                v[b] = std::make_unique<Session>();
                data[b][k].init(*v[b], k, cap, resident);
            }
        }
    }
    bool copy_to_slot(int b, const std::vector<int32_t>& ids, std::string& e) {
        ++stock;
        const int64_t upto = ids.size();
#include "serial.inc"
        return true;
    }
    bool copy_from_slot(int b, const ConvCheckpoint* at, std::string& e) {
        const int64_t upto = at ? at->ids.size() : bs[b].ids.size();
        assert(!at || at->stage_parts.size() == stages.size());
#include "reverse.inc"
        return true;
    }
    int admission(int admit_slot=1, bool cancelled=false, int produced_n=1, int admit_max_new=192,
                  const char* finish="length", int extra=0) {
        using Clock = std::chrono::steady_clock;
        const int64_t p = int64_t(live.size()) + extra;
        std::string err;
#include "admit.inc"
            ++publications;
            return 0;
        }
        (void)tc0; (void)tc1;
        return 3;
    }
    void equal(size_t n, unsigned salt, int slot=1) {
        live.resize(n);
        for (size_t i=0;i<n;++i) live[i]=int32_t((salt+17*i)%248320);
        const int reference = (slot+3)%4, other = (slot+1)%4;
        for (size_t k=0;k<4;++k) {
            src[k].fill(salt+53*k);
            // Identical old prefixes and trailing bytes, unlike the new source.
            data[reference][k].fill(salt+1); data[slot][k].fill(salt+1);
        }
        fake::clear(false);
        std::string err;
        assert(copy_to_slot(reference,live,err));
        const auto ref = fake::log;
        int before=stock, posted=publications;
        fake::clear(true);
        bs[other].active=true;
        assert(admission(slot)==0 && stock==before && fake::dev==0 && publications==posted+1);
        assert(bs[other].active);
        bs[other].active=false;
        size_t bytes=0, early=0;
        for (int k=0; k<4; ++k) {
            auto& t=fake::log[k];
            assert(t.owner==ref[k].owner ? k==0 : k!=0);
            for (int j=0;j<k;++j) assert(t.owner!=fake::log[j].owner);
            assert(t.calls==ref[k].calls && t.copies==t.waits && t.resets==(cuts[k+1]-cuts[k])/4);
            assert(!t.pending.page_table && t.syncs==t.resets+4);
            int syncs=0;
            for (auto x:t.calls) {
                if (x==-1) ++syncs;
                if (x>0) { bytes+=size_t(x); if (syncs<4) early+=size_t(x); }
            }
            auto& to=*bslot_ss[k][slot];
            assert(to.ple_prev[0]==(n>=2 ? live[n-2] : -1) && to.ple_prev[1]==live[n-1]);
            data[reference][k].compare(data[slot][k]);
            src[k].check();
            for (auto& d : data) d[k].check();
        }
        constexpr size_t checkpoint = 2*(30*548864*4+4*73728*4+10*(1536+512+4))+10*512;
        const size_t layer = ((n+3)/4)*4224+(n/4+1)*512;
        assert(bytes==checkpoint+20*layer && early==checkpoint+4*layer && fake::created==7);
        std::printf("serial == joined stages, slot=%d prefix=%zu copy_bytes=%zu early_bytes=%zu\n",slot,n,bytes,early);
    }
    // Model a later turn by restoring each otherwise identical slot to
    // freshly overwritten main sessions. Test full and prefix hand-back,
    // then re-admit that state. No model calls or native cache selection.
    void handback() {
        std::string err;
        equal(3508,73);
        fake::clear(false);
        ConvCheckpoint ck;
        ck.stage_parts.resize(3);
        for (int k=0;k<4;++k) {
            const strata::core::OnDevice on(k);
            auto& part = k ? ck.stage_parts[k-1] : ck;
            part.ids = live;
            assert(cudaDeviceSynchronize()==cudaSuccess);
            assert(strata::core::conversation_checkpoint_save(part,k ? stages[k-1]->ss : ss,g,err));
            // Deliberately different running state at the earlier boundary.
            part.gdn.front() ^= 0x5a;
        }
        equal(3515,73);
        bs[0].ids = bs[1].ids = live;
        assert(std::equal(ck.ids.begin(),ck.ids.end(),live.begin()));
        for (const bool prefix : {false,true}) {
            live = prefix ? ck.ids : bs[1].ids;
            for (int b : {0,1}) {
                for (auto& p:src) p.fill(219);
                fake::clear(false);
                assert(copy_from_slot(b,prefix ? &ck : nullptr,err) && fake::dev==0);
                for (int k=0;k<4;++k) {
                    const auto& main = k ? stages[k-1]->ss : ss;
                    const auto& part = k ? ck.stage_parts[k-1] : ck;
                    assert(main.ple_prev[0]==live[live.size()-2] && main.ple_prev[1]==live.back());
                    const auto first = *reinterpret_cast<const uint8_t*>(main.gdn_state);
                    assert(first == (prefix ? part.gdn.front() : part.gdn.front()^0x5a));
                    assert(!fake::log[k].pending.page_table && fake::log[k].resets==main.qsa_alloc);
                    src[k].check();
                }
                // Use slots 2 and 3 to compare re-admission from the two
                // hand-backs, including all touched fields and canaries.
                for (auto& p:data[2+b]) p.fill(19);
                if (!b) {
                    fake::clear(false);
                    assert(copy_to_slot(2,live,err));
                } else {
                    const int before=stock, posted=publications, parked=parks;
                    fake::clear(true);
                    assert(admission(3,true)==3 && admission(3,true)==3);
                    assert(parked==parks && posted==publications);
                    assert(admission(3)==0 && stock==before && publications==posted+1);
                    for (int k=0;k<4;++k) {
                        data[2][k].compare(data[3][k]);
                        data[0][k].compare(data[1][k]);
                        for (auto& d:data) d[k].check();
                    }
                }
            }
            std::printf("stock hand-back + re-admit equal: %zu (checkpoint=%d)\n", live.size(),int(prefix));
        }
    }
    // Independent INT8 byte and address oracle for full direct transfers.
    // The checkpoint's spare row is written before the pooled K/V copy.
    void audit_direct(int b, bool into, bool batch, bool resident, int missing=-1) {
        fake::drained();
        assert((fake::barriers==std::vector<int>{0,1,2,3,0,1,2,3}) && fake::dev==0);
        const size_t n=live.size(), pages=(n+3)/4, rows=n/4+1;
        size_t bytes=0, count=0, orders=0, resets=0;
        for (int k=0;k<4;++k) {
            const auto& t=fake::log[k];
            const Session& main = k ? stages[k-1]->ss : ss;
            const Session& slot = *bslot_ss[k][b];
            const auto& from = into ? main : slot;
            const auto& to = into ? slot : main;
            const int layers=(cuts[k+1]-cuts[k])/4;
            assert(t.owner==fake::caller && t.syncs==2 && t.waits==(batch ? 0 : t.copies));
            assert(t.calls.front()==-1 && t.calls.back()==-1);
            assert(to.ple_prev[0]==(n==1 ? -1 : live[n-2]) && to.ple_prev[1]==live.back());
            std::vector<fake::Transfer> expected;
            std::vector<size_t> waits;
            auto add=[&](void* dst,const void* src,size_t size){expected.push_back({dst,src,size});};
            add(to.gdn_state,from.gdn_state,layers*3*548864*4);
            add(to.ple_hist,from.ple_hist,73728*4);
            for (int j=cuts[k]/4;j<cuts[k+1]/4;++j) {
                const auto& x=from.qsa_states[j]; const auto& y=to.qsa_states[j];
                add(y.idx_tail,x.idx_tail,1536); add(y.idx_dead,x.idx_dead,512);
                add(y.idx_block_pos,x.idx_block_pos,4);
                add(y.idx_pooled+(rows-1)*128,x.idx_dead,512);
            }
            int evicted=0;
            for (int j=cuts[k]/4;j<cuts[k+1]/4;++j) {
                const auto& x=from.qsa_states[j]; const auto& y=to.qsa_states[j];
                add(y.host.k_q,x.host.k_q,pages*2048); add(y.host.v_q,x.host.v_q,pages*2048);
                add(y.host.k_scale,x.host.k_scale,pages*64); add(y.host.v_scale,x.host.v_scale,pages*64);
                add(y.idx_pooled,x.idx_pooled,rows*512);
                if (batch) waits.push_back(expected.size());
                if (!resident || j==missing) { ++evicted; continue; }
                add(y.k_q,x.k_q,32768*512); add(y.v_q,x.v_q,32768*512);
                add(y.k_scale,x.k_scale,32768*16); add(y.v_scale,x.v_scale,32768*16);
                add(y.map.page_table,x.map.page_table,1048576);
                add(y.map.slot_block,x.map.slot_block,32768);
                add(y.map.slot_stamp,x.map.slot_stamp,32768);
                add(y.map.slot_ref,x.map.slot_ref,32768);
                add(y.map.ctl,x.map.ctl,16);
            }
            assert(t.submitted==expected && t.ordered==waits && t.resets==evicted);
            assert(std::count(t.calls.begin(),t.calls.end(),-4)==(batch ? layers : 0));
            assert(std::count(t.calls.begin(),t.calls.end(),-5)==(batch ? layers : 0));
            for (const auto& op:t.submitted) bytes+=op.bytes;
            count+=t.copies; orders+=t.ordered.size(); resets+=t.resets;
            src[k].check();
            for (auto& x:data) x[k].check();
        }
        assert(count==98+9*(10-resets));
        assert(bytes==30*548864*4+4*73728*4+10*(2564+4224*pages+512*rows)+
                      (10-resets)*(8192*4224+1048576+3*32768+16));
        std::printf("%s n=%zu copies=%zu bytes=%zu ordered=%zu resets=%zu\n",
                    into ? "admit" : "return",n,count,bytes,orders,resets);
    }
    void direct_paths(const std::string& label) {
        const bool batch=label!="blocking", prefix=label=="prefix", resident=label=="resident";
        struct { int drops=0; void take_reuse(){++drops;} } conversations;
#include "direct.inc"
        assert(slot_copy_direct && slot_copy_batchsync_env()==batch && !batch_mtp && !batch_df2);
        std::string err;
        // Exact stock admission through tc1. Parking is a counted stub and
        // publication is a sentinel at the first post-copy statement.
        auto admit=[&]() {
            using Clock = std::chrono::steady_clock;
            const int admit_slot=1, produced_n=1, admit_max_new=192;
            const bool cancelled=false;
            const char* finish="length";
            const int64_t p=live.size();
#include "stock_admit.inc"
                ++publications;
            }
            (void)tc0; (void)tc1;
            return cont;
        };
        // The first fixture uses the original image loops as the independent
        // reference. Equal unused tails detect a too-wide last-page copy.
        auto forward=[&](size_t n, bool hole=false) {
            live.resize(n);
            for (size_t i=0;i<n;++i) live[i]=int32_t((i*29+17)%248320);
            bs[1].ids=live;
            for (int k=0;k<4;++k) {
                src[k].fill(43+k); data[0][k].prepare(92+k); data[1][k].prepare(92+k);
            }
            fake::clear(false);
            assert(this->copy_to_slot(0,live,err));
            auto& pool=src[1].states[3].k_q;
            auto* saved=pool;
            if (hole) { assert(resident && saved); pool=nullptr; }
            const int before=publications;
            fake::clear(false,true,batch);
            assert(admit() && publications==before+1);
            audit_direct(1,true,batch,resident,hole ? 3 : -1);
            for (int k=0;k<4;++k) {
                if (resident) data[0][k].expected_residency(src[k]);
                data[0][k].compare(data[1][k]);
            }
            pool=saved;
        };
        if (label=="queued") for (size_t n:{1,4,3508,28588,32768}) forward(n);
        if (resident) forward(3508,true);
        forward(3515);
        ConvCheckpoint ck;
        ck.stage_parts.resize(3);
        fake::clear(false);
        for (int k=0;k<4;++k) {
            const strata::core::OnDevice on(k);
            auto& part=k ? ck.stage_parts[k-1] : ck;
            part.ids.assign(live.begin(),live.end()-7);
            assert(cudaDeviceSynchronize()==cudaSuccess);
            assert(strata::core::conversation_checkpoint_save(part,*bslot_ss[k][1],g,err));
            part.gdn.front()^=0x5a;
        }
        for (auto* at:{static_cast<ConvCheckpoint*>(nullptr),&ck}) {
            fake::clear(false);
            for (int k=0;k<4;++k) src[k].prepare(118+k);
            assert(this->copy_from_slot(1,at,err));
            for (int k=0;k<4;++k) {
                data[0][k].snapshot(src[k]);
                if (!at && resident) data[0][k].expected_residency(data[1][k]);
                src[k].prepare(118+k);
            }
            fake::clear(false,!at || prefix,!at && batch);
            assert(copy_from_slot(1,at,err) && fake::dev==0);
            fake::drained();
            if (!at) audit_direct(1,false,batch,resident);
            for (int k=0;k<4;++k) {
                data[0][k].compare(src[k]);
                src[k].check(); data[1][k].check();
                if (!at) continue;
                const auto& part=k ? ck.stage_parts[k-1] : ck;
                const auto& main=k ? stages[k-1]->ss : ss;
                const auto& t=fake::log[k];
                assert(main.ple_prev[1]==part.ids.back() && *reinterpret_cast<uint8_t*>(main.gdn_state)==part.gdn.front());
                assert(t.ordered.empty() && t.copies==t.waits && t.resets==main.qsa_alloc);
                assert(t.syncs==4+(prefix ? 0 : main.qsa_alloc));
                if (prefix) assert(t.copies==2+9*main.qsa_alloc);
            }
        }
        assert(conversations.drops==2 && fake::created==4);
        for (const auto& ev:fake::events) assert(ev.created==batch);
        if (label=="queued") {
            auto failure=[&](int syncs) {
                bs[1].cached=true;
                const int before=publications;
                err.clear();
                assert(!admit() && !err.empty() && !bs[1].cached && publications==before && fake::dev==0);
                fake::drained();
                for (const auto& t:fake::log) assert(t.syncs==syncs && t.calls.back()==-1);
                if (syncs==1) for (const auto& t:fake::log) assert(t.submitted.empty());
            };
            for (int stage:{1,2}) { fake::clear(false,true,true); fake::fail_sync=stage; failure(stage); }
            for (int i:{1,14,20,29}) { fake::clear(false,true,true); fake::fail_copy=i; failure(2); }
            for (int k=0;k<4;++k) {
                fake::clear(false,true,true); fake::fail_record=k; failure(2);
                fake::clear(false,true,true); fake::fail_order=k; failure(2);
            }
            // Only the fixture continues. Simulate a fresh clean transfer
            // after the injected faults; never republish the failed copy.
            forward(3508);
        }
        fake::drained();
        std::printf("PASS stock direct %s; checkpoint K/V %s; CPU only\n",label.c_str(),prefix ? "direct" : "image");
    }
    void reject() {
        const int before = stock;
        fake::clear(false);
        assert(attempt(ckpt_threads,ss,stages,bslot_ss,1,live,g)==Outcome::stock);
        for (auto& t:fake::log) assert(t.calls.empty());
        assert(stock==before);
    }
    void negative() {
        fake::clear(false);
        int before=stock, parked=parks, posted=publications;
        assert(admission(1,true)==3 && admission(1,false,0)==3 && admission(1,false,1,1)==3);
        assert(admission(1,false,1,192,"stop")==3 && admission(1,false,1,192,"length",1)==3);
        assert(stock==before && parks==parked && publications==posted);
        for (auto* x : {&geni, &batch_df2, &batch_mtp, &use_mtp, &use_df2, &slot_copy_direct, &inflight, &in_prompt_read}) {
            *x=true;
            fake::clear(false);
            assert(admission()==0 && stock==++before);
            *x=false;
        }
        live.clear(); reject(); live.resize(32769); reject(); live.resize(7);
        stages[1]->dev=1; reject(); stages[1]->dev=2;
        o.batch_groups=1; fake::clear(false); assert(admission()==0 && stock==++before); o.batch_groups=2;
        auto& x=bslot_ss[1][1]->qsa_states[2];
        x.kv_mode=2; reject(); x.kv_mode=1; x.kv_rot=true; reject(); x.kv_rot=false;
        auto* saved=x.host.k_q; x.host.k_q=ss.qsa_states[0].host.v_q+1; reject(); x.host.k_q=saved;
        auto* p=x.map.slot_ref; x.map.slot_ref=nullptr; reject(); x.map.slot_ref=p;
        // Two apparently disjoint device views, overlapping CPU backing in a
        // different slot, beyond this prefix. Also check binding and overflow.
        auto& y=bslot_ss[3][3]->qsa_states[9];
        auto* cpu=y.host_cpu_base; y.host_cpu_base=x.host_cpu_base+x.host_allocation_bytes-1; reject();
        y.host_cpu_base=reinterpret_cast<uint8_t*>(UINTPTR_MAX-45); reject(); y.host_cpu_base=cpu;
        --y.host_allocation_bytes; reject(); ++y.host_allocation_bytes;
        ++y.host_device_base; reject(); --y.host_device_base;
        --x.idx_pooled_allocation_bytes; reject(); ++x.idx_pooled_allocation_bytes;
        ++x.idx_pooled; reject(); --x.idx_pooled;
        auto* miss=y.map.miss_slot; y.map.miss_slot=x.map.slot_block; reject(); y.map.miss_slot=miss;
        --ss.gdn_alloc; reject(); ++ss.gdn_alloc;
        ++ss.k; reject(); --ss.k;
        fake::dev=2; reject(); fake::dev=0;
        --g.idx_block; reject(); ++g.idx_block;
        fake::room.reset(); reject(); fake::room=(uint64_t{13}<<30)-1; reject(); ++*fake::room;
        posted=publications;
        auto failed = [&] {
            bs[1].cached=true;
            if (fake::throw_copy>0) {
                try { admission(); assert(false); } catch (const std::bad_alloc&) {}
            } else assert(admission()==1);
            assert(!bs[1].cached && !bs[1].active && stock==before && publications==posted && fake::dev==0);
            for (auto& t:fake::log) assert(!t.pending.page_table && (t.calls.empty() || t.calls.back()==-1));
        };
        for (int i : {1,9,26,30,36,55}) {
            fake::clear(true); fake::fail_copy=i; failed();
            assert(fake::log[1].copies==i);
            if (i<=30) for (auto& t:fake::log) assert(!t.resets);
        }
        for (int i : {1,28,36,55}) {
            fake::clear(true); fake::throw_copy=i; failed();
            fake::clear(true); fake::fail_wait=i; failed();
        }
        // 2 and 3 are inside the stock checkpoint restore, not outer barriers.
        for (int i=1;i<=6;++i) { fake::clear(true); fake::fail_sync=i; failed(); }
        fake::clear(false); fake::fail_dev=3; failed(); assert(fake::log[3].calls.empty());
        fake::clear(false); fake::fail_get=true; failed();
        fake::clear(true); fake::fail_return=1; failed();
        for (auto& t:fake::log) assert(!t.resets);
        // Only the simulator continues after a fatal result. Confirm the
        // failed restore really left its thread on the wrong fake device.
        fake::clear(false);
        ckpt_threads.run(4,[](size_t k) {
            assert(fake::dev==int(k==1));
            assert(cudaSetDevice(0)==cudaSuccess);
        });
        bs[1].cached=true;
        fake::clear(true); fake::fail_return=2;
        assert(admission()==1 && fake::dev==1 && !bs[1].cached && !bs[1].active);
        assert(stock==before && publications==posted && fake::log[1].resets==3 && !fake::log[2].resets);
        fake::clear(false);
        assert(cudaSetDevice(0)==cudaSuccess);
        std::puts("continue, fallback, alias, capacity, copy, exception, sync and device failures checked");
    }
};
} // namespace

int main(int argc, char** argv) {
    if (argc==2) {
        const std::string label=argv[1];
        assert(label=="queued" || label=="prefix" || label=="blocking" || label=="resident");
        assert(strata::core::q4_opt_enabled() && !enabled());
        Fixture f(label=="queued" ? 32768 : 3515,label=="resident");
        f.direct_paths(label);
        return 0;
    }
    assert(argc==1);
    if (!strata::core::q4_opt_enabled()) {
        Fixture f(7); f.live.resize(7); f.reject();
        assert(f.admission()==0 && f.stock==1);
        std::puts("Q4 off: stock only");
        return 0;
    }
    for (auto key : {"STRATA_PARK_TRACE", "STRATA_PARK_ASYNC", "STRATA_PARK_HOST_MEMCPY", "STRATA_CKPT_ASYNC",
                     "STRATA_CKPT_GATHER", "STRATA_CKPT_THREADS", "STRATA_TEST_COPY_FAIL_AT", "STRATA_PARK_VRAM_MIB",
                     "STRATA_CKPT_VRAM_SLOTS", "STRATA_SLOT_COPY_BATCHSYNC", "STRATA_TEST_SLOW_COPY_US"}) {
        assert(setenv(key,"1",1)==0 && !enabled() && unsetenv(key)==0);
    }
    assert(enabled());
    strata::core::SegmentPool pool(strata::core::segment_pool_os(),8<<20);
    assert(pool.active() && strata::core::segment_pool_install(&pool));
    {
        Fixture f(32768);
        int slot=0;
        for (int n : {1,3,4,5,3508,3515,28588,32768,3508}) f.equal(n,n+11,slot++%4);
        f.handback();
        f.negative();
        f.equal(3515,39);
    }
    assert(!pool.live_requested() && pool.hits() && pool.misses());
    strata::core::segment_pool_uninstall_for_test();
    std::puts("PASS host only; no device execution or speed measurement");
}
