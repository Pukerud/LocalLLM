// CPU-only launch recorder for the pinned CUDA 12.9 objects. This test links
// neither a driver nor a CUDA runtime. It never dereferences a kernel argument.
// Strata MIT notice: ../scripts/hy41-strata/LICENSE.strata.
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <unistd.h>
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/nvfp4_decode_sm120.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/verify_kernels.hpp"
#ifdef TEST_STARTUP
#include "strata/core/arch_defaults.hpp"
#include "strata/core/nv_defaults.hpp"
#include "strata/core/q4_opt.hpp"
#endif

#if defined(NDEBUG) || !defined(TEST_EXPERT) || CUDART_VERSION != 12090
#error Use the isolated launch test builder with CUDA 12.9 headers
#endif
namespace k = strata::kernels;
namespace strata::kernels {
void q4_checked_pick(const float*, int, void*, int32_t*, uint32_t*, void*);
bool nvfp4_decode_sm120_available() noexcept { std::abort(); }
bool nvfp4_decode_sm120_grouped(const NativeExpertLayout&, const unsigned long long*, const int32_t*,
        const int32_t*, const int32_t*, const int32_t*, int64_t, int64_t, const void*, void*, float*, void*) {
    std::abort();
}
}

namespace {
constexpr int vocab = 248320;
struct Entry { const void* address; const char* symbol; } entries[1024];
unsigned registered, launches, allocated, fixed_calls, fused_calls, tiles, checked;
bool pending, capture, no_memory;
size_t dynamic_bytes;
int device;
#ifdef TEST_MODE8
// Separate from the original null-argument selection tests. The synthetic
// addresses identify buffers; only the launcher's host argument slots are read.
struct Probe {
    const unsigned long long* groups;
    const int32_t *starts, *used, *token, *destination;
    const void *input, *hidden;
    float* output;
    k::NativeExpertLayout layout;
};
using Layout = k::NativeExpertLayout;
static_assert(sizeof(Layout) == 88 && alignof(Layout) == 8);
static_assert(offsetof(Layout,n_embd) == 8 && offsetof(Layout,n_ff) == 16);
static_assert(offsetof(Layout,gu_row) == 24 && offsetof(Layout,d_row) == 32);
static_assert(offsetof(Layout,up_off) == 40 && offsetof(Layout,down_off) == 48);
const Probe* probe;
unsigned special;

bool switch_on(const char* name) {
    const char* v = std::getenv(name);
    return v && *v && *v != '0';
}
bool split_on() {
    const char* v = std::getenv("STRATA_KQ_SPLIT");
    return v && *v == '1';
}
#endif
#ifdef TEST_STARTUP
bool starting;
std::string_view inventory;
#endif
dim3 grid, block;
cudaStream_t stream;
struct Expected { const char* name; unsigned x, y, threads; size_t bytes; } queue[4];
unsigned next_launch, total;
alignas(256) int2 scratch[3][16*61*64];
void* last_scratch;
k::SamplerParams requested;
int expected_k;

void expect(const char* name, unsigned x, unsigned y, unsigned threads, size_t bytes = 0) {
    assert(total < 4);
    queue[total++] = {name, x, y, threads, bytes};
}
void finish() {
    assert(!pending && next_launch == total && total > 0);
    next_launch = total = 0;
}
template<class T> T argument(void** args, unsigned index) {
    T result;
    std::memcpy(&result, args[index], sizeof(result));
    return result;
}
}

extern "C" {
// The generated host stubs register their names at startup, then push/pop
// the launch geometry before forwarding a temporary argument array.
void** __cudaRegisterFatBinary(void*) { static void* dummy; return &dummy; }
void __cudaRegisterFatBinaryEnd(void**) {}
void __cudaUnregisterFatBinary(void**) {}
void __cudaRegisterVar(void**, char*, char*, const char*, int, size_t, int, int) {}
void __cudaRegisterFunction(void**, const char* addr, char*, const char* name, int, uint3*, uint3*, dim3*, dim3*, int*) {
    assert(registered < 1024);
    entries[registered++] = {addr, name};
}
unsigned __cudaPushCallConfiguration(dim3 g, dim3 b, size_t bytes, cudaStream_t s) {
    assert(!pending && s == stream && next_launch < total && bytes == queue[next_launch].bytes);
    dynamic_bytes = bytes;
    pending = true;
    grid = g;
    block = b;
    return 0;
}
cudaError_t __cudaPopCallConfiguration(dim3* g, dim3* b, size_t* bytes, void* s) {
    assert(pending);
    pending = false;
    *g = grid;
    *b = block;
    *bytes = dynamic_bytes;
    std::memcpy(s, &stream, sizeof(stream));
    return cudaSuccess;
}
cudaError_t cudaLaunchKernel(const void* f, dim3 g, dim3 b, void** args, size_t bytes, cudaStream_t s) {
    assert(!pending && next_launch < total);
    const auto want = queue[next_launch++];
    std::string_view name;
    for (unsigned i = 0; i < registered; ++i) if (entries[i].address == f) name = entries[i].symbol;
    if (name.find(want.name) == name.npos || g.x != want.x || g.y != want.y || b.x != want.threads) {
        std::fprintf(stderr, "expected %s %ux%u/%u; got %.*s %ux%u/%u\n", want.name, want.x, want.y,
                     want.threads, int(name.size()), name.data(), g.x, g.y, b.x);
        std::abort();
    }
    assert(g.z == 1 && b.y == 1 && b.z == 1 && s == stream && bytes == want.bytes);
#ifdef TEST_MODE8
    if (probe) {
        const bool down = name.find("down") != name.npos;
        assert(argument<const void*>(args, 0) == probe->groups);
        assert(argument<const void*>(args, 1) == probe->starts);
        assert(argument<const void*>(args, 2) == probe->used);
        assert(argument<const void*>(args, 3) == (down ? probe->destination : probe->token));
        assert(argument<const void*>(args, 4) == (down ? probe->hidden : probe->input));
        const auto a = argument<k::NativeExpertLayout>(args, 5);
        const auto& l = probe->layout;
        assert(a.gu_type == l.gu_type && a.d_type == l.d_type && a.n_embd == l.n_embd && a.n_ff == l.n_ff);
        assert(a.gu_row == l.gu_row && a.d_row == l.d_row && a.up_off == l.up_off && a.down_off == l.down_off);
        assert(a.bytes == l.bytes && a.tail_off == l.tail_off && a.d_signs == l.d_signs);
        assert(a.gu_nib == l.gu_nib && a.had_block == l.had_block);
        assert(argument<const void*>(args, 6) == (down ? probe->output : probe->hidden));
    }
    if (name.find("q4_eight_") != name.npos) {
        assert(probe);
        ++special;
    }
#endif
    if (name.find("native_gu_fused_kernel") != name.npos) ++fused_calls;
    if (name.find("fixed_q8") != name.npos) ++fixed_calls;
    if (name.find("checked_pick") != name.npos) ++checked;
    if (name.find("tile_top20") != name.npos) {
        ++tiles;
        last_scratch = argument<void*>(args, 1);
    }
    if (name.find("sampler_split_part_kernel") != name.npos) last_scratch = argument<void*>(args, 7);
    if (name.find("sampler_split_merge_kernel") != name.npos) {
        const auto p = argument<k::SamplerParams>(args, 3);
        assert(last_scratch && argument<void*>(args, 0) == last_scratch);
        assert(argument<int>(args, 1) == 61 && argument<int>(args, 4) == expected_k);
        assert(p.top_k == requested.top_k && p.top_p == requested.top_p && p.min_p == requested.min_p);
        assert(p.temperature == requested.temperature && p.min_keep == requested.min_keep);
        assert(p.seed == requested.seed && p.counter == requested.counter && p.greedy == requested.greedy);
        assert(p.logit_bias == requested.logit_bias && p.gumbel == requested.gumbel);
        assert(p.penalty_last_n == requested.penalty_last_n && p.penalty_repeat == requested.penalty_repeat);
        assert(p.penalty_freq == requested.penalty_freq && p.penalty_present == requested.penalty_present);
    }
    ++launches;
    return cudaSuccess;
}
cudaError_t cudaGetDevice(int* d) { *d = device; return cudaSuccess; }
#ifdef TEST_STARTUP
cudaError_t cudaGetDeviceCount(int* count) {
    assert(starting);
    *count = inventory == "none" ? 0 : 4;
    return cudaSuccess;
}
cudaError_t cudaGetDeviceProperties(cudaDeviceProp* prop, int d) {
    assert(starting && d == 0);
    if (inventory == "unknown") return cudaErrorInvalidValue;
    prop->totalGlobalMem = (inventory == "small" ? 12ull : 24ull) << 30;
    return cudaSuccess;
}
#endif
cudaError_t cudaDeviceGetAttribute(int* value, cudaDeviceAttr attr, int d) {
#ifdef TEST_STARTUP
    if (starting) {
        assert(d >= 0 && d < 4);
        if (d == 2 && inventory == "error") return cudaErrorInvalidValue;
        switch (attr) {
        case cudaDevAttrComputeCapabilityMajor: *value = 8; break;
        case cudaDevAttrComputeCapabilityMinor: *value = d == 3 && inventory == "mixed" ? 9 : 6; break;
        case cudaDevAttrMultiProcessorCount: *value = 82; break;
        default: std::abort();
        }
        return cudaSuccess;
    }
#endif
    assert(d == device);
    assert(attr == cudaDevAttrComputeCapabilityMajor || attr == cudaDevAttrComputeCapabilityMinor);
    *value = attr == cudaDevAttrComputeCapabilityMajor ? 8 : 6;
    return cudaSuccess;
}
cudaError_t cudaStreamIsCapturing(cudaStream_t s, cudaStreamCaptureStatus* status) {
    assert(s == stream);
    *status = capture ? cudaStreamCaptureStatusActive : cudaStreamCaptureStatusNone;
    return cudaSuccess;
}
cudaError_t cudaMalloc(void** ptr, size_t n) {
    if (no_memory) return cudaErrorMemoryAllocation;
    assert(allocated < 3 && n == sizeof(scratch[0]));
    *ptr = scratch[allocated++];
    return cudaSuccess;
}
cudaError_t cudaGetLastError() { return cudaSuccess; }
cudaError_t cudaPeekAtLastError() { return cudaSuccess; }
// emulate.hpp probes for a Volta driver shim in cc_of(). Always return
// 'not found' for that probe. The real loader is not called or imported.
void* __wrap_dlopen(const char* name, int) {
    assert(name && !std::strcmp(name, "libcuda.so.1"));
    return nullptr;
}
void* __wrap_dlsym(void*, const char*) { std::abort(); }
int __wrap_dlclose(void*) { std::abort(); }
// Fail on any unmodelled behavior.
cudaError_t cudaDeviceSynchronize() { std::abort(); }
cudaError_t cudaFuncGetAttributes(cudaFuncAttributes*, const void*) { std::abort(); }
cudaError_t cudaFuncSetAttribute(const void*, cudaFuncAttribute, int) { std::abort(); }
const char* cudaGetErrorString(cudaError_t) { std::abort(); }
cudaError_t cudaGraphNodeGetType(cudaGraphNode_t, cudaGraphNodeType*) { std::abort(); }
cudaError_t cudaLaunchKernelExC(const cudaLaunchConfig_t*, const void*, void**) { std::abort(); }
cudaError_t cudaMemcpy(void*, const void*, size_t, cudaMemcpyKind) { std::abort(); }
cudaError_t cudaOccupancyMaxActiveClusters(int*, const void*, const cudaLaunchConfig_t*) { std::abort(); }
cudaError_t cudaStreamGetCaptureInfo_v3(cudaStream_t, cudaStreamCaptureStatus*, unsigned long long*, cudaGraph_t*,
                                      const cudaGraphNode_t**, const cudaGraphEdgeData**, size_t*) { std::abort(); }
}

namespace {
void experts(bool enabled, bool mode8) {
    auto layout = k::native_expert_layout(8, 8, 2048, 512);
    auto grouped = [&](unsigned groups, unsigned entries_count, unsigned stride, bool eligible) {
        unsigned y = stride ? stride : groups;
        bool fast = eligible && enabled;
        const char* gu = TEST_EXPERT == 2 ? "fixed_q87projectILb0ELb1E" : "fixed_q87projectILb0ELb0E";
        const char* down = TEST_EXPERT == 2 ? "fixed_q87projectILb1ELb1E" : "fixed_q87projectILb1ELb0E";
        if (mode8 && !(stride && stride < groups)) {
            expect("native_gu_fused_kernelILi8E", 16, groups, 256, 4*64*36);
            expect("native_down_lds_kernelILi8E", 32, groups, 256, 4*16*36);
        } else {
            const char* stock_gu = "native_gu_kernelILi8E";
            const char* stock_down = "native_down_kernelILi8E";
#ifdef TEST_MODE8
            // Narrow grids keep em0=0, where KQ_SPLIT changes the original
            // launch pair. The full grid still uses fused mode 8.
            if (split_on() && !switch_on("STRATA_OLD_IQ_MMVQ")) {
                stock_gu = "native_gu_multi_kernelILi8ELb0ELb0E";
                stock_down = switch_on("STRATA_NO_SUB16_GU") ? "native_down_multi_kernelILi8ELb0ELb0E"
                                                             : "native_down_multi_kernelILi8ELb1ELb0E";
            }
#endif
            expect(fast ? gu : stock_gu, 128, y, 256);
            expect("swiglu_q8_1_entries_kernel", entries_count*2, 1, 256);
            expect(fast ? down : stock_down, 256, y, 256);
        }
        assert(k::native_expert_scratch_bytes(entries_count, 512) <= sizeof(scratch[0]));
        k::native_expert_grouped(layout, nullptr, nullptr, nullptr, nullptr, nullptr, groups, entries_count,
                                 nullptr, scratch[0], nullptr, stream, stride);
        finish();
    };
    for (unsigned cap : {8u, 16u}) {
        grouped(cap, cap, 0, true);
        grouped(cap, cap, 1, false);
        grouped(cap, cap, cap, false);  // same geometry, original kernels
        grouped(cap/2, cap, 0, false);
    }
    grouped(24, 24, 0, false);
}

#ifdef TEST_MODE8
void mode8_probes(bool allow) {
    assert(!special && !probe);
    const unsigned before = launches;
    // scratch[0] is large enough for 24 entries, 3 rounded blocks of 512
    // floats per entry, then the quantized hidden image. No test kernel runs.
    unsigned long long blobs[24]{};
    int32_t first[25]{}, count{}, tokens[24]{}, destinations[24]{};
    float output{};
    const auto layout = k::native_expert_layout(8, 8, 2048, 512);
    const Probe good{blobs, first, &count, tokens, destinations, scratch[1], nullptr, &output, layout};
    auto call = [&](Probe p, unsigned cap, unsigned entries_count, unsigned stride, bool candidate, int phase = 0) {
        const bool fast = TEST_MODE8 && allow && candidate;
        const auto& l = p.layout;
        const auto bytes = k::native_expert_scratch_bytes(entries_count, l.n_ff);
        const size_t rounded = (entries_count*l.n_ff*4 + 255) / 256 * 256;
        assert(bytes <= sizeof(scratch[0]) && bytes >= 3*rounded+entries_count*(l.n_ff/32)*36);
        p.hidden = reinterpret_cast<const unsigned char*>(scratch[0]) + 3*rounded;
        const char* gu = l.gu_type == 12 ? "native_gu_fused_kernelILi12E" : "native_gu_fused_kernelILi8E";
        const char* down = l.d_type == 12 ? "native_down_lds_kernelILi12E" : "native_down_lds_kernelILi8E";
        if (phase != 2) expect(fast ? "q4_eight_guILi8E" : gu, l.n_ff/32, cap, 256, 4*(l.n_embd/32)*36);
        if (phase != 1) expect(fast ? "q4_eight_downILi8E" : down, (l.n_embd+63)/64, cap, 256, 4*(l.n_ff/32)*36);
        probe = &p;
        k::native_expert_grouped(p.layout, p.groups, p.starts, p.used, p.destination, p.token, cap,
                                 entries_count, p.input, scratch[0], p.output, stream, stride);
        finish();
        probe = nullptr;
    };
    for (unsigned n : {8u, 16u}) {
        call(good, n, n, 0, true);
        call(good, n, n, n, false);
        call(good, n/2, n, 0, false);
    }
    call(good, 24, 24, 0, false);
    call(good, 8, 8, 9, false);
    call(good, 16, 8, 0, false);
    for (int i = 0; i < 4; ++i) {
        // Change one field at a time. Neither member of a mixed pair may
        // specialize. Deliberately inconsistent layouts are never executed.
        auto other = good;
        switch (i) {
            case 0: other.layout.gu_type = 12; break;
            case 1: other.layout.d_type = 12; break;
            case 2: other.layout.n_embd = 2112; break;
            case 3: other.layout.n_ff = 544; break;
        }
        call(other, 8, 8, 0, false);
    }
    for (auto member : {&k::NativeExpertLayout::gu_row, &k::NativeExpertLayout::d_row,
                        &k::NativeExpertLayout::up_off, &k::NativeExpertLayout::down_off,
                        &k::NativeExpertLayout::bytes, &k::NativeExpertLayout::tail_off}) {
        auto other = good;
        other.layout.*member += 2;
        call(other, 8, 8, 0, false);
    }
    for (int i = 0; i < 8; ++i) {
        auto p = good;
        switch (i) {
            case 0: p.layout.d_signs = &output; break;
            case 1: p.input = nullptr; break;
            case 2: p.groups = nullptr; break;
            case 3: p.starts = nullptr; break;
            case 4: p.used = nullptr; break;
            case 5: p.token = nullptr; break;
            case 6: p.destination = nullptr; break;
            case 7: p.output = nullptr; break;
        }
        call(p, 8, 8, 0, false);
    }
    // Bench controls last: do not touch the cached mode before testing startup.
    k::native_grouped_set_v1(true);
    call(good, 8, 8, 0, false);
    k::native_grouped_set_v1(false);
    for (int phase : {1, 2}) {
        k::native_expert_set_mode(8, phase);
        call(good, 8, 8, 0, false, phase);
    }
    assert(launches - before == 58 && special == (allow && TEST_MODE8 ? 4u : 0u));
    std::printf("mode8 launches %u specialized %u\n", launches-before, special);
}
#endif

void sample(bool enabled) {
    k::SamplerParams p;
    p.seed = 432;
    p.counter = 1048575;
    auto split = [&](bool eligible, int n = vocab, unsigned rows = 1, int history = 0) {
        requested = p;
        expected_k = p.top_k == 0 ? 64 : p.top_k;
        last_scratch = nullptr;
        expect(enabled && eligible ? "tile_top205stage" : "sampler_split_part_kernel", 61, rows, 128);
        expect("sampler_split_merge_kernel", rows, 1, 32);
        int token = 1;
        k::sample_tokens(nullptr, rows, n, history ? &token : nullptr, history, p, nullptr, stream);
        finish();
        return last_scratch;
    };
    assert(split(true) == scratch[0]);
    ++p.seed;
    --p.counter;
    assert(split(true) == scratch[0]);
    split(false, vocab-1);
    split(false, vocab, 2);
    split(false, vocab, 1, 1);
    p.penalty_last_n = 1;
    p.penalty_freq = .1f;
    split(false, vocab, 1, 1);
    p.penalty_last_n = 0;
    p.penalty_freq = 0;
    float bias = 0;
    p.logit_bias = &bias;
    split(false);
    p.logit_bias = nullptr;
    for (auto k : {0, 1, 19, 21, 64}) { p.top_k = k; split(false); }
    p.top_k = 20;
    device = 1;
    assert(split(true) == scratch[1]);
    device = 0;
    assert(split(true) == scratch[0]);
    int streams[2];
    stream = reinterpret_cast<cudaStream_t>(&streams[0]);
    assert(split(true) == scratch[2]);
    capture = true;
    expect("sampler_one_block_kernel", 1, 1, 1024);
    k::sample_tokens(nullptr, 1, vocab, nullptr, 0, p, nullptr, stream);
    finish();
    capture = false;
    stream = reinterpret_cast<cudaStream_t>(&streams[1]);
    no_memory = true;
    expect("sampler_one_block_kernel", 1, 1, 1024);
    k::sample_tokens(nullptr, 1, vocab, nullptr, 0, p, nullptr, stream);
    finish();
    no_memory = false;
    p.greedy = true;
    expect("sampler_greedy_kernel", 1, 1, 1024);
    k::sample_tokens(nullptr, 1, vocab, nullptr, 0, p, nullptr, stream);
    finish();
}
}

#ifdef TEST_STARTUP
// The includes are short, unmodified sections of the digest-checked .74
// generate.cpp. Simulate the device queries, not the decisions they drive.
#include "switches.inc"
void startup(int batch) {
    const struct { int batch; } o{batch};
    starting = true;
#include "startup.inc"
    starting = false;
    assert(!strata::core::nv_kq_line_wanted({{8, 8}}));
    assert(strata::core::nv_kq_line_wanted({{12, 8}}));
    assert(strata::core::parallel_default_env_cuda(false, batch).empty());
    assert(strata::core::gdn_default_env_cuda(false).empty());
    std::printf("policy %d %d %d %d %zu %d %d %d %d\n", slot_copy_direct, slot_copy_batchsync_env(),
                ckpt_kv_direct, slot_ckpt_move_env(), ckpt_pool_ready_env(), ckpt_pool_env_state(),
                strata::core::q4_opt_enabled(), kq_line_pending, kq_line_fused);
    for (char** e = environ; *e; ++e)
        if (std::string_view(*e).substr(0, 7) == "STRATA_") std::puts(*e);
}
int main(int argc, char** argv) {
    assert(argc == 3);
    inventory = argv[2];
#else
int main() {
#endif
    assert(getuid() == 1000 && geteuid() == 1000);
    assert(std::getenv("CUDA_VISIBLE_DEVICES") && !*std::getenv("CUDA_VISIBLE_DEVICES"));
    assert(std::getenv("NVIDIA_VISIBLE_DEVICES") && !std::strcmp(std::getenv("NVIDIA_VISIBLE_DEVICES"), "void"));
    stream = reinterpret_cast<cudaStream_t>(&device);
    bool mode8 = false, expdec = false;
#ifdef TEST_STARTUP
    const bool early = inventory == "early";
    if (early) {
        // Negative control only: exp_mode() caches its first read. Show that
        // applying defaults AFTER touching the dispatcher is a different test.
        experts(TEST_EXPERT, false);
        assert(launches == 27 && !fused_calls && fixed_calls == (TEST_EXPERT ? 4u : 0u));
        launches = fixed_calls = 0;
    }
    startup(std::atoi(argv[1]));
    if (inventory != "full" && !early) return 0;
    const char* mode = std::getenv("STRATA_EXP_MODE");
    mode8 = !early && mode && std::atoi(mode) == 8;
    const char* dec = std::getenv("STRATA_EXPDEC");
    expdec = dec && *dec && *dec != '0';
    const bool enabled = TEST_EXPERT && strata::core::q4_opt_enabled();
#else
    const char* opt = std::getenv("STRATA_Q4_OPT");
    assert(opt && (!std::strcmp(opt, "0") || !std::strcmp(opt, "1")));
    const bool enabled = TEST_EXPERT && opt[0] == '1';
#endif
    assert(k::argmax_rows_wanted());
    for (unsigned rows : {1u, 2u}) {
        expect("argmax_rows_kernel", 61, rows, 256);
        expect("logits_nonfinite_kernel", 16, rows, 256);
        k::argmax_rows(nullptr, rows, vocab, scratch[0], nullptr, stream);
        k::logits_nonfinite_rows(nullptr, rows, vocab, nullptr, stream);
        finish();
#if TEST_EXPERT
        // Call the new wrapper explicitly, not through a model or Verifier.
        if (enabled) {
            expect("checked_pick6reduce", 64, rows, 256);
            k::q4_checked_pick(nullptr, rows, scratch[0], nullptr, nullptr, stream);
            finish();
        }
#endif
    }
    experts(enabled && !expdec, mode8);
    sample(enabled);
    assert(allocated == 3 && launches == (enabled ? 66u : 64u) - (mode8 ? 7u : 0u));
    assert(fixed_calls == (enabled && !mode8 && !expdec ? 4u : 0u) && fused_calls == (mode8 ? 7u : 0u));
    assert(tiles == (enabled ? 5u : 0u) && checked == (enabled ? 2u : 0u));
    std::printf("recorder %u fused-pairs %u fixed-launches %u tiled %u explicit-pick %u\n",
                launches, fused_calls, fixed_calls, tiles, checked);
#ifdef TEST_MODE8
    if (mode8) mode8_probes(strata::core::q4_opt_enabled() && !expdec && !split_on() &&
                            !switch_on("STRATA_NO_SUB16_GU") && !switch_on("STRATA_OLD_IQ_MMVQ"));
#endif
}
