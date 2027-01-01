// Isolated CPU recorder for a pinned Strata 0.1.74 build (MIT notice:
// ../scripts/hy41-strata/LICENSE.strata). No CUDA runtime, driver or engine.
// The .inc files are selected unchanged source ranges, not a full verifier.
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unistd.h>
#include <vector>
#include "strata/core/arch_defaults.hpp"
#include "strata/core/batch_rows.hpp"
#include "strata/core/defaults_026.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/lookup_default.hpp"
#include "strata/core/nv_defaults.hpp"
#include "strata/core/q4_opt.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/prefill/staged_fo_rule.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/dense_i8_tc.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/loop_adapter.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/nvfp4_decode_sm120.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/s2_gemv_q8.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/program/batch_groups.hpp"

#if defined(NDEBUG) || CUDART_VERSION != 12090 || STRATA_Q4_OPT != 1 || !defined(STRATA_WITH_LOOP)
#error Use check_qwen4_dense_dispatch.py and the original build kit
#endif
namespace k = strata::kernels;
namespace strata::kernels {
// Unused branches of the linked units. No adapters, other geometries,
// non-native shared weights, or bitplane projection in these windows.
const LoopAdapter& loop_adapter() { std::abort(); }
const LoopLoraPair* LoopAdapter::lora(int, int64_t, LoopTarget) const { std::abort(); }
void loop_lora_add(const float*, int, float*, int, int, int64_t, LoopTarget, int, void*) { std::abort(); }
void quantize_q8_0(const float*, uint8_t*, int64_t, void*) { std::abort(); }
void quantize_q8_K(const float*, uint8_t*, int64_t, void*) { std::abort(); }
void s2_gemv_q8(const uint8_t*, const uint8_t*, const float*, float*, int64_t, int64_t, int, void*) { std::abort(); }
void s_gemv_q8k_split(const uint8_t*, const uint8_t*, const float*, const float*, float*, int64_t, int64_t,
                      const SForm&, void*) { std::abort(); }
void s_gemv_q8_0_split(const uint8_t*, const uint8_t*, const float*, const float*, float*, int64_t, int64_t,
                       const SForm&, void*) { std::abort(); }
bool nvfp4_decode_sm120_available() noexcept { std::abort(); }
bool nvfp4_decode_sm120_grouped(const NativeExpertLayout&, const unsigned long long*, const int32_t*,
        const int32_t*, const int32_t*, const int32_t*, int64_t, int64_t, const void*, void*, float*, void*) {
    std::abort();
}
bool vhead_bitplane_argmax(std::nullptr_t, void*, int, int*, void*, uint32_t*, int) { std::abort(); }
}

namespace {
using namespace strata::kernels;
using std::to_string;
constexpr auto g = strata::core::kCompiledGeometry;
constexpr int N = g.n_embd, FF = g.n_ff, NE = g.n_expert, K = g.n_expert_used, n_vocab_ = g.n_vocab;
static_assert(N == 2048 && FF == 512 && g.n_ff_shexp == FF && NE == 256 && K == 8 && n_vocab_ == 248320);
static_assert(g.hc_lr == 256 && g.hc == 4 && g.n_layers == 40);
static_assert(kVerifyMaxT == 8 && kFusedGrMaxT == 8 && kNonfiniteBlocks == 16 && sizeof(void*) == 8);
static_assert(sizeof(NativeExpertLayout) == 88 && alignof(NativeExpertLayout) == 8);
static_assert(sizeof(NativeSharedWeights) == 64 && offsetof(NativeSharedWeights, gate_data) == 16);
static_assert(offsetof(NativeSharedWeights, q8_1) == 40 && offsetof(NativeSharedWeights, q8_1_il) == 56);
struct Entry { const void* address; const char* symbol; } entries[REGISTRATIONS];
unsigned registered, launches, aux_count, pair_count, forks, fused_plans, picks, guards;
int stream_ids[2];
cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream_ids), side = reinterpret_cast<cudaStream_t>(stream_ids+1);
bool starting, pending, sampling, capture, allocated;
bool expect_sync, fail_sync, refuse_scratch;
unsigned refusals;
int event_ids[2];
cudaEvent_t begin_side = reinterpret_cast<cudaEvent_t>(event_ids), end_side = reinterpret_cast<cudaEvent_t>(event_ids+1);
// The event edges around the shared expert only. Checking host call order
// does not exercise an actual wait or prove asynchronous device behavior.
enum class Phase { idle, fork, wait, branched, signal, running, join, joined } phase;
alignas(256) int2 sample_scratch[16*61*64];

// Only copy values from the host launcher's temporary argument slots. Never
// read through an address passed to a kernel. Compare structs field by field
// instead of trusting their padding or treating padding as an argument.
struct Arg {
    enum { scalar, layout, sampler } kind = scalar;
    size_t bytes;
    std::array<unsigned char,96> data{};
    template<class T> Arg(T x): bytes(sizeof(T)) {
        static_assert(std::is_trivially_copyable_v<T> && sizeof(T) <= 96);
        if constexpr (std::is_same_v<T,NativeExpertLayout>) kind = layout;
        else if constexpr (std::is_same_v<T,SamplerParams>) kind = sampler;
        else static_assert(sizeof(T) == 4 || sizeof(T) == 8);
        std::memcpy(data.data(), &x, bytes);
    }
    template<class T> static T value(const void* p) {
        T x;
        std::memcpy(&x, p, sizeof(x));
        return x;
    }
    bool matches(const void* arg) const {
        if (kind == scalar) return !std::memcmp(data.data(), arg, bytes);
        if (kind == layout) {
            auto l = value<NativeExpertLayout>(arg);
            return l.gu_type == 8 && l.d_type == 8 && l.n_embd == N && l.n_ff == FF && !l.tail_off &&
                   l.gu_row == 2176 && l.d_row == 544 && l.up_off == 1114112 && l.down_off == 2228224 &&
                   l.bytes == 3342336 && !l.had_block && !l.gu_nib && !l.d_signs;
        }
        auto a = value<SamplerParams>(arg), b = value<SamplerParams>(data.data());
        return a.top_k == b.top_k && a.top_p == b.top_p && a.min_p == b.min_p && a.min_keep == b.min_keep &&
               a.temperature == b.temperature && a.penalty_last_n == b.penalty_last_n && a.penalty_freq == b.penalty_freq &&
               a.penalty_present == b.penalty_present && a.penalty_repeat == b.penalty_repeat && a.greedy == b.greedy &&
               a.seed == b.seed && a.counter == b.counter && a.logit_bias == b.logit_bias && a.gumbel == b.gumbel;
    }
};
struct Call {
    std::string name;
    dim3 grid, block;
    cudaStream_t stream;
    std::vector<Arg> args;
    size_t bytes;
};
std::vector<Call> queue;
size_t cursor;
void expect(std::string name, dim3 grid, dim3 block, cudaStream_t stream, std::initializer_list<Arg> args,
            size_t bytes = 0) {
    queue.push_back({name,grid,block,stream,args,bytes});
}
void finish() {
    assert(!pending && cursor == queue.size() && cursor);
    queue.clear();
    cursor = 0;
}
bool same(dim3 a, dim3 b) { return a.x == b.x && a.y == b.y && a.z == b.z; }
dim3 saved_grid, saved_block;
cudaStream_t saved_stream;
size_t saved_bytes;
}

extern "C" {
void** __cudaRegisterFatBinary(void*) { static void* dummy; return &dummy; }
void __cudaRegisterFatBinaryEnd(void**) {}
void __cudaUnregisterFatBinary(void**) {}
void __cudaRegisterVar(void**, char*, char*, const char*, int, size_t, int, int) {}
void __cudaRegisterFunction(void**, const char* f, char*, const char* symbol, int, uint3*, uint3*, dim3*, dim3*, int*) {
    assert(f && symbol && registered < REGISTRATIONS);
    entries[registered++] = {f,symbol};
}
unsigned __cudaPushCallConfiguration(dim3 grid, dim3 block, size_t bytes, cudaStream_t stream) {
    assert(!pending && cursor < queue.size());
    saved_grid = grid;
    saved_block = block;
    saved_bytes = bytes;
    saved_stream = stream;
    pending = true;
    return 0;
}
cudaError_t __cudaPopCallConfiguration(dim3* grid, dim3* block, size_t* bytes, void* stream) {
    assert(pending);
    *grid = saved_grid;
    *block = saved_block;
    *bytes = saved_bytes;
    std::memcpy(stream,&saved_stream,sizeof(saved_stream));
    pending = false;
    return cudaSuccess;
}
cudaError_t cudaLaunchKernel(const void* f, dim3 grid, dim3 block, void** args, size_t bytes, cudaStream_t stream) {
    assert(!starting && !pending && cursor < queue.size());
    const auto& e = queue[cursor++];
    const char* name = nullptr;
    unsigned matches = 0;
    for (auto entry : entries) {
        if (entry.address == f) { assert(!name); name = entry.symbol; }
        if (std::strstr(entry.symbol, e.name.c_str())) ++matches;
    }
    if (!name || matches != 1 || !std::strstr(name,e.name.c_str()) || !same(grid,e.grid) || !same(block,e.block) ||
        stream != e.stream || bytes != e.bytes) {
        std::fprintf(stderr,"expected %s %ux%u/%ux%u, got %s %ux%u/%ux%u\n",e.name.c_str(),e.grid.x,e.grid.y,
                     e.block.x,e.block.y,name ? name : "unregistered",grid.x,grid.y,block.x,block.y);
        std::abort();
    }
    for (size_t i = 0; i < e.args.size(); ++i) {
        if (!args[i] || !e.args[i].matches(args[i])) {
            std::fprintf(stderr,"%s arg %zu mismatch\n",name,i);
            std::abort();
        }
    }
    ++launches;
    return cudaSuccess;
}
cudaError_t cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
cudaError_t cudaGetDeviceCount(int* n) { assert(starting); *n = 4; return cudaSuccess; }
cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int d) {
    assert(starting && !d);
    p->totalGlobalMem = 24ull << 30;
    return cudaSuccess;
}
cudaError_t cudaDeviceGetAttribute(int* value, cudaDeviceAttr attr, int d) {
    assert(d >= 0 && d < (starting ? 4 : 1));
    if (attr == cudaDevAttrComputeCapabilityMajor) *value = 8;
    else if (attr == cudaDevAttrComputeCapabilityMinor) *value = 6;
    else if (starting && attr == cudaDevAttrMultiProcessorCount) *value = 82;
    else std::abort();
    return cudaSuccess;
}
cudaError_t cudaGetLastError() { return cudaSuccess; }
cudaError_t cudaPeekAtLastError() { return cudaSuccess; }
cudaError_t cudaStreamIsCapturing(cudaStream_t s, cudaStreamCaptureStatus* state) {
    assert(sampling && s == (refuse_scratch ? side : cs));
    *state = capture ? cudaStreamCaptureStatusActive : cudaStreamCaptureStatusNone;
    return cudaSuccess;
}
cudaError_t cudaMalloc(void** ptr, size_t n) {
    assert(sampling && !capture && ptr && n == sizeof(sample_scratch));
    if (refuse_scratch) {
        assert(allocated && ++refusals <= 2);
        *ptr = nullptr;
        return cudaErrorMemoryAllocation;
    }
    assert(!allocated);
    *ptr = sample_scratch;
    allocated = true;
    return cudaSuccess;
}
// emulate.hpp's known shim query is reported absent; never call a loader.
void* __wrap_dlopen(const char* name, int flags) {
    static unsigned probes;
    assert(name && !std::strcmp(name,"libcuda.so.1") && probes < 2);
    assert(flags == (RTLD_LAZY | (probes ? RTLD_LOCAL : RTLD_NOLOAD)));
    ++probes;
    return nullptr;
}
void* __wrap_dlsym(void*, const char*) { std::abort(); }
int __wrap_dlclose(void*) { std::abort(); }
FILE* __wrap_fopen(const char*, const char*) { std::abort(); }
cudaError_t cudaFree(void*) { std::abort(); }
cudaError_t cudaMemcpy(void*, const void*, size_t, cudaMemcpyKind) { std::abort(); }
cudaError_t cudaMemcpyFromSymbol(void*, const void*, size_t, size_t, cudaMemcpyKind) { std::abort(); }
cudaError_t cudaEventCreate(cudaEvent_t*) { std::abort(); }
cudaError_t cudaEventDestroy(cudaEvent_t) { std::abort(); }
cudaError_t cudaEventElapsedTime(float*, cudaEvent_t, cudaEvent_t) { std::abort(); }
cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t s) {
    assert(!pending && queue.empty());
    if (phase == Phase::fork && event == begin_side && s == cs) phase = Phase::wait;
    else if (phase == Phase::signal && event == end_side && s == side) phase = Phase::running;
    else std::abort();
    return cudaSuccess;
}
cudaError_t cudaStreamWaitEvent(cudaStream_t s, cudaEvent_t event, unsigned flags) {
    assert(!flags && !pending && queue.empty());
    if (phase == Phase::wait && event == begin_side && s == side) phase = Phase::branched;
    else if (phase == Phase::join && event == end_side && s == cs) phase = Phase::joined;
    else std::abort();
    return cudaSuccess;
}
cudaError_t cudaEventSynchronize(cudaEvent_t) { std::abort(); }
cudaError_t cudaStreamCreateWithFlags(cudaStream_t*, unsigned) { std::abort(); }
cudaError_t cudaStreamDestroy(cudaStream_t) { std::abort(); }
cudaError_t cudaStreamSynchronize(cudaStream_t s) {
    // Only the host join after the last expected draw of sample_rows.
    assert(sampling && expect_sync && s == cs && !capture && !pending && cursor && cursor == queue.size());
    expect_sync = false;
    return fail_sync ? cudaErrorLaunchFailure : cudaSuccess;
}
cudaError_t cudaDeviceSynchronize() { std::abort(); }
cudaError_t cudaFuncGetAttributes(cudaFuncAttributes*, const void*) { std::abort(); }
cudaError_t cudaFuncSetAttribute(const void*, cudaFuncAttribute, int) { std::abort(); }
const char* cudaGetErrorString(cudaError_t) { std::abort(); }
cudaError_t cudaGraphNodeGetType(cudaGraphNode_t, cudaGraphNodeType*) { std::abort(); }
cudaError_t cudaLaunchKernelExC(const cudaLaunchConfig_t*, const void*, void**) { std::abort(); }
cudaError_t cudaOccupancyMaxActiveClusters(int*, const void*, const cudaLaunchConfig_t*) { std::abort(); }
cudaError_t cudaStreamGetCaptureInfo_v3(cudaStream_t, cudaStreamCaptureStatus*, unsigned long long*, cudaGraph_t*,
                                       const cudaGraphNode_t**, const cudaGraphEdgeData**, size_t*) { std::abort(); }
}

namespace {
#include "switches.inc"
// The checked profile supplies these inputs. Assume all four slots fit;
// this is not the engine's memory planner or its command-line parser.
struct Options {
    int batch = 4, batch_groups = 2, spec = 2;
    bool serve = true, batch_groups_set = true;
    std::string layer_split = "8,20,32";
#include "options.inc"
    bool native_bf16{}, native_bf16_extra{}, native_ple_key{}, native_moe_combine{}, native_gdn{}, native_router{};
};
#include "lookup.inc"
#include "split_limit.inc"
};
#include "read_class.inc"
struct Windows { int limit, group, handoff; };
Windows initialize() {
    Options o;
    starting = true;
#include "startup.inc"
    // Explicit split only. CUDA indices here are the logical ordinals
    // after applying the profile's physical visibility order (0,1,3,2).
#include "split.inc"
        assert(ok && !split_auto && !split_same && !o.split_skip_if_fits);
    }
#include "multi.inc"
    starting = false;
    assert(multi_gpu && split_devs == std::vector<int>({1,2,3}) && split_at == std::vector<int64_t>({8,20,32}));
    assert(slot_copy_direct && slot_copy_batchsync_env() && !ckpt_kv_direct && kq_line_pending && kq_line_fused);
    assert(slot_ckpt_move_env() && ckpt_pool_ready_env() == 4 && ckpt_pool_env());
    assert(ckpt_pool_cap_env() == 4 && park_segpool_env_mib() == -1 && !ckpt_threads_env());
    const auto& stages = split_devs; // assume every requested stage initialized
#include "windows.inc"
    assert(o.lookup_max_t == 0 && o.spec == 4 && o.suffix_draft == 3 && o.mtp_max_t == 2 && !o.lookup_chain);
    assert(!o.spec_split && !o.draft_auto && !batch_df2_wanted && !batch_mtp && lookup_size_mask(o) == ~0u);
    const auto resolved = batch_groups_for(batch_mtp);
    assert(!resolved.from_auto && !resolved.mtp_piped && resolved.groups == 2);
    const struct { bool deferred_commit_on() const { std::abort(); } } ver;
#include "groups.inc"
    assert(slots_in_windows(o.batch) == 4 && n_pipe == 4 && piped && !pmtp && !piped_mtp);
    assert(!pm_read_wide && !pm_lookup && !pm_drafts && pmtp_rows_per_slot == 1);
    assert(batch_max_t() == 4 && GS == 2 && pmtp_group_cap == GS && hrows == 8);
    assert(S == 4 && S_look == 4 && S_mtp == 2 && S_mtp_narrow == S_mtp && o.draft.empty());
    // The two classes that change the base threshold are both false on
    // Linux SM86. Don't assume any particular staged or folded layout.
#include "read_device.inc"
    assert(!cls && !sm120 && !o.short_read_set && o.short_read == 64);
    for (int bits = 0; bits < 8; ++bits)
        assert(strata::prefill::short_read_default(o.short_read,cls,bits&1,bits&2,bits&4,sm120) == 64);
    struct { const float** embd_rows = nullptr; } sp;
#include "read_allowed.inc"
    // Check individual fresh pieces, not entire arriving prompts. No
    // one-shot suppression after a previous nonfinite, no switch file.
    for (int64_t size = 1; size <= 65; ++size) {
        const int64_t a = 3508, b = a+size;
        assert(windows_ok(a,b) == (size <= 64));
        if (!windows_ok(a,b)) continue;
        int count = 0;
        for (int64_t q = a; q < b;) {
#include "read_size.inc"
            assert(T == (b-q >= 4 ? 4 : b-q));
            q += T;
            ++count;
        }
        assert(count == (size+3)/4);
    }
    const float* embeddings[65]{};
    sp.embd_rows = embeddings;
    embeddings[63] = reinterpret_cast<const float*>(embeddings); // identity only
    assert(windows_ok(0,63) && !windows_ok(0,64) && windows_ok(64,65));
    req_short_read = 0;
    assert(!windows_ok(0,1));
#include "native.inc"
    assert(native_router_enabled() && native_moe_combine_enabled() && shared_expert_native_bf16_enabled());
    for (char** e = environ; *e; ++e) if (!std::strncmp(*e,"STRATA_",7)) std::puts(*e);
    return {batch_max_t(),GS,hrows};
}
const char* env(const char* name, const char* fallback = "") {
    const char* value = std::getenv(name);
    return value ? value : fallback;
}
bool on(const char* key, bool def = false) { return *env(key,def ? "1" : "0") == '1'; }
std::string flag(bool b) { return b ? "Lb1E" : "Lb0E"; }
std::string integer(int i) { return "Li"+to_string(i)+"E"; }

// Independent shape/argument expectations for the host stubs. Extra shapes
// straddle the exact row, four-warp, tensor-core and alignment boundaries.
void mmvq(const void* w, const void* x, float* y, int in, int out, int t, cudaStream_t s,
          const void* w2 = nullptr, float* y2 = nullptr) {
    assert(!native_mmvq_il_supported(8,t,out));
    const bool pair = w2 != nullptr;
    const int threshold = std::atoi(env("STRATA_DENSE_I8_TC_MIN_T","9"));
    if (!pair && out >= 1024 && t >= threshold && on("STRATA_DENSE_I8_TC",true)) {
        expect("dense_i8_tc_decode_ksplit_kernelILi8E"+integer(t > 8 ? 2 : 1), (out+15)/16,256,s,{w,x,y,in,out,t});
    } else if (t == 1) {
        assert(!pair);
        expect("native_small_mmvq_kernelINS1_8Q80BlockELi8E"+flag(in < 1024), in < 1024 ? (out+3)/4 : out,
               dim3(32,4),s,{w,x,y,in,out});
    } else {
        assert(t >= 2 && t <= 8);
        const auto* rows = env("STRATA_NO_MMVQ_ROWS2");
        bool one = in >= 1024 && (*rows ? *rows != '0' : out >= 2048);
        int r = pair || one ? 1 : 2;
        expect("native_mmvq_multi_kernelINS1_11SmallTraitsINS1_8Q80BlockELi8EEE"+integer(t)+"Li4E"+
               integer(r)+flag(on("STRATA_TSUM"))+flag(pair)+"E", pair ? out*2 : (out+r-1)/r,dim3(32,4),s,
               {w,x,y,in,out,w2,y2});
    }
}
alignas(256) uint8_t weights[8][256], xq_[8*2304], xil_[8*2304], sh_xq_[8*2304], nat_xq_[8*2304];
alignas(256) float mixed_[8*N], shared_[8*N], sh_gate_[8*FF], sh_up_[8*FF], sh_g_[8];
alignas(256) float parts_[8*K*N], w_[8*K], bo_[8*N], logits_[8*NE];
alignas(256) float head_logits_[8*n_vocab_], head_mixed_[8*N];
alignas(256) int ids_[8*K], plan_[2*552+16], m_out_[8], arg_scratch_[2048];
alignas(256) uint32_t m_plan_err_[1], nf[8*16];
alignas(256) uint8_t hit_scratch_[512*1024];
alignas(256) uint16_t router[128], scalar[128], sh_bf16_[8*N];

void projections() {
    assert(native_mmvq_multi_exact() && !native_q8_0_packed_enabled() && !native_q8_0_inplace_enabled());
    assert(dense_i8_tc_type_ok(8) && dense_i8_tc_supported());
    assert(dense_i8_tc_decode_enabled() == on("STRATA_DENSE_I8_TC",true));
    struct Shape { int in, out; };
    for (auto [in,out] : {Shape{N,FF},{N,4096},{N,8192},{N,12288},{N,n_vocab_},{FF,N},{4096,N},
                           {992,2049},{1024,2047},{1024,2048},{N,1023},{N,1024}}) {
        for (int t = 1; t <= 8; ++t) {
            mmvq(weights[0],xq_,head_logits_,in,out,t,cs);
            native_mmvq(8,weights[0],xq_,head_logits_,in,out,t,cs);
            finish();
        }
    }
    // Calls above the eight-column verifier limit are diagnostic controls.
    if (dense_i8_tc_decode_enabled()) for (int t : {9,16}) {
        mmvq(weights[0],xq_,head_logits_,N,2048,t,cs);
        native_mmvq(8,weights[0],xq_,head_logits_,N,2048,t,cs);
        finish();
    }
    const auto pair = [](int in, int out, int t, int type = 8) {
        return native_mmvq_pair(type,weights[0],weights[1],xq_,sh_gate_,sh_up_,in,out,t,cs);
    };
    assert(!pair(N,FF,1) && !pair(N,FF,9) && !pair(992,FF,2) && !pair(1025,FF,2) && !pair(N,FF,2,12));
    assert(!native_mmvq_pair(8,weights[0],nullptr,xq_,sh_gate_,sh_up_,N,FF,2,cs));
    assert(!native_mmvq_pair(8,weights[0],weights[1],xq_,sh_gate_,sh_up_,N,FF,2,nullptr));
    mmvq(weights[0],xq_,sh_gate_,1024,FF,2,cs,weights[1],sh_up_);
    assert(pair(1024,FF,2));
    finish();
    // Actual host registry, not real packed weights or in-place conversion.
    alignas(256) static int8_t packed[N*N/32*34];
    assert(native_q8_0_packed_eligible(N,N) && !native_q8_0_packed_eligible(N,FF));
    for (int w : {0,1}) {
        native_q8_0_packed_register(weights[w],packed,N,N);
        const int8_t* qs{};
        const void* scale{};
        int ni = 0, no = 0;
        assert(native_q8_0_packed_lookup(weights[w],&qs,&scale,&ni,&no));
        assert(ni == N && no == N && qs == packed && scale == packed+N*N && !pair(N,N,2));
        expect("native_q8_0_packed_kernelILi2E"+flag(on("STRATA_TSUM")),640,dim3(32,4),cs,
               {packed,packed+N*N,xq_,bo_,N,N,640});
        native_mmvq(8,weights[w],xq_,bo_,N,N,2,cs);
        finish();
        native_q8_0_packed_unregister(weights[w]);
        assert(!native_q8_0_packed_lookup(weights[w],nullptr,nullptr,nullptr,nullptr));
    }
    for (int i = 0; i < 4; ++i) {
        try {
            native_mmvq(8,i == 0 ? nullptr : weights[0],i == 1 ? xq_+1 : xq_,bo_,i == 2 ? 33 : N,FF,1,i == 3 ? nullptr : cs);
            std::abort();
        } catch (const std::invalid_argument&) {}
    }
}

// Verify projection shapes and the unroll bit actually passed, including the
// rows variant (which has no fast argument). No arithmetic is performed.
void bf16(int n, bool gate, bool aux, cudaStream_t s) {
    auto* wt = gate ? scalar : router;
    float* y = gate ? sh_g_ : logits_;
    const int out = gate ? 1 : NE;
    int fast = std::atoi(env("STRATA_SMALL_UNR","0")) & 1;
    if (n == 1 && aux) {
        expect("bf16_f32_mmvf_aux1_kernelILi256E",257,256,s,{mixed_,wt,y,scalar,sh_g_,N,out,fast});
    } else if (n == 1) {
        expect("bf16_f32_mmvf_kernelILi256E",out,256,s,{mixed_,wt,y,N,fast});
    } else if (on("STRATA_MMVF_ROWS") && !gate) {
        expect("bf16_f32_mmvf_rows_kernelILi256E"+integer(n<=4 ? 4 : 8)+"Li4E"+flag(on("STRATA_TSUM"))+flag(aux),
               64+aux,256,s,{mixed_,int64_t(N),wt,y,int64_t(out),N,out,n,aux ? scalar : nullptr,
                             aux ? sh_g_ : nullptr,int64_t(aux ? 1 : 0)});
    } else if (aux) {
        expect("bf16_f32_mmvf_multi_aux_cta_kernelILi256E"+integer(n),257,256,s,
               {mixed_,int64_t(N),wt,y,int64_t(out),scalar,sh_g_,int64_t(1),N,out,fast});
    } else {
        expect("bf16_f32_mmvf_multi_kernelILi256E"+integer(n<7 ? n : 8)+flag(n<7),out,256,s,
               {mixed_,int64_t(N),wt,y,int64_t(out),N,n,fast});
    }
}
int32_t residency[NE*g.n_layers];
unsigned long long slot_off_d_[NE*g.n_layers], rs_dev_[17*g.n_layers*16];
struct WeightRef { const void* data; int native_type = 8; const void* native_data = data; };
struct Table {
    WeightRef gate{scalar};
    const WeightRef* get(std::string_view name) const {
        assert(name == "ffn_gate_inp_shexp.weight");
        return &gate;
    }
} v;
struct Hits { int32_t* d_res; uint8_t* cache_base; long long blob; const int32_t* h_res; };
const Hits hits_{residency,weights[7],3342336,nullptr};
void route(int n, int layer, bool auxiliary, bool stats, bool q4, long long capacity) {
    auto* table = residency + layer*NE;
    if (q4) bf16(n,false,auxiliary,cs);
    if (stats || !q4) {
        if (q4) expect("route_topk_logitsILi256ELi8E",1,dim3(32,n),cs,{logits_,ids_,w_,n});
        if (stats) expect("route_marginal_stats_kernel",1,32,cs,{ids_,n,K,rs_dev_+(n*g.n_layers+layer)*16});
        bool warp = q4 && n <= 4;
        expect(warp ? "resident_plan_warp_kernel" : "resident_plan_kernelILi128ELb0E",1,warp ? 32 : 128,cs,
               {ids_,n*K,K,table,NE,weights[7],slot_off_d_,3342336LL,plan_,capacity,nullptr,0,m_plan_err_});
    } else if (n == 1) {
        expect("route_and_plan_256x8_t1_kernel",1,32,cs,
               {logits_,ids_,w_,table,weights[7],slot_off_d_,3342336LL,plan_,capacity,m_plan_err_});
    } else {
        expect(n <= 4 ? "route_and_plan_256x8_m4_kernel" : "route_and_plan_256x8_m8_kernel",1,dim3(32,n),cs,
               {logits_,ids_,w_,n,table,weights[7],slot_off_d_,3342336LL,plan_,capacity,m_plan_err_});
    }
}
void shared(int n, bool aux, bool pair, bool fork) {
    auto s = fork ? side : cs;
    auto* q = fork ? sh_xq_ : xq_;
    expect("native_quantize_q8_1_kernel",8*n,256,s,{mixed_,q,N*n});
    if (pair) {
        mmvq(weights[1],q,sh_gate_,N,FF,n,s,weights[2],sh_up_);
        ++pair_count;
    } else {
        mmvq(weights[1],q,sh_gate_,N,FF,n,s);
        mmvq(weights[2],q,sh_up_,N,FF,n,s);
    }
    if (on("STRATA_FUSED_SWIGLU_Q81",true)) {
        expect("native_swiglu_quantize_q8_1_kernel",2*n,256,s,{sh_gate_,sh_up_,q,FF*n});
    } else {
        expect("native_swiglu_kernel",4*n,128,s,{sh_gate_,sh_up_,sh_gate_,FF*n});
        expect("native_quantize_q8_1_kernel",2*n,256,s,{sh_gate_,q,FF*n});
    }
    mmvq(weights[3],q,shared_,FF,N,n,s);
    if (!aux) {
        bf16(n,true,false,s);
        expect("sigmoid_scale_rows_vec4_kernel",dim3(4,n),128,s,{shared_,sh_g_,512});
    }
}

struct Head {
    bool split, called = false;
    bool loaded() const { return true; }
    int type() const { return 8; }
    int max_split_t() const { return 2; }
    bool is_split() const { return split; }
    std::nullptr_t bitplane() const { return nullptr; }
    const void* weights() const { return ::weights[4]; }
    void run_verify_split(void* q, void* il, float* logits, int h, int t, bool interleave, void* scratch,
                          int* ids, uint32_t* flags, void* stream) {
        assert(split && !called && t <= 2 && h == 0 && q == xq_ && il == xil_ && logits == head_logits_);
        assert(ids == m_out_ && scratch == arg_scratch_ && stream == cs && interleave == on("STRATA_MMVQ_IL",true));
        assert(flags == (on("STRATA_NAN_GUARD",true) ? nf : nullptr));
        called = true; // stop at this boundary; no split implementation or peer work
    }
};
struct Verifier {
    int max_t_;
    int64_t plan_i32_ = 0, dst2_off_ = 0;
    int lb_ = 0, le_ = 8;
    bool all_resident_ = false, ar_off_ = false, batch_rec_ = false;
    const int32_t* h_res_ = nullptr;
    const strata::core::ModelGeometry* g_ = &g;
#include "resident.inc"
#include "key.inc"
    void init_table(const Hits& hits) {
#include "res_init.inc"
        } } // omit diagnostic messages, not the table scan
    }
    void refresh_table() {
#include "refresh.inc"
        }
    }
    void capacity() {
        const int T = max_t_;
#include "capacity.inc"
        assert(plan_i32_ == (T == 4 ? 296 : 552));
        assert(dst2_off_ == (T == 4 ? 264 : 520) && size_t(2*plan_i32_+16) <= std::size(plan_));
    }
    static bool nan_guard_on();
    bool group(int n, int control = 0);
    bool head(int T, bool split);
};
#include "flags.inc"

bool Verifier::group(int n, int control) {
    // One all-resident, no-adapter group. Early exits are predicate
    // checks only; don't simulate another owner's plan or CPU expert pool.
    const bool prof_on_ = std::getenv("STRATA_VERIFY_PROFILE") != nullptr;
    const bool rs_on_ = on("STRATA_ROUTE_STATS"); // control assumes stats storage was available
    const bool has_gate_l = control == 1;
    cudaStream_t sh_cs_ = control == 2 ? nullptr : side;
    auto ev_fork_ = control == 3 ? nullptr : begin_side;
    auto ev_join_ = control == 4 ? nullptr : end_side;
    constexpr bool split_ = false;
    const int T = n;
    assert(!batch_rec_ || n <= 2);
    const WeightRef wr{router};
    const WeightRef* w_router = control == 5 ? nullptr : &wr;
#include "select.inc"
    assert(n >= 1 && n <= max_t_ && G == 1 && tb_[0] == 0 && te_[0] == n);
    assert(dec_batch && !g_qfuse() && !g_qfuse_hc() && !g_qdedup());
    if (!ar_on()) {
        assert(!lfuse_on(n) && !w_sgi && sh_fork_late == sh_fork);
        return true;
    }
    assert(!sh_fork_late && sh_stream == (sh_fork ? side : cs));
    if (control == 1) { assert(!w_sgi); return true; }
    if (control >= 2 && control <= 4) { assert(!sh_fork); return true; }
    if (control == 5) { assert(!route_native_multi); return true; }
    const bool q4 = on("STRATA_Q4_OPT"), lfuse = on("STRATA_LFUSE");
    const bool fork = on("STRATA_SH_STREAM",true) && !prof_on_;
    const bool aux = q4 && lfuse && on("STRATA_LFUSE_GATE",true) && (n <= 4 || on("STRATA_MMVF_ROWS"));
    const bool pair = n > 1 && lfuse && on("STRATA_LFUSE_PAIR",true);
    assert(route_native_multi == q4 && route_and_plan_256x8_supported() == q4 && sh_fork == fork);
    assert(!lfuse_on(9));
    forks += sh_fork;
    constexpr int tb = 0, grp = 0, pass = 0;
    const int l = le_-1; // last layer of the selected stage
    assert(phase == Phase::idle);
    if (fork) phase = Phase::fork;
#include "fork.inc"
    assert(phase == (fork ? Phase::branched : Phase::idle));
    route(n,l,aux,rs_on_,q4,n <= 4 ? 32 : 64);
    if (route_native_multi) {
#include "router.inc"
    }
    // Q4-off stops at the non-native router boundary. Simulate its output
    // addresses for the separate resident_plan and downstream checks.
#include "route_plan.inc"
    finish();
    assert(sg_ready == aux && plan_fused == (q4 && !rs_on_));
    aux_count += sg_ready;
    fused_plans += plan_fused;
    const WeightRef wg{weights[1]}, wu{weights[2]}, wd{weights[3]};
    auto *wsg = &wg, *wsu = &wu, *wsd = &wd;
    auto* wgi = &v.gate;
    bool sg_gated_[1]{};
    constexpr bool loop_on = false, qdedup = false;
    auto* xm = mixed_;
    shared(n,aux,pair,fork);
#include "shared.inc"
    finish();
    assert(sg_gated_[0] == aux && nsw.q8_1_il == (fork || !g_mmvq_il() ? nullptr : xil_));
    if (fork) phase = Phase::signal;
#include "signal.inc"
    assert(phase == (fork ? Phase::running : Phase::idle));
    // Different quantizer, different scratch, same source. One actual mode-8
    // host launch pair; the plan is an address layout, not populated groups.
    const auto L = native_expert_layout(8,8,N,FF);
    assert(native_expert_scratch_bytes(n*K,FF) <= sizeof(hit_scratch_));
    auto* hidden = hit_scratch_ + 3*n*K*FF*sizeof(float);
    expect("20quantize_q8_1_kernel",8*n,256,cs,{mixed_,nat_xq_,int64_t(n)*N});
    // Effective four-row capacity; only the wider diagnostic windows use
    // the build limit. Expect offsets independently of the source formulas.
    const auto* ptr = plan_+(n <= 4 ? 102 : 198);
    expect("native_gu_fused_kernelILi8E",dim3(16,n*K),256,cs,
           {ptr,plan_+4,plan_,plan_+(n <= 4 ? 69 : 133),nat_xq_,L,hidden},9216);
    expect("native_down_lds_kernelILi8E",dim3(32,n*K),256,cs,
           {ptr,plan_+4,plan_,plan_+(n <= 4 ? 37 : 69),hidden,L,parts_},2304);
#include "plan.inc"
    auto grouped = [&](const auto* gp, const auto* gs, const auto* gn, int64_t gy, float* dst_buf, bool vram) {
        assert(vram && !gy);
#include "grouped.inc"
    };
#include "resident_call.inc"
    finish();
    if (fork) phase = Phase::join;
#include "join.inc"
    assert(phase == (fork ? Phase::joined : Phase::idle));
    phase = Phase::idle;
    if (aux) expect("combineILb1ELb1E",dim3(8,n),256,cs,{parts_,w_,shared_,bo_,int64_t(N),K,sh_g_});
    else expect("combine_k10_vec4E",dim3(4,n),128,cs,{parts_,w_,shared_,bo_,int64_t(512)});
    std::string err;
#include "combine.inc"
    {
        assert(n == 1);
        const struct { float *weights, *shared; } b{w_,shared_};
        auto *parts = parts_, *out = bo_;
        auto stream = cs;
        int k = K;
#include "single.inc"
    }
    finish();
    return true;
}

#include "head_flags.inc"
static_assert(STRATA_GR_FAST_BUILD == 1);
bool Verifier::head(int T, bool split) {
    assert(le_ == g.n_layers && T > 0 && T <= max_t_);
    Head descriptor{split};
    auto* head_ = &descriptor;
    auto* m_nf_ = nf;
    bool head_bitplane_used_ = false;
    // Synthetic BF16 final mixer. Check the real argument assembly and
    // destination test; stop before the GR kernels (not linked here).
    assert(!g_qfuse() && !g_qfuse_hc());
    unsigned* qcnt_ = nullptr;
    constexpr int HC = g.hc;
    constexpr bool loop_on = false;
    enum class WeightKind { F32, Bf16InF32 };
    struct Weight { WeightKind kind; const void* data; const void* hc_q8 = nullptr; };
    const Weight norm{WeightKind::F32,weights[0]}, down{WeightKind::Bf16InF32,weights[5]}, up{WeightKind::Bf16InF32,weights[6]};
    auto *hn = &norm, *hd = &down, *hu = &up;
    static float R_[8*HC*N], xn_[8*HC*N], lo_[8*g.hc_lr], rs_[8*HC], inj2_[8*HC], head_inj_[HC];
    auto cvec = [] { return [] { struct Off { bool covers(int) const { std::abort(); } }; return Off{}; }(); };
#include "head_args.inc"
    assert(!fuse_head_gr && head_mix_multi_enabled());
    int calls = 0;
    auto fused_gr_read_multi = [&](const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream) {
        assert(!calls++ && n_tok == T && n_tok <= kFusedGrMaxT && xn_scratch == xn_ && stream == cs);
#include "head_image.inc"
        assert(!q32_no_cnt && !q8 && m.T == T && m.xn == xn_);
        for (int t = 0; t < T; ++t) {
            const auto& r = m.a[t];
            assert(!r.apply && !r.q8_cnt && !a[t].q8_mixed && !r.q8_mixed && !r.w_inject && !r.inject_out);
            assert(r.R == R_+t*HC*N && r.R_out == r.R && r.mixed == head_mixed_+t*N);
            assert(r.w_norm == hn->data && r.w_down == hd->data && r.w_up == hu->data && !r.q8_up && !r.q8_down);
            assert(r.lo == lo_+t*256 && r.rs == rs_+t*4 && r.eps == 1e-6f);
        }
        return q8;
    };
    std::string err;
    expect("native_quantize_q8_1_kernel",8*T,256,cs,{head_mixed_,xq_,T*N});
    if (!split) {
        mmvq(weights[4],xq_,head_logits_,N,n_vocab_,T,cs);
        if (on("STRATA_ARGMAX_ROWS",true) && on("STRATA_MULTI_BLOCK_ARGMAX",true)) {
            expect("argmax_rows_kernel",dim3(61,T),256,cs,{head_logits_,n_vocab_,(n_vocab_+60)/61,0,arg_scratch_,nullptr,m_out_});
            ++picks;
        } else {
            SamplerParams p;
            p.temperature = 0;
            p.greedy = true;
            expect("sampler_greedy_kernel",T,1024,cs,{head_logits_,n_vocab_,nullptr,0,p,0,0,m_out_});
        }
        if (on("STRATA_NAN_GUARD",true)) {
            expect("logits_nonfinite_kernel",dim3(16,T),256,cs,{head_logits_,n_vocab_,15520,m_nf_});
            ++guards;
        }
    }
#include "head_mix.inc"
        } else std::abort();
        assert(!mix_q8 && !use_bitplane && !q8_head);
#include "head.inc"
    finish();
    assert(calls == 1 && descriptor.called == split);
    return true;
}

#include "self_commit.inc"
// Last-stage sampler state is indexed by slot, not by active count. Extract
// only the host ledger of stage_batch, not its state transfers or graphs.
// Nothing reads the synthetic device arrays, including the sampled tokens.
struct SlotSampler {
    SlotSampler* next_ = nullptr;
    const strata::core::ModelGeometry* g_ = &g;
    int le_ = g.n_layers;
    std::array<int,4> slots_{}; // only the size is used by slot_row_draw
    std::vector<SamplerParams> slot_sp_;
    std::vector<float*> slot_bias_dev_;
    std::vector<std::vector<int32_t>> slot_tail_;
    int last_rows_[4]{}, last_t_ = 0, row_base_ = -1;
    int32_t last_tokens_[4]{};
    int64_t last_pos_b_[4]{};
    bool last_batch_ = false;
    uint32_t nf_mask_ = 0;
    int nf_row_ = -1;
    int64_t nf_pos_ = -1;
    SlotSampler() {
        SamplerParams sampling_;
        std::array<int,4> slots{};
#include "slot_init.inc"
    }
#include "slot_settings.inc"
    void stage(const int* rows, int S, int hbase, const int32_t* tokens, const int64_t* pos) {
        assert(S > 0 && S <= 4);
#include "slot_stage.inc"
        assert(last_t_ == S && last_batch_ && row_base_ == hbase);
    }
    void flags(const uint32_t* h_nf_) {
        // Independent host flags only; omit the diagnostic injection hook.
        const int T = last_t_, last_pos0_ = 0;
        const int64_t* pos_b = last_pos_b_;
        auto nan_guard_on = Verifier::nan_guard_on;
#include "slot_flags.inc"
    }
    int slot_row_draw(int S, int t, SamplerParams& sp, const int32_t*& hist, int& hlen,
                      std::vector<int32_t>& hrows, std::string& err) {
        assert(S == last_t_ && t >= 0 && t < S);
#include "row.inc"
        // A host-only history probe can reach this boundary. Do not let
        // sample_rows use an untransferred history or allocate device memory.
        err = "history boundary";
        return -1;
    }
    void ensure_full_logits(int T, bool sync) const {
        assert(T == last_t_ && !sync);
        Head head{false};
        const auto* head_ = &head;
        constexpr bool split_logits_materialized_ = false;
#include "full_logits.inc"
        std::abort();
    }
    bool sample_rows(int S, std::string& err) {
        auto cs_ = cs;
#include "sample.inc"
    }
    void check(bool failure = false) {
        assert(!sampling && !expect_sync && !capture && !pending && !cursor);
        sampling = true;
        fail_sync = failure;
        expect_sync = !queue.empty();
        std::string err;
        assert(sample_rows(last_t_,err) == !failure);
        assert(!expect_sync && err == (failure ? "verify batch: the row sampling failed" : ""));
        if (!queue.empty()) finish();
        fail_sync = sampling = false;
    }
};
void expect_draw(int t, unsigned seed, int64_t position) {
    SamplerParams sp;
    sp.seed = seed;
    sp.counter = position;
    assert(sp.temperature == 1 && sp.top_p == .95f && sp.top_k == 20 && !sp.greedy && !sp.logit_bias);
    expect("sampler_split_part_kernel",61,128,cs,{head_logits_+t*n_vocab_,n_vocab_,nullptr,0,sp,20,61,sample_scratch});
    expect("sampler_split_merge_kernel",1,32,cs,{sample_scratch,61,n_vocab_,sp,20,m_out_+t});
}

// Exhaust the occupancy masks, not arrival order or graph scheduling. The
// two pipeline groups use separate hand-off ranges, NOT two plan groups
// inside record_window. A pad row still owns a slot and invalidates its cache.
void slots(Windows w) {
    struct BSlot { bool active, cached; int32_t x; int64_t p; };
    struct Window { int S = -1, active = -1; int32_t tok[2]{}; int64_t pos[2]{}; };
    int counts[4]{}, live = 0, pads = 0;
    const int GS = w.group;
    constexpr int cuts[] = {8,20,32};
    assert(!std::getenv("STRATA_NAN_INJECT"));
    for (unsigned mask = 0; mask < 16; ++mask) {
        std::array<BSlot,4> bs;
        for (int b = 0; b < 4; ++b) bs[b] = {bool(mask & (1u<<b)),true,501+b,3508+b};
#include "active.inc"
        for (int pick = 0; pick < 2; ++pick) {
            const int base = pick*GS;
            const unsigned pair = (mask >> base) & 3;
            ++counts[pair];
            assert(group_active(pick) == (pair != 0));
            if (!group_active(pick)) continue;
            Window G;
#include "padding.inc"
            const int S = G.S;
            assert(S == (pair == 1 ? 1 : 2) && G.active == (pair == 3 ? 2 : 1));
#include "rows.inc"
            assert(!strata::core::batch_rows_error(rows,S,G.pos,4,w.limit,base,true,w.handoff));
            assert(strata::core::batch_rows_error(rows,S,G.pos,4,w.limit,base,true,base+S-1));
            std::vector<int> key{base};
            for (int t = 0; t < S; ++t) {
                const auto& sl = bs[base+t];
                assert(rows[t] == base+t && G.tok[t] == (sl.active ? sl.x : 0));
                assert(G.pos[t] == (sl.active ? sl.p : 0) && sl.cached == sl.active);
                key.push_back(base+t);
            }
            if (S == 1) assert(bs[base+1].cached);
            assert(batch_self_commits(rows,S));
            live += G.active;
            pads += S-G.active;
            // Two independent histories: no previous use vs every slot
            // previously sampled. Active requests overwrite their settings.
            for (bool prior : {false,true}) {
                SlotSampler stages[4];
                for (int d = 0; d < 3; ++d) {
                    stages[d].next_ = &stages[d+1];
                    stages[d].le_ = cuts[d];
                }
                auto& vk = stages[3];
                for (int b = 0; b < 4; ++b) {
                    SamplerParams p;
                    p.penalty_last_n = 64; // neutral penalties
                    p.seed = 700+b;
                    if (prior) stages[0].set_slot_sampling(b,p);
                    p.seed = 432+b;
                    if (bs[b].active) stages[0].set_slot_sampling(b,p);
                }
                vk.stage(rows,S,base,G.tok,G.pos);
                for (int t = 0; t < S; ++t) {
                    const int b = base+t;
                    if (bs[b].active) expect_draw(t,432+b,bs[b].p);
                    else if (prior) expect_draw(t,700+b,0);
                    else assert(vk.slot_sp_[b].greedy && vk.slot_sp_[b].temperature == 0);
                }
                vk.check();
                // batch_poll checks flags after drawing; the scheduler
                // filters inactive rows before acting on their flags.
                for (int bits = 0; bits < (1<<S); ++bits) {
                    uint32_t host_flags[2*kNonfiniteBlocks]{};
                    for (int t = 0; t < S; ++t) host_flags[(t+1)*kNonfiniteBlocks-1] = (bits>>t)&1;
                    vk.flags(host_flags);
                    const int want = on("STRATA_NAN_GUARD",true) ? bits : 0;
                    assert(vk.nf_mask_ == unsigned(want));
                    assert(vk.nf_row_ == (!want ? -1 : want&1 ? 0 : 1));
                    assert(vk.nf_pos_ == (want ? G.pos[vk.nf_row_] : -1));
                    const int gi = pick;
                    constexpr bool pmtp = false;
                    int failed = 0, emitted = 0;
#include "slot_verdict.inc"
                            failed |= 1<<t;
                        } else emitted |= 1<<t;
                    }
                    assert(failed == (int(pair)&want) && emitted == (int(pair)&~want));
                }
            }
            Verifier model{w.limit};
            key.push_back(0);
            assert(model.bkey(rows,S,base) == key);
            model.ar_off_ = true;
            key.back() = 1;
            assert(model.bkey(rows,S,base) == key);
        }
    }
    for (int c : counts) assert(c == 8);
    assert(live == 32 && pads == 8);
    // Layout checks only: repeated rows are not ordinary pipelined drafts.
    const int64_t pos[] = {4,5,7,8,9};
    const int rows[] = {0,0,2,2,2}, hole[] = {0,2,0}, bad[] = {4};
    auto check = [&](const int* r, int s, int base, const char* why) {
        const char* reason = strata::core::batch_rows_error(r,s,pos,4,w.limit,base,true,w.handoff);
        assert(why ? reason && !std::strcmp(why,reason) : !reason);
    };
    check(rows,4,4,nullptr);
    assert(!batch_self_commits(rows,4) && !batch_self_commits(rows,0));
    for (auto [s,b] : {std::pair{0,0},{5,0},{1,-1},{4,5}})
        check(rows,s,b,"verify: batch rows out of range (init_slots)");
    check(bad,1,0,"verify: a batch row's slot is out of range");
    check(hole,3,0,"verify: a slot's proposed rows must be contiguous");
    check(rows+2,3,0,"verify: proposed rows must have consecutive positions");
}

// Diagnostic permutation, history rows and sampler failure paths. Never
// stage a penalty history on device or dereference a launch argument.
void draws() {
    SlotSampler v;
    const int rows[] = {3,1,0,2};
    const int32_t tokens[] = {0,204,17,6};
    const int64_t pos[] = {0,3508,28588,1048575};
    v.stage(rows,4,0,tokens,pos);
    v.check(); // fresh greedy slots: no redraw or stream join
    for (int i = 0; i < 4; ++i) {
        SamplerParams p;
        p.seed = 432+rows[i];
        p.penalty_last_n = 64;
        v.set_slot_sampling(rows[i],p);
        expect_draw(i,p.seed,pos[i]);
    }
    v.check();
    assert(allocated);
    SamplerParams sp;
    const int* hist = ids_;
    int hlen = 9;
    std::vector<int32_t> history;
    std::string err;
    auto choose = [&](int t) { return v.slot_row_draw(4,t,sp,hist,hlen,history,err); };
    auto& first = v.slot_sp_[3];
    first.greedy = true;
    assert(!choose(0) && !hist && !hlen);
    first.logit_bias = mixed_;
    assert(choose(0) == 1 && sp.logit_bias == mixed_);
    first.logit_bias = nullptr;
    first.penalty_repeat = 1.1f;
    const int32_t tail[] = {19,22,29};
    v.set_slot_history(3,tail,3);
    v.set_slot_history(1,tail+2,1);
    for (int length : {1,3,64,4096,4097}) {
        first.penalty_last_n = length;
        assert(choose(0) == -1 && err == "history boundary" && !hist && sp.counter == 0);
        assert(hlen == std::min(length,4096) && history.size() == 4u*hlen);
        for (int t = 0; t < 4; ++t) for (int j = 0; j < hlen; ++j) {
            const int previous = t == 0 ? 3 : t == 1 ? 1 : 0;
            assert(history[(t+1)*hlen-1-j] == (!j ? tokens[t] : j <= previous ? tail[3-j] : -1));
        }
    }
    assert(choose(1) == 1 && !sp.penalty_last_n && !hlen && !hist);
    sampling = true;
    capture = true;
    expect("sampler_one_block_kernel",1,1024,cs,{head_logits_,n_vocab_,nullptr,0,sp,m_out_});
    sample_tokens(head_logits_,1,n_vocab_,nullptr,0,sp,m_out_,cs);
    finish();
    capture = false;
    // Another stream refuses both attempts, then remembers the failed size.
    refuse_scratch = true;
    for (int i = 0; i < 2; ++i) {
        expect("sampler_one_block_kernel",1,1024,side,{head_logits_,n_vocab_,nullptr,0,sp,m_out_});
        sample_tokens(head_logits_,1,n_vocab_,nullptr,0,sp,m_out_,side);
        finish();
        assert(refusals == 2);
    }
    refuse_scratch = sampling = false;
    v.stage(rows+1,1,0,tokens+1,pos+1);
    expect_draw(0,433,pos[1]); // first stream still owns its scratch
    v.check(true);
}

// Synthetic eligible BF16 prefill descriptors. This checks only the branch
// condition, not gr_upmix, cuBLAS, or the actual contents of any model.
namespace core { enum class WeightKind { Bf16InF32, Other }; }
#include "pf_flags.inc"
bool prefill(int64_t T, int bad = 0) {
    constexpr int LR = g.hc_lr, D = g.hc_dim();
    struct { bool lo16_lo, mixed_bf_lo; } m{bad == 1,bad == 2};
    struct Weight {
        const void* q8_scale;
        core::WeightKind kind;
        const void* data;
        int ne0, ne1;
    } weight{bad == 3 ? weights[0] : nullptr, bad == 4 ? core::WeightKind::Other : core::WeightKind::Bf16InF32,
             bad == 5 ? nullptr : weights[1], LR+(bad == 6), D+(bad == 7)};
    auto* wu = &weight;
#include "pf_gate.inc"
        return true;
    }
    return false;
}
}

int main() {
    assert(getuid() == 1000 && geteuid() == 1000 && registered == REGISTRATIONS);
    assert(!*env("CUDA_VISIBLE_DEVICES","bad") && !std::strcmp(env("NVIDIA_VISIBLE_DEVICES"),"void"));
    const auto windows = initialize();
    slots(windows);
    const int profile_limit = windows.limit;
    assert(!std::strcmp(env("STRATA_EXP_MODE"),"8"));
    projections();
    for (int t : {1,32,33,127,128,2048}) {
        assert(prefill(t) == (on("STRATA_HC_UPMIX") && t >= 33 && t >= std::atoi(env("STRATA_PF_SWITCH_MIN_T","0"))));
        for (int bad = 1; bad <= 7; ++bad) assert(!prefill(t,bad));
    }
    // Host-only residency table. Never read synthetic device memory. Test
    // each stage's two boundaries, initial holes and later loans/returns.
    std::array<int32_t,NE*g.n_layers> host;
    for (size_t i = 0; i < host.size(); ++i) host[i] = int(i);
    Hits hits = hits_;
    hits.h_res = host.data();
    constexpr int cuts[] = {0,8,20,32,40};
    for (int stage = 0; stage < 4; ++stage) {
        Verifier probe{profile_limit};
        probe.lb_ = cuts[stage];
        probe.le_ = cuts[stage+1];
        for (int index : {probe.lb_*NE, probe.le_*NE-1}) {
            host[index] = -1;
            probe.init_table(hits);
            assert(!probe.ar_on());
            host[index] = index;
            probe.refresh_table();
            assert(!probe.ar_on()); // a failed init cannot be repaired by refresh
            probe.init_table(hits);
            assert(probe.ar_on());
            host[index] = -1;
            probe.refresh_table();
            assert(!probe.ar_on() && probe.group(2));
            host[index] = index;
            probe.refresh_table();
            assert(probe.ar_on());
        }
    }
    unsigned profile_aux = 0, profile_pairs = 0;
    for (int i = 0; i < windows.group + kVerifyMaxT; ++i) {
        const bool batch = i < windows.group;
        const int n = batch ? i+1 : i+1-windows.group;
        const int stage = i%4;
        Verifier model{n <= profile_limit ? profile_limit : kVerifyMaxT};
        model.lb_ = cuts[stage];
        model.le_ = cuts[stage+1];
        model.batch_rec_ = batch;
        model.capacity();
        for (int i = 0; i < 3; ++i) {
            Hits missing = hits;
            if (!i) missing.d_res = nullptr;
            else if (i == 1) missing.cache_base = nullptr;
            else missing.h_res = nullptr;
            model.init_table(missing);
            assert(!model.ar_on() && model.group(n));
        }
        model.init_table(hits);
        assert(model.ar_on() && model.group(n));
        Verifier final_stage{model.max_t_};
        final_stage.lb_ = cuts[3];
        final_stage.le_ = cuts[4];
        final_stage.batch_rec_ = batch;
        assert(final_stage.head(n,false));
        if (batch) assert(final_stage.head(n,true));
        if (!batch && n == profile_limit) {
            profile_aux = aux_count;
            profile_pairs = pair_count;
        }
        for (int c = 1; c <= 5; ++c) assert(model.group(n,c));
        assert(!bf16_gemv_fp32_mmvf_multi_aux(mixed_+1,N,router,logits_,NE,N,NE,n,scalar,sh_g_,1,cs));
        assert(!bf16_gemv_fp32_mmvf_multi_aux(mixed_,N,router,logits_,NE,N,63,n,scalar,sh_g_,1,cs));
    }
    draws();
    assert(!pending && !cursor && queue.empty());
    std::printf("profile-aux %u profile-pairs %u all-aux %u all-pairs %u fork %u fused-plan %u argmax %u guard %u launches %u\n",
                profile_aux,profile_pairs,aux_count,pair_count,forks,fused_plans,picks,guards,launches);
}
