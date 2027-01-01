// Private .74 CUDA admission experiment. Strata's checkpoint, K/V and residency
// routines, unchanged. See the accompanying MIT license for Strata.
namespace slot_stages {
using Session = strata::core::SessionState;
using Geometry = strata::core::ModelGeometry;
using Slots = std::vector<std::vector<std::unique_ptr<Session>>>;
constexpr int cuts[] = {0, 8, 20, 32, 40};
constexpr int64_t context = 1048576, limit = 32768;

// Reject shared staging, the process-wide park timing accumulator, host task
// dispatch and test hooks. The default segment allocator is mutex protected.
bool enabled() {
    if (!strata::core::q4_opt_enabled() || strata::kernels::kv_fp8_enabled()) return false;
    for (auto key : {"STRATA_PARK_ASYNC", "STRATA_PARK_TRACE", "STRATA_PARK_HOST_MEMCPY",
                     "STRATA_PARK_VRAM_MIB", "STRATA_CKPT_GATHER", "STRATA_CKPT_ASYNC",
                     "STRATA_CKPT_VRAM_SLOTS", "STRATA_CKPT_THREADS", "STRATA_SLOT_COPY_BATCHSYNC",
                     "STRATA_TEST_COPY_FAIL_AT", "STRATA_TEST_SLOW_COPY_US"})
        if (std::getenv(key)) return false;
    return true;
}

// Pinned session_init carve: check main and ALL four slots, not just the
// destination. A mapped K/V allocation can have two different addresses.
// Validate both, even for a short prefix. Never dereference a device address.
struct Ranges {
    struct Span { uintptr_t lo, hi; } spans[20 * 2 + 50 * 13];
    size_t count = 0, identical = 0;
    bool add(const void* p, size_t n) {
        const uintptr_t lo = reinterpret_cast<uintptr_t>(p);
        if (!lo || n == 0 || n > UINTPTR_MAX - lo || count == std::size(spans)) return false;
        spans[count++] = {lo, lo + n};
        return true;
    }
    bool separate() {
        std::sort(spans, spans + count, [](Span a, Span b) { return a.lo < b.lo; });
        for (size_t i = 1; i < count; ++i) if (spans[i].lo < spans[i-1].hi) return false;
        return count + identical == std::size(spans);
    }
    bool mapped(const strata::core::QsaState& st) {
        // layer.cpp::qsa_state_init: codes then scales, each already a
        // multiple of 16. The allocator reserves an extra 4 * 256 bytes.
        constexpr size_t codes = context * 512, scales = context * 16;
        constexpr size_t bytes = 2 * (codes + scales) + 4 * 256;
        if (st.host_allocation_bytes != bytes || !add(st.host_device_base, bytes)) return false;
        if (st.host_cpu_base == st.host_device_base) ++identical;
        else if (!add(st.host_cpu_base, bytes)) return false;
        const uintptr_t base = reinterpret_cast<uintptr_t>(st.host_device_base);
        return reinterpret_cast<uintptr_t>(st.host.k_q) == base &&
               reinterpret_cast<uintptr_t>(st.host.v_q) == base + codes &&
               reinterpret_cast<uintptr_t>(st.host.k_scale) == base + 2 * codes &&
               reinterpret_cast<uintptr_t>(st.host.v_scale) == base + 2 * codes + scales;
    }
    bool session(const Session& s, size_t k) {
        const int lo = cuts[k], hi = cuts[k+1], layers = (hi-lo)/4;
        if (s.layer_lo != lo || s.layer_hi != hi || s.max_cells != context || s.k != 8 || !s.qsa_states ||
            s.qsa_ord0 != lo/4 || s.qsa_alloc != layers || s.gdn_ord0 != 3*lo/4 || s.gdn_alloc != 3*layers ||
            !add(s.gdn_state, s.gdn_alloc * (128*32*128 + 8192*3) * sizeof(float)) ||
            !add(s.ple_hist, 9*4*2048*sizeof(float))) return false;
        for (int i = lo/4; i < hi/4; ++i) {
            const auto& st = s.qsa_states[i];
            const auto& m = st.map;
            if (st.kv_mode != 1 || !st.kv_int8 || st.kv_q4 || st.kv_rot || st.kv_hybrid || st.kv_elastic != -1 ||
                st.max_cells != context || st.n_pages != context/4 || st.n_slots != limit/4 ||
                st.idx_pooled_rows != context/4+2 || st.page_table != m.page_table ||
                m.n_blocks != st.n_pages || m.n_slots != st.n_slots || !mapped(st) ||
                st.idx_pooled != st.idx_pooled_allocation || st.idx_pooled_allocation_bytes != (context/4+2)*512 ||
                !add(st.idx_tail, 3*512) || !add(st.idx_dead, 512) || !add(st.idx_block_pos, 4) ||
                !add(st.idx_pooled, st.idx_pooled_allocation_bytes) || !add(m.page_table, context) ||
                !add(m.miss_block, limit) || !add(m.miss_slot, limit) ||
                !add(m.slot_block, limit) || !add(m.slot_stamp, limit) || !add(m.slot_ref, limit) ||
                !add(m.ctl, strata::kernels::kKvCtlInts*sizeof(int32_t))) return false;
        }
        return true;
    }
};

// Hold scratch until the device drain, including on exceptions. A false
// result from a stock helper can mean an internal stream/device sync failed.
// Never turn it into a successful one-token reply (DONE length + BADM 0).
struct Part {
    strata::core::ConversationCheckpoint ck;
    strata::core::ConversationKv img;
    std::string error;
    std::exception_ptr thrown;
    bool ok = false;

    template<class Transfer>
    void run(int device, Transfer transfer) noexcept {
        ok = false;
        int previous = -1, current = -1;
        if (cudaGetDevice(&previous) != cudaSuccess) return;
        {
            const strata::core::OnDevice here(device);
            if (cudaGetDevice(&current) != cudaSuccess || current != device) return;
            try { ok = transfer(); }
            catch (...) { thrown = std::current_exception(); }
            if (cudaDeviceSynchronize() != cudaSuccess) ok = false;
        }
        if (cudaGetDevice(&current) != cudaSuccess || current != previous) ok = false;
    }
};

enum class Outcome { stock, copied, fatal };

template<class Stages>
Outcome attempt(StageThreads& threads, Session& main, const Stages& stages, const Slots& slots,
                int b, const std::vector<int32_t>& ids, const Geometry& g) {
    if (ids.empty() || ids.size() > limit || stages.size() != 3 || slots.size() != 4 || b < 0 || b >= 4 ||
        g.n_layers != 40 || g.qsa_interval != 4 || g.n_embd != 2048 || g.hc != 4 || g.ssm_state_size != 128 ||
        g.ssm_v_heads != 32 || g.ssm_d_conv != 4 || g.ssm_conv_channels != 8192 || g.n_head_kv != 2 ||
        g.head_dim != 256 || g.idx_key_dim != 128 || g.idx_block != 4 || g.ssm_k_heads != 16 ||
        g.n_expert != 256 || g.n_expert_used != 8 || g.n_ff != 512 || !enabled()) return Outcome::stock;
    Ranges ranges;
    Session *src[4], *dst[4];
    for (size_t k = 0; k < 4; ++k) {
        if ((k && (!stages[k-1] || stages[k-1]->dev != int(k))) || slots[k].size() != 4) return Outcome::stock;
        src[k] = k ? &stages[k-1]->ss : &main;
        if (!ranges.session(*src[k], k)) return Outcome::stock;
        for (const auto& s : slots[k]) if (!s || !ranges.session(*s, k)) return Outcome::stock;
        dst[k] = slots[k][b].get();
    }
    if (!ranges.separate()) return Outcome::stock;
    // Four live checkpoints + one layer image per device: < 224 MiB payload at
    // the cap. Keep a full GiB over the external 12 GiB runtime refusal floor.
    const auto room = strata::core::available_host_bytes();
    if (!room || *room < (uint64_t{13} << 30)) return Outcome::stock;
    int caller = -1;
    if (cudaGetDevice(&caller) != cudaSuccess) return Outcome::fatal;
    if (caller != 0) return Outcome::stock;

    Part parts[4];
    // Overlap each checkpoint round trip and first K/V save. The trailing
    // barrier is the stock post-save sync; only then can another thread use img.
    threads.run(4, [&](size_t k) noexcept {
        auto& p = parts[k];
        p.run(int(k), [&] {
            if (cudaDeviceSynchronize() != cudaSuccess) return false;
            p.ck.ids = ids;
            return strata::core::conversation_checkpoint_save(p.ck, *src[k], g, p.error) &&
                   strata::core::conversation_checkpoint_restore(p.ck, *dst[k], g, p.error) &&
                   strata::core::conversation_kv_save(p.img, src[k]->qsa_states[src[k]->qsa_ord0],
                                                      g, ids.size(), true, p.error);
        });
    });
    for (const auto& p : parts) if (p.thrown) std::rethrow_exception(p.thrown);
    for (const auto& p : parts) if (!p.ok) return Outcome::fatal;

    // kv_stream_reset's stock launch check can call std::exit. Keep every
    // restore and its remaining layer loop on the caller AFTER the join.
    for (int k = 0; k < 4; ++k) {
        auto& p = parts[k];
        p.run(k, [&] {
            for (int64_t j = 0; j < src[k]->qsa_alloc; ++j) {
                const auto i = src[k]->qsa_ord0 + j;
                if (j) {
                    p.img = {};
                    if (!strata::core::conversation_kv_save(p.img, src[k]->qsa_states[i], g, ids.size(), true, p.error) ||
                        cudaDeviceSynchronize() != cudaSuccess) return false;
                }
                if (!strata::core::conversation_kv_restore(p.img, dst[k]->qsa_states[i], g, ids.size(), true, p.error))
                    return false;
            }
            return true;
        });
        if (p.thrown) std::rethrow_exception(p.thrown);
        if (!p.ok) return Outcome::fatal;
    }
    return Outcome::copied;
}
}  // namespace slot_stages
