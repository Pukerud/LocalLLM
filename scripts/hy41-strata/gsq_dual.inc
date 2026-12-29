// Included inside the pinned CUDA serve.cpp anonymous namespace. Two independent
// History/KV/indexer states. Only this thread touches the shared forward workspace.
// Host interleaving, NOT a two-row GEMM (adjacent rows would attend to each other).
struct GsqSlot {
    KvCache* kv = nullptr;
    std::unique_ptr<VisionPrompt> picture;
    // Declaration order matters: the async future joins before its task dies.
    std::unique_ptr<GsqImageTask> task;
    std::future<bool> encoding;
    ~GsqSlot() { if (task) task->cancel.store(true); }
    std::unique_ptr<Sampler> sampler;
    std::vector<int32_t> history;
    int prompt = 0, count = 0, limit = 0;
    bool ignore_eos = false, keep_text = false, cold = false, greedy921 = false;
    int overlap = 0;
    double gap = 0;
    std::chrono::steady_clock::time_point start, decode, previous;

    void finish(int slot, const char* reason) {
        const double total = ms_since(start);
        // The first output is a prompt result. With N emissions there are N-1
        // decode intervals, not N. Report actual intervals including stalls.
        const double gen = count > 1 ? std::chrono::duration<double, std::milli>(previous - decode).count() : 0;
        std::printf("BDONE %d %d %s %.3f read=%.3f gsq_gap=%.3f gsq_overlap=%d gsq_cold=%d gsq_ignore=%d gsq_greedy921=%d\n",
                    slot, count, reason, gen, std::max(0., total - gen), gap, overlap,
                    int(cold), int(ignore_eos), int(greedy921));
        std::fflush(stdout);
        if (keep_text && count && std::strcmp(reason, "cancel") != 0 && std::strcmp(reason, "nonfinite") != 0)
            history.resize(kv->len); // last emitted token has not been fed yet
        else history.clear();
        picture.reset();
        task.reset();
        sampler.reset();
    }
};

// Exercise both paths with different sequences, then repeat in reverse slot order.
// Do not report READY after only a one-token, one-cache warmup. This is a smoke
// check of state switching, not model quality, long-context or kernel parity.
static bool gsq_prime(const ServeState& s, GsqSlot* slots, int chunk) {
    int reference[2][2]{};
    SamplerConfig greedy{};
    greedy.temperature = 0;
    for (int pass : {0, 1}) {
        std::vector<int32_t> seq[2];
        for (int phase : {0, 1}) for (int b : {0, 1}) {
            const int i = b ^ pass;
            auto& kv = *slots[b].kv;
            if (!gsq_bind_slot(*s.fo->dense, *s.g, b, kv, phase == 0)) return false;
            if (phase == 0) seq[i].assign(chunk, i + 13);
            const std::vector<int32_t> input(seq[i].begin() + kv.len, seq[i].end());
            auto opt = *s.fo;
            opt.cache = &kv;
            opt.history = &seq[i];
            opt.want_logits = opt.logits_last_only = true;
            opt.device_logits_out = nullptr;
            std::vector<float> scores;
            std::string error;
            const bool probe = pass == 0 && b == 0;
            if (probe) gsq_probe_begin();
            if (!forward_prefill(*s.gguf, *s.g, *s.pack, input, scores, error, opt) ||
                (probe && !gsq_probe_end()) || kv.len != chunk + phase || scores.size() != std::size_t(s.vocab))
                return false;
            const auto next = Sampler(greedy).pick(scores.data(), s.vocab, seq[i]);
            if (next < 0 || next >= s.vocab || (pass && reference[i][phase] != next)) return false;
            reference[i][phase] = next;
            seq[i].push_back(static_cast<int32_t>(next));
        }
    }
    for (int b : {1, 0}) if (!gsq_bind_slot(*s.fo->dense, *s.g, b, *slots[b].kv, true)) return false;
    return true;
}

// parse_gen is intentionally permissive for old clients. Do not let atoi/strtol
// wrap an overlong count or silently treat a bad CSV entry as token zero here.
static bool gsq_ids(const std::string& gen, bool image, int context, int vocab) {
    const auto start = gen.find(' ') + 1, last = gen.rfind(' ');
    const auto split = gen.find(' ', start);
    if (!start || start >= last || last + 1 >= gen.size() || (image && split >= last)) return false;
    const auto in_range = [&](std::size_t a, std::size_t z, int max) {
        if (a >= z || z - a > 7) return false;
        int x = 0;
        for (; a < z; ++a) {
            if (gen[a] < '0' || gen[a] > '9') return false;
            x = x * 10 + gen[a] - '0';
        }
        return x < max;
    };
    if (!in_range(start, split, context)) return false;
    int n = 0;
    for (std::size_t a = last + 1; ; ) {
        const auto c = gen.find(',', a);
        if (++n >= context || !in_range(a, std::min(c, gen.size()), vocab)) return false;
        if (c == std::string::npos) return true;
        a = c + 1;
    }
}

static int gsq_loop(const ServeState& s) {
    if (!s.fo->dense || !dense_experts_complete(*s.fo->dense) || s.mtp || s.dfly || s.enable_suffix ||
        s.max_context != 1048576 || s.vocab != 120832 || s.vision_mode != VisionMode::Cpu || s.vision_shard.empty() ||
        s.session_cache_slots || s.conversation_cache_mib || s.cache->n_blocks != 42 ||
        !s.cache->resident_streaming || s.cache->resident_cells != 65536 || kv_format(*s.cache) != kKvQ4) return 2;
    const int chunk = prefill_compute_chunk();
    if (chunk != 32 && chunk != 64 && chunk != 128) return 2;
    KvCache second;
    std::string error;
    if (!kv_cache_init_swa(second, 42, 512, 64, s.max_context, kKvQ4, s.cache->is_ring, 512, error, false, 65536) ||
        !second.resident_streaming || second.resident_cells != 65536 || second.is_ring != s.cache->is_ring ||
        second.max_tokens != s.max_context || kv_format(second) != kKvQ4) return 2;
    GsqSlot slots[2];
    slots[0].kv = s.cache;
    slots[1].kv = &second;
    for (int b : {1, 0}) if (!gsq_bind_slot(*s.fo->dense, *s.g, b, *slots[b].kv, true)) return 2;
    // Never replaces external rental, fault, RAM, thermal and VRAM checks.
    const auto headroom = [] {
        bool ok = true;
        for (int dev : {1, 2, 3, 0}) {
            std::size_t avail = 0, total = 0;
            if (cudaSetDevice(dev) != cudaSuccess || cudaMemGetInfo(&avail, &total) != cudaSuccess ||
                avail < (std::size_t(4096) << 20)) ok = false;
        }
        return ok;
    };
    if (!headroom() || !gsq_prime(s, slots, chunk) || !headroom()) return 2;
    auto in = Lines::start();
    std::printf("INFO engine=0.1.97 hy41_interleaved=1 batch_slots=2 slot_read=1 batch_groups=1 "
                "expert_slots=20992 gsq_prime=1 gsq_chunk=%d\n", chunk);
    std::printf("READY %d stop\n", s.max_context);
    std::fflush(stdout);
    for (;;) {
        const bool idle = !slots[0].sampler && !slots[1].sampler;
        std::string line;
        bool got = idle ? in->next(line) : in->try_next(line);
        if (!got && (idle || in->eof())) return 0;
        // Handle at most a bounded number of control messages per quantum.
        for (int n = 0; got; got = (++n < 8 && in->try_next(line))) {
            if (line == "QUIT") return 0;
            if (line == "STOP" || line.empty()) continue; // no outstanding solo GEN/admission
            if (line == "BSTOP 0" || line == "BSTOP 1") {
                const int b = line.back() - '0';
                if (slots[b].task) slots[b].task->cancel.store(true);
                else if (slots[b].sampler) slots[b].finish(b, "cancel");
                continue;
            }
            const bool image = line.rfind("BGENI ", 0) == 0;
            const std::size_t pos = image ? 6 : 5;
            if ((!image && line.rfind("BGEN ", 0) != 0) || line.size() <= pos + 2 || line[pos + 1] != ' ' ||
                (line[pos] != '0' && line[pos] != '1')) {
                std::puts("ERR expected a two-slot admission"); std::fflush(stdout); continue;
            }
            const int b = line[pos] - '0';
            auto& q = slots[b];
            if (q.sampler) { std::puts("ERR slot busy"); std::fflush(stdout); continue; }
            const auto began = std::chrono::steady_clock::now();
            auto config = s.sampler;
            int limit = 0;
            bool keep = true, reuse = true, ignore = false;
            std::vector<int32_t> ids, prediction;
            const std::string gen = (image ? "GENI" : "GEN") + line.substr(pos + 1);
            if (!gsq_ids(gen, image, s.max_context, s.vocab) ||
                !parse_gen(gen, limit, config, keep, reuse, ignore, ids, prediction, error) ||
                !prediction.empty() || limit < 1 || limit >= s.max_context || ids.empty() ||
                ids.size() > std::size_t(s.max_context - limit) ||
                std::any_of(ids.begin(), ids.end(), [&](int32_t t){ return t < 0 || t >= s.vocab; })) {
                std::puts("ERR bad input or context overflow"); std::fflush(stdout); continue;
            }
            if (image) {
                const auto last = gen.rfind(' ');
                const auto before = gen.rfind(' ', last - 1);
                if (before == std::string::npos || before <= 4) return 2;
                q.task = gsq_image_task(s.vision_shard, gen.substr(before + 1, last - before - 1), ids);
                if (!q.task) { std::puts("ERR image rejected"); std::fflush(stdout); continue; }
                // The task owns validated pixels, not an ephemeral path or mutable slot state.
                // Only CPU projection may run off the original CUDA thread.
                try {
                    q.encoding = std::async(std::launch::async, &GsqImageTask::compute, q.task.get());
                } catch (...) { return 3; }
            }
            // SWA cannot rewind an arbitrary divergence. Reuse only an entire
            // committed text prefix in its own slot, never a partial prefix or image.
            const bool resume = reuse && !image && !q.history.empty() && q.history.size() == std::size_t(q.kv->len) &&
                q.history.size() < ids.size() && std::equal(q.history.begin(), q.history.end(), ids.begin());
            if (!gsq_bind_slot(*s.fo->dense, *s.g, b, *q.kv, !resume)) return 3;
            if (ignore) config.excluded_token = s.g->eos_token_id;
            q.history = std::move(ids);
            q.limit = limit;
            q.count = 0;
            q.keep_text = keep && reuse && !image;
            q.cold = !reuse && !resume && q.kv->len == 0;
            q.ignore_eos = ignore && config.excluded_token == s.g->eos_token_id;
            q.greedy921 = config.temperature == 0 && config.seed == 921;
            q.gap = 0;
            q.overlap = 0;
            q.prompt = static_cast<int>(q.history.size());
            q.sampler = std::make_unique<Sampler>(config);
            q.start = began;
            // Release the admission lock immediately. All tokens (including the
            // first) and prompt time are returned on the slot's own output queue.
            if (resume) std::printf("RESUME %d\n", q.kv->len);
            std::printf("DONE 0 %d 0 0 length 0 0 %d\nBADM %d 1\n", q.prompt, q.kv->len, b);
            std::fflush(stdout);
        }
        bool advanced = false;
        for (int b : {0, 1}) {
            auto& q = slots[b];
            if (!q.sampler) continue;
            if (q.encoding.valid()) {
                if (q.encoding.wait_for(std::chrono::seconds(0)) != std::future_status::ready) continue;
                try {
                    if (!q.encoding.get()) return 3; // accepted image: never fall back to text
                    if (q.task->cancel.load()) { q.finish(b, "cancel"); continue; }
                    if (cudaSetDevice(0) != cudaSuccess) return 3;
                    q.picture = q.task->upload();
                    q.task.reset();
                    if (!q.picture) return 3;
                } catch (...) { return 3; }
            }
            advanced = true;
            if (!gsq_bind_slot(*s.fo->dense, *s.g, b, *q.kv, false)) return 3;
            const int at = q.kv->len;
            const int end = std::min(at + chunk, static_cast<int>(q.history.size()));
            if (at < 0 || end <= at || end > s.max_context) return 3;
            const bool emit = end == static_cast<int>(q.history.size());
            const std::vector<int32_t> input(q.history.begin() + at, q.history.begin() + end);
            std::vector<float> logits;
            auto opt = *s.fo;
            opt.cache = q.kv;
            opt.picture = q.picture.get();
            opt.history = &q.history;
            opt.rope_delta = 0;
            opt.want_logits = emit;
            opt.logits_last_only = true;
            opt.device_logits_out = nullptr;
            if (!forward_prefill(*s.gguf, *s.g, *s.pack, input, logits, error, opt) || q.kv->len != end) return 3;
            if (!emit) continue;
            if (logits.size() != std::size_t(s.vocab)) return 3;
            const auto id = q.sampler->pick(logits.data(), s.vocab, q.history);
            if (id < 0 || id >= s.vocab) { q.finish(b, "nonfinite"); return 3; }
            const auto now = std::chrono::steady_clock::now();
            if (!q.count) q.decode = now;
            else {
                q.gap = std::max(q.gap, std::chrono::duration<double, std::milli>(now - q.previous).count());
                if (slots[1-b].sampler && slots[1-b].count > 0) ++q.overlap;
            }
            q.previous = now;
            ++q.count;
            q.history.push_back(static_cast<int32_t>(id));
            std::printf("BT %d %d\n", b, static_cast<int>(id));
            std::fflush(stdout);
            const bool stop = !q.ignore_eos && std::find(s.stop_tokens.begin(), s.stop_tokens.end(), id) != s.stop_tokens.end();
            if (stop || q.count == q.limit) q.finish(b, stop ? "stop" : "length");
        }
        if (!advanced && (slots[0].encoding.valid() || slots[1].encoding.valid()))
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}
