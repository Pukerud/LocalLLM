// Included by gsq_dual.inc. Only the scheduler uses this buffer, never a
// projection worker. No borrowed device pointer survives a scheduler step.
struct GsqRow {
    void* host = nullptr;
    std::size_t bytes = 0;
    std::vector<int32_t> input;
    GsqRow() = default;
    GsqRow(const GsqRow&) = delete;
    GsqRow& operator=(const GsqRow&) = delete;
    ~GsqRow() { if (host) cudaFreeHost(host); }

    bool init(int vocab, int chunk) {
        if (host || vocab != 120832 || chunk < 1 || chunk > 128) return false;
        input.reserve(chunk);
        bytes = std::size_t(vocab) * sizeof(float);
        return cudaHostAlloc(&host, bytes, cudaHostAllocDefault) == cudaSuccess && host;
    }

    const float* data() const { return static_cast<const float*>(host); }

    template<class Options>
    bool forward(const ServeState& s, Options& opt, std::string& error, bool prime = false) {
        // forward_prefill returns one synchronized device row, valid until the
        // next forward. Use cacheable pinned memory: the CPU reads every logit.
        const float* device = nullptr;
        std::vector<float> unused;
        opt.device_logits_out = opt.want_logits ? &device : nullptr;
        const bool ok = forward_prefill(*s.gguf, *s.g, *s.pack, input, unused, error, opt);
        opt.device_logits_out = nullptr;
        if (!ok || !unused.empty()) return false;
        if (!opt.want_logits) return !prime;
        if (!device || !host || !opt.logits_last_only ||
            cudaMemcpy(host, device, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        if (prime) {
            // Compare with ordinary pageable readback before READY. Check
            // unrestricted selection on the actual primer logits, not a top-k.
            std::vector<float> control(s.vocab);
            if (cudaMemcpy(control.data(), device, bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
                std::memcmp(host, control.data(), bytes)) return false;
            SamplerConfig cfg{};
            cfg.temperature = .9f;
            cfg.seed = 921;
            Sampler original(cfg), fast(cfg);
            const auto id = original.pick(control.data(), s.vocab, *opt.history);
            if (id < 0 || id != fast.pick_draw(data(), s.vocab, *opt.history)) return false;
        }
        return true;
    }
};
