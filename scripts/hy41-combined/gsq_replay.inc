// A qualification gate, not a shortcut through the 2049-token admission limit.
// Compare two real, independently populated slots before advertising READY.
static bool gsq_replay_probe(const ServeState& s, GsqSlot* slots) {
    std::vector<int32_t> seq[2];
    std::vector<float> reference[2];
    auto& dense = *s.fo->dense;
    const auto run = [&](int b, int end, std::vector<float>* out) {
        auto& kv = *slots[b].kv;
        if (!gsq_bind_slot(dense, *s.g, b, kv, false) || end <= kv.len || end - kv.len > 32 ||
            end > int(seq[b].size())) return false;
        auto opt = *s.fo;
        opt.cache = &kv;
        opt.history = &seq[b];
        opt.want_logits = out != nullptr;
        opt.logits_last_only = true;
        opt.device_logits_out = nullptr;
        std::string error;
        std::vector<float> scores;
        const std::vector<int32_t> input(seq[b].begin() + kv.len, seq[b].begin() + end);
        if (!forward_prefill(*s.gguf, *s.g, *s.pack, input, scores, error, opt) || kv.len != end) return false;
        if (out) {
            if (scores.size() != std::size_t(s.vocab)) return false;
            for (float x : scores) if (!std::isfinite(x)) return false;
            *out = std::move(scores);
        }
        return true;
    };
    for (int b : {0, 1}) {
        // A one-token and a full-tile tail; this also checks incomplete pooling.
        const int end = b ? 2080 : 2049;
        auto& q = slots[b];
        for (int i = 0; i < end; ++i) seq[b].push_back(211 + b * 319 + (i * 17) % 307);
        for (int i = 32; i <= 2048; i += 32) if (!run(b, i, nullptr)) return false;
        if (!run(b, end, &reference[b]) || !q.turn.save(*q.kv, forward_indexer(dense))) return false;
        // Advance past the spare 32 rows, corrupting the predecessors needed by
        // the replay if an implementation merely rewound the position counters.
        seq[b].resize(end + 64, 117 + b);
        if (!run(b, end + 32, nullptr) || !run(b, end + 64, nullptr)) return false;
    }
    if (reference[0] == reference[1]) return false;
    for (int b : {0, 1}) {
        auto& q = slots[b];
        const int end = b ? 2080 : 2049;
        auto next = seq[b];
        next.resize(end + 1);
        next.back() = 923 + b;
        if (!gsq_bind_slot(dense, *s.g, b, *q.kv, false) || !q.turn.matches(*q.kv, seq[b], next) ||
            !q.turn.restore(*q.kv, forward_indexer(dense)) || q.kv->len != 2048) return false;
        q.turn.clear();
        seq[b].resize(end);
        std::vector<float> replay;
        if (!run(b, end, &replay) || std::memcmp(reference[b].data(), replay.data(), replay.size() * sizeof(float)))
            return false;
    }
    for (int b : {1, 0}) if (!gsq_bind_slot(dense, *s.g, b, *slots[b].kv, true)) return false;
    return true;
}
