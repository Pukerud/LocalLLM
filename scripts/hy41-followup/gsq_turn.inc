// Experimental GSQ turn prefix, included only in private copies of the tuned scheduler.
// The previous prompt can be intact even when the template drops hidden reasoning.
// Never splice generated text back into a request. The original slot's own sparse
// prefix and complete indexer groups are append-only. Only the 30 SWA rings wrap.
class GsqTurn {
    static constexpr int tile = 32, window = 512, cap = window + tile, rings = 30;
    static constexpr std::size_t lat = 288, pe = 128;
    static constexpr std::size_t bytes = rings * cap * (lat + pe + sizeof(int32_t));
    KvCache* owner = nullptr;
    IndexerCache* index = nullptr;
    unsigned char* bank = nullptr;
    int prompt_end = 0;

    static bool valid(const KvCache& kv, const IndexerCache& idx) {
        int device = -1;
        return cudaGetDevice(&device) == cudaSuccess && device == 0 &&
            kv.n_blocks == 42 && kv.kv_lora == 512 && kv.n_rot == 64 && kv_format(kv) == kKvQ4 &&
            kv.resident_streaming && kv.resident_cells == 65536 && !kv.elastic && kv.max_tokens == 1048576 &&
            kv.swa_window == window && kv.rb_base == -1 && kv.rb_count == 0 && !kv.sm120_planar_q8 &&
            kv.is_ring.size() == 42 && kv.kv_cmpr.size() == 42 && kv.k_pe.size() == 42 &&
            kv.ring_kv_pos.size() == 42 && kv.block_cap.size() == 42 &&
            std::count(kv.is_ring.begin(), kv.is_ring.end(), 1) == rings &&
            kv_cache_lat_row_bytes(512, kKvQ4, 64) == lat && kv_cache_pe_row_bytes(64, kKvQ4) == pe &&
            idx.n_layers == 12 && idx.key_dim == 128 && idx.max_pool == 262145 && idx.kpool == 4 &&
            idx.counters && !idx.legacy_hmma_enabled && idx.valid_pos == kv.len && idx.ids.size() == 42 &&
            idx.n_pool == kv.len / 4 && idx.carry == kv.len % 4;
    }

    bool transfer(bool restore) {
        // Bounded, device-local copies only. Never cache host strings, files,
        // image embeddings, sparse rows or another slot's indexer.
        if (!bank || !valid(*owner, *index) || cudaDeviceSynchronize() != cudaSuccess) return false;
        std::size_t at = 0;
        const auto move = [&](void* p, std::size_t n) {
            if (!p || n > bytes - at) return false;
            void* q = bank + at;
            at += n;
            return cudaMemcpyAsync(restore ? p : q, restore ? q : p, n, cudaMemcpyDeviceToDevice, 0) == cudaSuccess;
        };
        for (int b = 0; b < 42; ++b) if (owner->block_is_ring(b)) {
            if (owner->capacity_of(b) != cap || !move(owner->kv_cmpr[b], cap * lat) ||
                !move(owner->k_pe[b], cap * pe) || !move(owner->ring_kv_pos[b], cap * sizeof(int32_t))) return false;
        }
        return at == bytes && cudaStreamSynchronize(0) == cudaSuccess;
    }

public:
    GsqTurn() = default;
    GsqTurn(const GsqTurn&) = delete;
    GsqTurn& operator=(const GsqTurn&) = delete;
    ~GsqTurn() { if (bank) cudaFree(bank); }

    bool init(KvCache& kv, IndexerCache* idx) {
        if (owner || !idx || kv.len || !valid(kv, *idx)) return false;
        int layer = 0;
        for (int b = 0; b < 42; ++b) {
            if (kv.block_is_ring(b)) {
                if (kv.is_ring[b] != 1 || idx->ids[b] != -1 || kv.capacity_of(b) != cap ||
                    !kv.kv_cmpr[b] || !kv.k_pe[b] || !kv.ring_kv_pos[b]) return false;
            } else if (idx->ids[b] != layer++) return false;
        }
        owner = &kv;
        index = idx;
        return cudaMalloc(reinterpret_cast<void**>(&bank), bytes) == cudaSuccess && bank;
    }

    void clear() { prompt_end = 0; }

    bool save(KvCache& kv, IndexerCache* idx) {
        if (prompt_end || owner != &kv || index != idx) return false;
        if (kv.len <= 2048 || kv.len >= kv.resident_cells) return true;
        if (!transfer(false)) return false;
        prompt_end = kv.len;
        return true;
    }

    bool matches(const KvCache& kv, const std::vector<int32_t>& held, const std::vector<int32_t>& next) const {
        // Prove the entire previous prompt, including the portion we will replay.
        return prompt_end > 0 && owner == &kv && kv.len <= kv.resident_cells && held.size() == std::size_t(kv.len) &&
            std::size_t(prompt_end) <= held.size() && std::size_t(prompt_end) < next.size() &&
            next.size() <= std::size_t(kv.resident_cells) && std::equal(held.begin(), held.begin() + prompt_end, next.begin());
    }

    bool restore(KvCache& kv, IndexerCache* idx) {
        // A full 32-row tile may follow the retained prefix in the saved
        // rings. Their extra 32 cells still cover the entire 512-row window.
        // Restart on a complete group of four, with no stale indexer carry.
        const int position = ((prompt_end - 1) / tile) * tile;
        if (owner != &kv || index != idx || position < 2048 || prompt_end > kv.len || kv.len > kv.resident_cells ||
            !transfer(true) || !kv_cache_swa_truncate(kv, position, nullptr) ||
            cudaStreamSynchronize(0) != cudaSuccess || !indexer_cache_rewind(*idx, position)) return false;
        idx->verify_base = -1;
        idx->verify_tokens = 0;
        kv.len = position;
        return valid(kv, *idx) && !idx->carry;
    }
};
