// CPU substitutes for the CUDA copy and cache interfaces used by gsq_turn.inc.
// The scheduler, admission parser, checkpoint and Python routing are not mocked.
// Data are synthetic tags, not KV quantization, attention or indexer kernels.
constexpr int cudaMemcpyDeviceToDevice = 1;
int cudaGetDevice(int* p) { *p = 0; return 0; }
int cudaDeviceSynchronize() { return 0; }
int cudaStreamSynchronize(int) { return 0; }
int cudaMalloc(void** p, std::size_t n) {
    if (n != 6854400 || std::getenv("TURN_NO_BANK")) return 1;
    *p = std::malloc(n);
    return !*p;
}
void cudaFree(void* p) { std::free(p); }
int cudaMemcpyAsync(void* dest, const void* src, std::size_t n, int kind, int stream) {
    if (kind != cudaMemcpyDeviceToDevice || stream || std::getenv("TURN_COPY_ERROR")) return 1;
    std::memcpy(dest, src, n);
    return 0;
}
int kv_cache_lat_row_bytes(int, int, int) { return 288; }
int kv_cache_pe_row_bytes(int, int) { return 128; }

struct KvCache {
    int max_tokens = 1048576, n_blocks = 42, resident_cells = 65536, len = 0;
    int swa_window = 512, kv_lora = 512, n_rot = 64, rb_base = -1, rb_count = 0;
    bool resident_streaming = true, sm120_planar_q8 = false, elastic = false;
    std::vector<int32_t> committed, scripted;
    std::size_t emitted = 0;
    std::vector<uint8_t> is_ring, bytes;
    std::vector<int32_t> positions, block_cap;
    std::vector<void*> kv_cmpr, k_pe;
    std::vector<int32_t*> ring_kv_pos;
    static constexpr int cap = 544, invalid = 0x3fffffff;
    int slot = -1;

    KvCache() : bytes(30 * cap * 416), positions(30 * cap, invalid) {
        int ring = 0;
        for (int b = 0; b < 42; ++b) {
            const bool sliding = (b % 7) < 5;
            is_ring.push_back(sliding);
            block_cap.push_back(sliding ? cap : max_tokens);
            uint8_t* row = sliding ? bytes.data() + ring * cap * 416 : nullptr;
            kv_cmpr.push_back(row);
            k_pe.push_back(sliding ? row + cap * 288 : nullptr);
            ring_kv_pos.push_back(sliding ? positions.data() + ring++ * cap : nullptr);
        }
        if (std::getenv("TURN_BAD_RING")) --block_cap[0];
    }
    bool block_is_ring(int b) const { return is_ring.at(b); }
    int capacity_of(int b) const { return block_cap.at(b); }

    // Stamp every byte deterministically. Include slot, block, absolute
    // position, token and plane so stale wraps and wrong-slot copies differ.
    void rows(int start, int end, bool verify) {
        for (int b = 0; b < n_blocks; ++b) if (block_is_ring(b)) {
            for (int pos = start; pos < end; ++pos) {
                const int i = pos % cap;
                auto& actual = ring_kv_pos[b][i];
                const uint32_t tag = (slot << 30) ^ (b << 22) ^ (pos * 65537u) ^ committed.at(pos);
                if (verify && actual != pos) std::abort();
                actual = pos;
                for (int width : {288, 128}) {
                    auto* p = static_cast<uint8_t*>(width == 288 ? kv_cmpr[b] : k_pe[b]) + i * width;
                    uint8_t expected[288];
                    std::memset(expected, (tag >> 16) ^ width, width);
                    std::memcpy(expected, &tag, sizeof(tag));
                    if (verify && std::memcmp(p, expected, width)) std::abort();
                    if (!verify) std::memcpy(p, expected, width);
                }
            }
        }
    }
};

struct IndexerCache {
    int n_layers = 12, key_dim = 128, max_pool = 262145, kpool = 4;
    int n_pool = 0, carry = 0, valid_pos = 0, verify_base = -1, verify_tokens = 0;
    bool counters = true, legacy_hmma_enabled = false;
    std::vector<int32_t> ids;
    int* cursor = nullptr;
    IndexerCache() {
        int layer = 0;
        for (int b = 0; b < 42; ++b) ids.push_back(b % 7 < 5 ? -1 : layer++);
        if (std::getenv("TURN_BAD_INDEX")) ids[0] = 0;
    }
    void advance(int n) {
        valid_pos = n;
        n_pool = n / 4;
        carry = n % 4;
    }
};

bool kv_cache_swa_truncate(KvCache& kv, int pos, void*) {
    if (std::getenv("TURN_TRUNCATE_ERROR") || pos < 2048 || pos >= kv.len || pos % 32) return false;
    kv.rows(pos - 512, pos, true);
    for (auto& n : kv.positions) if (n >= pos) n = KvCache::invalid;
    kv.committed.resize(pos);
    return true;
}

bool indexer_cache_rewind(IndexerCache& idx, int pos) {
    if (std::getenv("TURN_REWIND_ERROR") || pos % 4 || pos >= idx.valid_pos || *idx.cursor != idx.valid_pos) return false;
    *idx.cursor = pos;
    idx.advance(pos);
    return true;
}
