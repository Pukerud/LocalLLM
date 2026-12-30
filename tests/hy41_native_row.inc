// CPU fixture only. Model an output buffer borrowed until the next forward.
// Link the actual candidate sampler objects; only this TU can inspect state_.
#include "strata/hy4flash_gguf/sampler.hpp"
#include <limits>
using strata::hy4_flash::SamplerConfig;
using Actual = strata::hy4_flash::Sampler;
constexpr int vocab = 120832, cudaHostAllocDefault = 0, cudaMemcpyDeviceToHost = 2;
static std::vector<float> device;
static void* pinned;
static bool pending, picture_row;
static int copies, draws, allocations;
static const auto owner = std::this_thread::get_id();
static void check(bool ok) { if (!ok || owner != std::this_thread::get_id()) std::abort(); }

int cudaHostAlloc(void** ptr, std::size_t bytes, int flags) {
    check(!pinned && !allocations && bytes == vocab*sizeof(float) && flags == cudaHostAllocDefault);
    if (std::getenv("FAIL_ALLOC")) return 1;
    ++allocations;
    pinned = *ptr = std::malloc(bytes);
    return !pinned;
}
int cudaFreeHost(void* ptr) {
    check(ptr && ptr == pinned);
    std::free(ptr);
    pinned = nullptr;
    return 0;
}
int cudaMemcpy(void* dst, const void* src, std::size_t bytes, int direction) {
    check(direction == cudaMemcpyDeviceToHost && src == device.data() && device.size() == vocab &&
          bytes == vocab*sizeof(float) && pending == (dst == pinned));
    if (dst == pinned) {
        pending = false;
        ++copies;
        if (copies == 10 && std::getenv("FAIL_COPY")) return 1;
    } else check(copies <= 8); // second, pageable read only for each primer step
    std::memcpy(dst, src, bytes);
    if (std::getenv("CORRUPT_COPY") && dst == pinned) static_cast<float*>(dst)[vocab-1] += 1.f;
    return 0;
}

struct Sampler : Actual {
    Actual reference;
    explicit Sampler(SamplerConfig cfg) : Actual(cfg), reference([&]{ cfg.seed = seed(); return cfg; }()) {
        if (std::getenv("MOCK_SCRIPT") && cfg.temperature > 0 && cfg.excluded_token == 120025)
            check(cfg.temperature == .9f && !cfg.top_k && cfg.top_p == 1.f && cfg.seed == 921);
    }
    std::int64_t pick_draw(const float* scores, std::int64_t n, const std::vector<int32_t>& history) {
        check(!pending && scores == pinned && copies == ++draws && n == vocab);
        if (picture_row && std::getenv("MOCK_SCRIPT"))
            check(cfg_.temperature == 0 && cfg_.seed == 921 && cfg_.excluded_token == -1);
        auto id = Actual::pick_draw(scores, n, history);
        const auto control = reference.pick(device.data(), n, history);
        check(id == control && state_ == reference.state_);
        if (copies > 8 && std::getenv("DENSE_ROWS")) {
            check(cfg_.temperature == .9f && cfg_.top_k == 0 && cfg_.top_p == 1.f && cfg_.repeat_penalty == 1.f);
            std::fprintf(stderr, "MATCH %d\n", cfg_.excluded_token);
        }
        return id;
    }
};
