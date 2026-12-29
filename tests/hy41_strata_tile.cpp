// Compare the complete cpu_linear functions on synthetic weights and real dimensions.
// The Python driver compiles this once for each source tree. No real GGUF payload.
#include "vision_cpu.cpp"
#include <random>

using namespace strata::hy4_flash;
int main() {
    if (getuid() != 1000 || geteuid() != 1000 || !getenv("CUDA_VISIBLE_DEVICES") ||
        *getenv("CUDA_VISIBLE_DEVICES") || !getenv("NVIDIA_VISIBLE_DEVICES") ||
        std::string(getenv("NVIDIA_VISIBLE_DEVICES")) != "void" || !vision_cpu_has_f16c()) return 1;
    struct stat st{};
    if (lstat("synthetic.gguf", &st) || st.st_blocks > 64 || st.st_uid != getuid() ||
        !S_ISREG(st.st_mode) || st.st_nlink != 1 || (st.st_mode & 077) || st.st_size != 784523840) return 2;
    CpuWeights weights("synthetic.gguf");
    std::mt19937 rng(157);
    const auto generate = [&]() { return (int(rng() % 2001u) - 1000) * (1.f / 4096); };
    std::atomic<bool> stop{false};
    for (const std::string layer : {"v.blk.0.attn_q", "v.blk.0.ffn_up", "v.blk.0.ffn_down", "mm.2"}) {
        const auto m = weights.mat(layer+".weight");
        const int k = m.in_dim, n = m.out_dim;
        const size_t elements = size_t(k)*n;
        const auto type = m.type;
        std::vector<float> input(k*96), bias(n), data, result(n*96);
        std::vector<uint16_t> halves;
        std::vector<uint8_t> bytes;
        std::generate(input.begin(), input.end(), generate);
        std::generate(bias.begin(), bias.end(), generate);
        const uint8_t* ptr = nullptr;
        if (type == 8 && k%32 == 0) {
            bytes.resize((elements/32)*34);
            for (size_t i = 0; i < bytes.size(); i += 34) {
                const uint16_t scale = i%19 ? uint16_t(0x1000 + rng()%2048) : uint16_t(1);
                std::memcpy(&bytes[i], &scale, 2);
                for (int j = 2; j < 34; ++j) bytes[i+j] = uint8_t(rng());
            }
            ptr = bytes.data();
        } else if (type == 1) {
            halves.resize(elements);
            for (auto& h : halves) h = _cvtss_sh(generate(), 0);
            ptr = reinterpret_cast<const uint8_t*>(halves.data());
        } else if (type == 0) {
            data.resize(elements);
            std::generate(data.begin(), data.end(), generate);
            ptr = reinterpret_cast<const uint8_t*>(data.data());
        } else return 3;
        weights.matrices.at(layer+".weight").data = ptr;
        weights.vectors.at(layer+".bias") = bias.data();
        const auto act = n == 4304 ? CpuAct::GeluTanh : (type == 0 ? CpuAct::GeluErf : CpuAct::Linear);
        for (int rows : {8, 23, 96}) {
            std::generate(result.begin(), result.end(), generate);
            const bool residual = (type == 1 || n == 1152);
            const auto run = [&] { cpu_linear(weights, layer, input.data(), result.data(), rows, k, n,
                                             act, residual, CpuTeam{5, &stop}); };
            run();
            if (!std::all_of(result.begin(), result.begin()+rows*n, [](float v){return std::isfinite(v);}) ||
                std::fwrite(result.data(), sizeof(float), rows*n, stdout) != size_t(rows*n)) return 4;
            if (rows != 96) continue;
            for (int repeat = 0; repeat < 7; ++repeat) {
                const auto start = std::chrono::steady_clock::now();
                run();
                std::fprintf(stderr, "%u %d %d %.5f\n", type, k, n,
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-start).count());
            }
        }
    }
}
