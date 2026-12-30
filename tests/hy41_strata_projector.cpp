// GPU-hidden CPU fixture only. Never pass the real projector. The Python driver
// creates a private fresh sparse copy of the directory and no serving weights.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/hy4flash_gguf/vision.hpp"
#include <atomic>
#include <chrono>
#include <fstream>
#include <future>
#include <thread>

using namespace strata::hy4_flash;
using Rows = std::vector<float>;
static void check(bool ok) { if (!ok) throw std::runtime_error("projector fixture failed"); }

// Insert nonzero synthetic lanes. Unwritten blocks are file holes. Exercise the
// original directory's different matrix types, without any learned parameters.
static void init() {
    struct stat st{};
    check(!lstat("synthetic.gguf", &st) && S_ISREG(st.st_mode) && st.st_nlink == 1 && st.st_uid == 1000 &&
          st.st_blocks <= 64 && !(st.st_mode & 077));
    strata::GgufFile f("synthetic.gguf");
    std::fstream dest("synthetic.gguf", std::ios::binary | std::ios::in | std::ios::out);
    check(f.file_size() == 784523840 && f.data_start() < 32768 && f.count_type("Q8_0") > 0);
    auto put = [&](uint64_t offset, auto value) {
        check(offset + sizeof(value) <= f.file_size());
        dest.seekp(offset);
        check(bool(dest.write(reinterpret_cast<const char*>(&value), sizeof(value))));
    };
    for (const auto& t : f.tensors()) {
        const auto base = f.data_start() + t.offset;
        if (t.shape.size() == 1) {
            check(t.type == 0);
            if (t.name.find(".bias") == std::string::npos)
                for (unsigned j = 0; j < 32; ++j) put(base + 4*j, 1.f);
            continue;
        }
        const auto width = t.elements() / t.shape.back();
        check(width >= 32 && t.shape.back() >= 32);
        for (unsigned r = 0; r < 32; ++r) {
            const unsigned i = (r * 7 + 3) % 32;
            if (t.type == 8) {
                check(width % 32 == 0);
                const auto row = base + r*(width/32)*34;
                put(row, uint16_t(0x2400));  // 2^-6
                put(row + 2 + i, int8_t(r%3 ? 1 : -1));
            } else if (t.type == 0) put(base + 4*(r*width + i), r%3 ? .125f : -.125f);
            else {
                check(t.type == 1 || t.type == 30);
                put(base + 2*(r*width + i), uint16_t((t.type == 1 ? 0x3000 : 0x3e00) | (r%3 ? 0 : 0x8000)));
            }
        }
    }
}

static Rows project(int id, const std::atomic<bool>* stop = nullptr) {
#if defined(GSQ_LABEL_SHAPE) || defined(GSQ_LABEL_RGB)
    // Actual post-resize CPU input from the printed-label fixture. The
    // generated pixels and weights remain synthetic: no learned OCR here.
    const int w = 448, h = 320;
#elif defined(GSQ_WIDE)
    const int w = id ? 160 : 128, h = 128;
#else
    const int w = id ? 96 : 64, h = 64;
#endif
    std::vector<unsigned char> rgb(w*h*3);
#ifdef GSQ_LABEL_RGB
    std::ifstream file(id ? "second.rgb" : "first.rgb", std::ios::binary);
    check(file.read(reinterpret_cast<char*>(rgb.data()), rgb.size()) && file.peek() == EOF);
#else
    for (size_t i=0; i<rgb.size(); ++i) rgb[i] = (i*13 + id*97 + 42) % 251;
#endif
    std::vector<CpuPictureInput> images{{w, h, rgb.data()}};
    std::string error;
    Rows rows;
#ifdef ASYNC_GSQ
    check(encode_pictures_cpu("synthetic.gguf", images, rows, error, stop));
    if (stop && stop->load()) { check(rows.empty()); return {}; }
#else
    check(!stop && encode_pictures_cpu("synthetic.gguf", images, rows, error));
#endif
    check(rows.size() == size_t(images[0].rows())*3072);
    check(std::all_of(rows.begin(), rows.end(), [](float v){return std::isfinite(v); }));
    check(std::any_of(rows.begin(), rows.begin()+3072, [](float v){return v != 0.f; }));
    return rows;
}

int main() {
    check(getuid() == 1000 && geteuid() == 1000 && getenv("CUDA_VISIBLE_DEVICES") &&
          !*getenv("CUDA_VISIBLE_DEVICES") && getenv("NVIDIA_VISIBLE_DEVICES") &&
          std::string(getenv("NVIDIA_VISIBLE_DEVICES")) == "void");
#ifdef GSQ_SEED_ONLY
    init();
    return 0;
#endif
#if defined(GSQ_LABEL_RGB) && defined(GSQ_SERIAL)
    init();
    std::atomic<bool> keep{false};
    auto x = project(0, &keep), y = project(1, &keep);
#elif defined(ASYNC_GSQ)
    std::atomic<bool> keep{false}, cancel{false};
    auto a = std::async(std::launch::async, project, 0, &keep);
    auto b = std::async(std::launch::async, project, 1, &keep);
    auto x = a.get(), y = b.get();
    auto z = std::async(std::launch::async, project, 1, &cancel);
    check(z.wait_for(std::chrono::milliseconds(15)) == std::future_status::timeout);
    cancel.store(true);
    check(z.wait_for(std::chrono::seconds(3)) == std::future_status::ready && z.get().empty());
#else
    init();
    auto x = project(0), y = project(1);
#endif
#ifdef GSQ_LABEL_RGB
    // Both top left patches can be white. Check the rows containing the print.
    check(!std::equal(x.begin() + 7*15*3072, x.end(), y.begin() + 7*15*3072));
#else
    check(!std::equal(x.begin(), x.begin()+3072, y.begin()));
#endif
    for (auto* r : {&x, &y}) check(std::fwrite(r->data(), sizeof(float), r->size(), stdout) == r->size());
}
