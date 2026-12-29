// Pinned GGML dequantizers + F16C, one dense target per invocation. No GGUF writes.
#include "ggml-quants.h"
#include <immintrin.h>
#include <unistd.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" void ggml_abort(const char *, int, const char *, ...) { std::abort(); }

static void require(bool ok) { if (!ok) std::exit(2); }
static void read_exact(void * p, size_t n) { require(std::fread(p, 1, n, stdin) == n); }
static float bf16(uint16_t bits) {
    const uint32_t u = uint32_t(bits) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    require(std::isfinite(f));
    return f;
}
static std::vector<float> weights(int n) {
    std::vector<uint16_t> data(n);
    std::vector<float> out(n);
    read_exact(data.data(), n*2);
    for (int i=0; i<n; ++i) out[i] = bf16(data[i]);
    return out;
}

template <class Block, class Dequant>
static void expand(std::vector<float>& out, int width, Dequant fn) {
    std::vector<Block> input(out.size()/width);
    read_exact(input.data(), input.size()*sizeof(Block));
    fn(input.data(), out.data(), out.size());
}

int main(int argc, char **argv) {
    const char * visible = std::getenv("CUDA_VISIBLE_DEVICES");
    require(argc==3 && getuid()==1000 && geteuid()==1000 && visible && !visible[0]);
    const int type=std::atoi(argv[1]), cols=std::atoi(argv[2]);
    constexpr int rows=3072, rank=64;
    require(cols==1536 || cols==8192 || cols==16384);
    // PEFT scaling is alpha/rank = 64/64. B is [3072,64], not an expert stack.
    const auto a=weights(rank*cols), b=weights(rows*rank);
    std::vector<float> base(rows*cols);
    switch (type) {
        case 30: base=weights(rows*cols); break;
        case 8: expand<block_q8_0>(base, 32, dequantize_row_q8_0); break;
        case 12: expand<block_q4_K>(base, 256, dequantize_row_q4_K); break;
        case 13: expand<block_q5_K>(base, 256, dequantize_row_q5_K); break;
        case 23: expand<block_iq4_xs>(base, 256, dequantize_row_iq4_xs); break;
        default: return 3;
    }
    require(std::fgetc(stdin)==EOF && !std::ferror(stdin));
    std::vector<uint16_t> result(rows*cols);
    double energy=0, error=0;
    int changes=0, invalid=0;
    #pragma omp parallel for num_threads(4) schedule(static) reduction(+:energy,error,changes,invalid)
    for (int r=0; r<rows; ++r) {
        std::vector<double> delta(cols,0.0);
        for (int k=0; k<rank; ++k) {
            const double factor=b[r*rank+k];
            const float * x=a.data()+k*cols;
            for (int j=0; j<cols; ++j) delta[j]+=factor*x[j];
        }
        for (int j=0; j<cols; ++j) {
            int i=r*cols+j;
            double exact=base[i]+delta[j];
            uint16_t half=_cvtss_sh(float(exact), _MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
            const float stored=_cvtsh_ss(half);
            invalid+=!std::isfinite(base[i]) || !std::isfinite(exact) || !std::isfinite(stored);
            changes+=half!=_cvtss_sh(base[i],_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
            energy+=delta[j]*delta[j];
            error+=(exact-stored)*(exact-stored);
            result[i]=half;
        }
    }
    require(!invalid && changes>0 && energy>0 && std::isfinite(energy) && std::isfinite(error));
    std::fprintf(stderr, "%d %.17g %.17g\n", changes, energy, error);
    require(std::fwrite(result.data(),2,result.size(),stdout)==result.size() && std::fflush(stdout)==0);
}
