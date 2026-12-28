"""CPU-only numerical test of both actual GGML graph fragments from the pinned patch."""
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
WORK = Path('/home/user/.local/share/localllm-hy41-20261228')
PATCH = ROOT / 'scripts/hy41-pool.patch'

# Repeated and out-of-order IDs, nonuniform position bias, full channels and
# non-aligned tails. Compare every float, not a reduction or just the shapes.
SOURCE = r'''
#include "ggml.h"
#include "ggml-cpu.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

struct input { ggml_tensor * pool_idxs; };
struct weights { ggml_tensor * indexer_kpool_ape; };
constexpr int64_t n_idx = 128, kpool = 4;
@FUNCTIONS@
int main() {
    constexpr int n_rows = 2048;
    for (int64_t n : {129, 32768, 32769, 65539}) {
        ggml_context * ctx = ggml_init({size_t(4) << 30, nullptr, false});
        ggml_tensor * k = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, n_idx*2, n_rows);
        std::vector<float> vals(n_rows*n_idx*2);
        for (size_t i = 0; i < vals.size(); ++i) vals[i] = 2*std::sin(0.012*i);
        ggml_quantize_chunk(k->type, vals.data(), k->data, 0, n_rows, n_idx*2, nullptr);
        input in{ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kpool, n)};
        for (int i = 0; i < n*kpool; ++i) ((int *) in.pool_idxs->data)[i] = int((i*157LL + i/23) % n_rows);
        weights layer{ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_idx, kpool)};
        for (int i = 0; i < n_idx*kpool; ++i) ((float *) layer.indexer_kpool_ape->data)[i] = std::cos(0.3*i);
        auto * a = original(ctx, k, &in, layer, n);
        auto * b = tiled(ctx, k, &in, layer, n);
        auto * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, a);
        ggml_build_forward_expand(graph, b);
        if (ggml_graph_compute_with_ctx(ctx, graph, 3) != GGML_STATUS_SUCCESS ||
            !ggml_are_same_shape(a, b) || std::memcmp(a->data, b->data, ggml_nbytes(a))) return 1;
        for (int i = 0; i < n*n_idx; ++i) if (!std::isfinite(((float *) a->data)[i])) return 2;
        std::printf("%lld pools: identical\n", (long long)n);
        ggml_free(ctx);
    }
}
'''


def main():
    if os.geteuid() != 1000:
        raise SystemExit('Run as the inference operator')
    patch = PATCH.read_bytes()
    if hashlib.sha256(patch).hexdigest() != '475ac99f85665bbe9125379f6f693b1b1c0c2536835f71209ec14d7483574156':
        raise ValueError('Unexpected graph patch')
    lines = patch.decode().split('@@\n')[-1].splitlines()
    funcs = []
    for prefix, name in (('-', 'original'), ('+', 'tiled')):
        body = '\n'.join(s[1:] for s in lines if s.startswith(prefix) and not s.startswith(prefix * 3))
        funcs.append(f'ggml_tensor * {name}(ggml_context * ctx0, ggml_tensor * k_lid, input * inp_pool, '
                     'weights layer, int64_t n_pool) {\n' + body + '\n    return pooled;\n}')
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        exe = Path(tmp) / 'parity'
        env = dict(PATH='/usr/bin:/bin', LD_LIBRARY_PATH=str(WORK / 'build/bin'), CUDA_VISIBLE_DEVICES='')
        subprocess.run(['g++', '-O2', '-std=c++17', '-Illama.cpp/ggml/include', '-x', 'c++', '-', '-o', exe,
                        '-Lbuild/bin', '-lggml-cpu', '-lggml-base'], text=True, cwd=WORK, env=env,
                       input=SOURCE.replace('@FUNCTIONS@', '\n'.join(funcs)), check=True, timeout=60)
        subprocess.run([exe], env=env, check=True, timeout=120)


if __name__ == '__main__':
    main()
