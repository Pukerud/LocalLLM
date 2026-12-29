"""Offline Strata v0.2.45 source/GSQ header check. No CUDA, engine, model payloads or HTTP.

Run only on a separate CPU development host, not on the serving worker. Accepts
full GGUFs or their exact first 5,491,328 bytes. A pass means the observations
were reproduced, NOT that Strata can serve the model.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import struct
import subprocess
import tempfile


REV = '233fe3b3d56092434d36943ce7128b102cda3534'
HEADERS = {
    'd468724ee2f06f0d2ee09f2a0d084afb913d5a296d6b56263389613cbb633815': 'stock',
    '0616b481d47ac9739a93f25182d88b98dc10b7549a5b4149c4aaf79853d70fd7': 'gcsa_f16',
    '6ccec917055e5811fe8834e2ae27332e92e855f0c48a4a8f83c73f5d89233689': 'bf16_fixture',
}


def layout(path):
    with path.open('rb') as f:
        header = f.read(5491328)
    digest = hashlib.sha256(header).hexdigest()
    if digest not in HEADERS:
        raise ValueError('Unexpected GSQ header')
    # The exact pins above fix the directory order, count and shapes. Not a general GGUF reader.
    offset = header.index(struct.pack('<Q', 13) + b'output.weight')
    types = {}
    expert_bytes = 0
    for _ in range(1379):
        length, = struct.unpack_from('<Q', header, offset)
        name = header[offset + 8:offset + 8 + length].decode()
        offset += 8 + length
        rank, = struct.unpack_from('<I', header, offset)
        shape = struct.unpack_from('<' + 'Q' * rank, header, offset + 4)
        offset += 4 + 8 * rank
        kind, = struct.unpack_from('<I', header, offset)
        offset += 12  # type and relative data offset
        types[name] = kind
        if re.fullmatch(r'blk\.\d+\.ffn_(gate|up|down)_exps\.weight', name):
            # GGML bytes per 256 weights: Q2_K, Q3_K, Q4_K and IQ4_XS.
            expert_bytes += math.prod(shape) // 256 * {10: 84, 11: 110, 12: 144, 23: 136}[kind]
    targets = Counter(types[f'blk.{i}.{role}.weight'] for i in range(8, 40)
                      for role in ('attn_output', 'ffn_down_shexp', 'ffn_routed_up'))
    if len(types) != 1379 or sum(targets.values()) != 96 or expert_bytes != 61426630656:
        raise ValueError('Unexpected GSQ directory accounting')
    return HEADERS[digest], targets, expert_bytes


def predicates(repo):
    # Read committed sources, not the worktree. No CUDA headers or binary engine needed.
    def source(name, prefix='src'):
        return subprocess.check_output(
            ['git', '--no-replace-objects', '-C', repo, 'cat-file', 'blob',
             f'{REV}:engine/{prefix}/hy4flash_gguf/{name}'],
            env={**os.environ, 'GIT_NO_LAZY_FETCH': '1'}, text=True)

    def function(text, signature):
        start = text.index(signature)
        return text[start:text.index('\n}', start) + 2]

    mv = source('own/decode_mv.cu')
    mat = source('mat.cu')
    mh = source('mat.hpp', 'include/strata')
    own = source('own_decode.hpp', 'include/strata')
    kv = source('kv_cache.hpp', 'include/strata')
    # Only CPU predicates and accounting functions are compiled. mat_apply and the
    # three callers in attention.cu are reviewed separately, not simulated kernels.
    parts = ['#include <algorithm>\n#include <cstdlib>\n#include <cstdio>\n#include <cstdint>',
             'struct MatCtx { bool ok; };',
             *re.findall(r'constexpr int kType\w+\s*=\s*\d+;', own),
             re.search(r'constexpr int kGemmT = \d+;', mh)[0],
             function(mh, 'enum MatSite') + ';',
             function(mat, 'int gemm_t()'), function(mat, 'unsigned gemm_sites()'),
             function(mat, 'bool mat_gemm_path('), function(mv, 'bool mmvq_supported('),
             'struct KvCache {' + re.search(r'static constexpr int kSwaVerifyMargin = \d+;', kv)[0] + '};',
             re.search(r'enum KvFormat .*?;', kv)[0],
             function(kv, 'inline std::size_t kv_cache_lat_row_bytes('),
             function(kv, 'inline std::size_t kv_cache_pe_row_bytes('),
             function(source('kv_cache.cu'), 'std::size_t kv_cache_bytes_swa('),
             r'''
int main() {
    MatCtx mc{true};
    for (unsigned s : {kSiteWO, kSiteRoutedUp, kSiteShexpDn}) {
        for (int t = 1; t <= 8; ++t) if (mat_gemm_path(&mc, t, s)) return 2;
        if (!mat_gemm_path(&mc, 9, s)) return 3;
    }
    for (int f : {kKvQ4, kKvQ8, kKvF16})
        std::printf("%zu ", kv_cache_bytes_swa(42, 30, 512, 512, 64, 1048576, f));
    std::puts("");
    for (int i = 0; i <= 41; ++i) if (mmvq_supported(i)) std::printf("%d ", i);
}''']
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / 'predicates'
        subprocess.run([*shlex.split(os.environ.get('CXX', 'c++')), '-std=c++17', '-x', 'c++', '-', '-o', exe],
                       input='\n'.join(parts), text=True, check=True)
        sizes, kinds = subprocess.check_output([exe], text=True, env={'CUDA_VISIBLE_DEVICES': ''}).splitlines()
    q4, q8, f16 = map(int, sizes.split())
    print(json.dumps({'strata': REV, 'short_non_gemm_columns': [1, 8],
                      'swa_kv_bytes': {'Q4': q4, 'Q8': q8, 'F16': f16}}))
    return set(map(int, kinds.split()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('strata_checkout', type=Path)
    parser.add_argument('headers', nargs='+', type=Path)
    args = parser.parse_args()
    if os.getuid() != 1000 or os.geteuid() != 1000 or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        parser.error('Use GPU-hidden UID1000 on a separate CPU host')
    layouts = [layout(p) for p in args.headers]
    supported = predicates(args.strata_checkout) | {0, 30}  # F32 and BF16 have separate branches in mat_apply.
    for variant, targets, expert_bytes in layouts:
        missing = sum(count for kind, count in targets.items() if kind not in supported)
        print(json.dumps({'header': variant, 'expert_bytes': expert_bytes, 'target_types': targets,
                          'missing_short_route': missing}))
        if missing != (96 if variant == 'gcsa_f16' else 0):
            raise ValueError('Unexpected default short-decode route count')


if __name__ == '__main__':
    main()
