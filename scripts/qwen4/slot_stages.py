"""Private Strata .74 admission experiment. Emit only, no build, launch or install."""
import hashlib
import os
from pathlib import Path
import sys

PINS = {
    'LICENSE': '949b9b0aada7476006469e58ee4ffb0e0f68c2d9137e90a356757b61a09d37f0',
    'engine/third_party/ggml/LICENSE': '94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d',
    'engine/src/program/generate.cpp': '107d59c6d8d62d9e885df467e39c12a3c44c9fd37ad8a11d93d80a13bd7620ec',
    'engine/src/core/conversation_state.cpp': 'ded211e13a207bfa6cd81d1cb5edbe66d88b2e8a6b0b6bd282af18591d30e323',
    'engine/src/core/conversation_snapshot.cpp': '215a3616f46b66a84781b58410603e0a0788f65eca67adb7c1a6059a2ff74580',
    'engine/src/core/conversation_copy.hpp': 'ce124f10750e441b0b8af4b699f050608a71fb5b7b259747f7daa7e7cc5ad215',
    'engine/src/core/layer.cpp': 'd63fc001474630dba296c862dafd144ece88a73dbdd192da65c66de9e3ebc59e',
    'engine/src/core/session.cpp': 'ded1cf8daa7108ee81c613d7e46296efd1b792131d2e2b8126850f2600ebe0ca',
    'engine/src/kernels/cuda/kv_stream.cu': 'd2a26b61e58d94e04d3e9fd75e1ebcbd615fc1d8c3845d42d566cab1c6f8b5b1',
    'engine/include/strata/core/layer.hpp': '7db52591c8f6eb33ab69f7f10ceec5cde2a3bb36da01ddc6e36acc2cbe7c4927',
    'engine/include/strata/core/session.hpp': 'ffe954333948aee170399252afaad2e8b2b1e81fb31ed9c4358597eba4ca2e3b',
    'engine/include/strata/core/geometry.hpp': '175775db467519ede2abf16deb923922264b85d1824631f4229ced24b33eff93',
    'engine/include/strata/core/conversation_memory.hpp': '6f8a5d16a9e28518ea243c7f230db8f28ab3be554204e535d60564ffd0e59e07',
    'engine/include/strata/kernels/qsa.hpp': '4f7a2dd563be7d15ffb306a450fcc74f7abb5816fe82dda0ae221a17864e3a74',
    'engine/include/strata/kernels/kv_stream.hpp': '855fb441f404f636c1dd11e202ca0c450698cfbcfa177961ea0632fb6506260f',
    'engine/include/strata/kernels/ngram.hpp': 'ce4e1683513e44f4182828c65d87c10e3feb0608acf0435e85e2ec46f82114f3',
    'engine/include/strata/core/q4_opt.hpp': 'd1700e9938e1066c7a02349fdf5f95c866796c15c278084759aafac7e3830cb1',
    'engine/include/strata/core/geometries/q4_lite.hpp': '5440bdf36c8e0f5794a222a22c28a9b8bd77705a698910376b6ff32c090e9c0f',
    'engine/include/strata/core/on_device.hpp': 'f9317a4c19eb32924462b8aa9829a97528064f6a8fcdb64a746bb13a60c773a2',
    'engine/include/strata/core/conversation_snapshot.hpp': '3f3fee0e7f99fddab0666db2faef4f6fdf7933584f926eb600221856bab156be',
    'engine/include/strata/core/conversation_segment_pool.hpp': 'c502e3b423410c0b6821bc18bf70465c9317c7239b02642ce47d6b853c441ff5',
    'engine/include/strata/core/conversation_buffer.hpp': '977e44f3125bb74912c8d6a27a0a6a3df686800233bb2fa908d67cb50f6372e0',
}
GUARD = ('#if defined(LOCAL_Q4_SLOT_STAGES) && LOCAL_Q4_SLOT_STAGES == 1 && '
         'defined(STRATA_Q4_OPT) && STRATA_Q4_OPT == 1 && defined(__linux__) && '
         'defined(CUDART_VERSION) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && '
         '!defined(STRATA_HIP_GFX906) && !defined(STRATA_USE_SYCL) && !defined(STRATA_GPU_METAL)\n')
ANCHOR = '                if (cont && !copy_to_slot(admit_slot, live, err)) {\n'
# Only an ordinary continued text admission. Do not change parking, BYIELD,
# slot -> main, continuation from checkpoints, or anything after publication.
ADMISSION = '''                auto result = slot_stages::Outcome::stock;
                if (cont && !slot_copy_direct && !batch_df2 && !batch_mtp && !use_df2 && !use_mtp &&
                    !geni && req_imgs.empty() && live_imgs.empty() && piped && !pipe_inflight() &&
                    !in_prompt_read && !bs[(size_t) admit_slot].active && o.batch == 4 && o.batch_groups == 2 &&
                    o.max_context == slot_stages::context && o.kv == "int8" && o.kv_resident == slot_stages::limit) {
                    try {
                        result = slot_stages::attempt(ckpt_threads, ss, stages, bslot_ss, admit_slot, live, g);
                    } catch (...) {
                        bs[(size_t) admit_slot].cached = false;
                        throw;
                    }
                    if (result == slot_stages::Outcome::fatal) {
                        bs[(size_t) admit_slot].cached = false;
                        std::fprintf(stderr, "strata serve: stage admission failed; slot invalidated\\n");
                        return 1;
                    }
                }
                if (cont && result == slot_stages::Outcome::stock && !copy_to_slot(admit_slot, live, err)) {
'''


def render(text):
    start = '// --control-vector-scaled: llama.cpp\'s `common_control_vector_load`'
    if text.count(start) != 1 or text.count(ANCHOR) != 1:
        raise ValueError('Unexpected .74 admission site')
    # Keep original __LINE__ values outside the two edits.
    def reset(pat, delta=0):
        return f'#line {text.count(chr(10), 0, text.index(pat))+1+delta}\n'
    return text.replace(start, GUARD+'#include "slot_stages.inc"\n#endif\n'+reset(start)+start).replace(
        ANCHOR, GUARD+ADMISSION+'#else\n'+reset(ANCHOR)+ANCHOR+'#endif\n'+reset(ANCHOR, 1))


def emit(source, out):
    if ((os.getuid(), os.geteuid()) != (1000, 1000) or os.environ.get('CUDA_VISIBLE_DEVICES') != '' or
            os.environ.get('NVIDIA_VISIBLE_DEVICES') != 'void' or not out.is_absolute() or
            out.resolve().is_relative_to(source.resolve()) or out.parent.resolve(strict=True) != out.parent or
            out.parent.stat().st_uid != 1000 or out.parent.stat().st_mode & 0o077):
        raise ValueError('Need new private GPU-hidden scratch outside source')
    outputs = {}
    for name, digest in PINS.items():
        raw = (source/name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError('Not the pinned Strata source: '+name)
        if name.endswith('LICENSE'):
            outputs['LICENSE' if name == 'LICENSE' else 'LICENSE.ggml'] = raw
        if name.endswith('/generate.cpp'):
            outputs['generate.cpp'] = render(raw.decode()).encode()
    outputs['slot_stages.inc'] = Path(__file__).with_suffix('.inc').read_bytes()
    out.mkdir(mode=0o700)
    for name, data in outputs.items():
        with (out/name).open('xb') as f:
            f.write(data)


if __name__ == '__main__':
    source, out = map(Path, sys.argv[1:])
    emit(source, out)
