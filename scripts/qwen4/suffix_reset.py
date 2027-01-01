"""Emit a private host-only change for the pinned .74 Linux CUDA SM86 build.

No change to the drafter layout, lookup, append, draw or cost policy. Strata
is MIT licensed (../hy41-strata/LICENSE.strata); retain its original notice.
"""
import hashlib
import os
from pathlib import Path
import sys


CPP = 'engine/src/spec/suffix_drafter.cpp'
HEADER = 'engine/include/strata/spec/suffix_drafter.hpp'
PINS = {
    'LICENSE': '949b9b0aada7476006469e58ee4ffb0e0f68c2d9137e90a356757b61a09d37f0',
    CPP: 'aeee3eb16627642e9e07c9765fd4946938b5c764f51304500403908d75e67325',
    HEADER: 'ab154719dd72b23b9e4e540bc2f923be2bbbbad343b21fcf40116966720f963f',
    'engine/include/strata/core/q4_opt.hpp': 'd1700e9938e1066c7a02349fdf5f95c866796c15c278084759aafac7e3830cb1',
    'engine/src/program/generate.cpp': '107d59c6d8d62d9e885df467e39c12a3c44c9fd37ad8a11d93d80a13bd7620ec',
    'engine/include/strata/spec/draft_policy.hpp': 'fc26a6b0ebfa215533b496c05b555994290c30e81f493c6bb73ec66daeeb2dff',
    'engine/src/spec/draft_policy.cpp': '1d5626653ba12d6b1052b2b098d033186fc200174c1f14b3fa352c79e532f530',
    'engine/include/strata/spec/window_rule.hpp': '54f0bd0586698b7cc0c07ddd7b771b38b669f7011dda65d3533bdc849d6afb40',
}
# strata_spec itself has no CUDA includes or device macros. Only the isolated
# CUDA build check supplies this opt-in after checking the configured backend.
FLAG = 'LOCAL_Q4_CUDA86_SUFFIX_RESET'
GUARD = (f'#if defined({FLAG}) && {FLAG} == 1 && defined(STRATA_Q4_OPT) && STRATA_Q4_OPT == 1 && '
         'defined(__linux__) && defined(__x86_64__) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && '
         '!defined(STRATA_HIP_GFX906) && !defined(STRATA_USE_SYCL) && !defined(STRATA_GPU_METAL)\n')
RESET = 'void SuffixDrafter::reset() {\n'
BODY = '''    if (strata::core::q4_opt_enabled() && min_match_ == 3 && max_match_ == 64 &&
        table_.size() == (size_t{1} << 22) && mask_ == table_.size() - 1 && hist_.size() <= 32768) {
        // Only append inserts. Every occupied slot has a trigram in hist_
        // whose linear probe reached it. Clear the WHOLE run from each
        // home bucket, including wraparound. If an earlier pass punched
        // a hole in that probe path, it already cleared the rest of it.
        // Each pass visits at most one empty slot; no allocation or tags.
        for (size_t end = 2; end < hist_.size(); ++end) {
            size_t i = key_at(end) & mask_;
            while (table_[i].key != 0) {
                table_[i] = Slot{};
                i = (i + 1) & mask_;
            }
        }
        hist_.clear();
        last_match_ = 0;
        return;
    }
'''


def emit(source, out):
    if (not __debug__ or not sys.flags.isolated or not sys.flags.no_site or
            (os.getuid(), os.geteuid()) != (1000, 1000) or os.environ.get('CUDA_VISIBLE_DEVICES') != '' or
            os.environ.get('NVIDIA_VISIBLE_DEVICES') != 'void' or not out.is_absolute() or
            out.parent.resolve(strict=True) != out.parent or out.parent.stat().st_uid != 1000 or
            out.parent.stat().st_mode & 0o077 or out.resolve().is_relative_to(source.resolve())):
        raise ValueError('Need python -ISB and private GPU-hidden scratch outside source')
    raw = {name: (source/name).read_bytes() for name in PINS}
    if {key: hashlib.sha256(data).hexdigest() for key, data in raw.items()} != PINS:
        raise ValueError('Not the pinned Strata .74 suffix sources')
    text = raw[CPP].decode()
    include = '#include <algorithm>\n'
    if text.count(RESET) != 1 or text.count(include) != 1:
        raise ValueError('Unexpected .74 reset site')
    text = text.replace(include, include+GUARD+'#include "strata/core/q4_opt.hpp"\n#endif\n')
    text = text.replace(RESET, RESET+GUARD+BODY+'#endif\n')
    out.mkdir(mode=0o700)
    for name, data in [('suffix_drafter.cpp', text.encode()), ('LICENSE', raw['LICENSE'])]:
        with (out/name).open('xb') as f:
            f.write(data)


if __name__ == '__main__':
    src, dest = map(Path, sys.argv[1:])
    emit(src, dest)
