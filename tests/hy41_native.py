"""Run the new GSQ loop against synthetic device rows and the real linked CPU samplers.

python3.10 -Bu tests/hy41_native.py CLEAN TUNED_PAYLOAD HEADER
No live worker, network listener, model or CUDA execution.
"""
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile
from unittest.mock import patch

import hy41_strata_dual as dual
import hy41_strata_http as http
from hy41_strata_vision import protocol_checks
sys.path.insert(0, str(dual.KIT.parent / 'hy41-native'))
import build
from candidate import manifest, offline, require, sha
from dependencies import inventory

MOCK = 'cd641337232f29512cc316faa6e70b70388500ea7e23cf5aaa10a11381ba8dd0'
# Replace the mock's one-float convention with a complete device row. Real
# selection, per-slot RNG, input queue, parser and scheduler stay in the loop.
FORWARD = r'''
bool forward_prefill(int a, int b, int c, const std::vector<int32_t>& ids,
                     std::vector<float>& host, std::string& error, const Options& opt) {
    check(!pending && host.empty() && (opt.device_logits_out != nullptr) == opt.want_logits);
    if (!synthetic(a, b, c, ids, device, error, opt)) return false;
    if (!opt.want_logits) return true;
    picture_row = opt.picture != nullptr;
    const auto winner = static_cast<int>(device.front());
    if (copies >= 8 && std::getenv("DENSE_ROWS")) {
        // The entire row depends on the last emitted ID, prompt and position.
        const auto& kv = *opt.cache;
        uint32_t x = kv.committed.front()*65537u + kv.committed.back()*37u + kv.len;
        for (float& v : device) {
            x = x*1664525u + 1013904223u;
            v = (int(x>>12)-524288)*.00003125f;
        }
        device[99] = opt.dense->bound ? 50.f : -500.f;
    } else {
        std::fill(device.begin(), device.end(), -60.f);
        if (winner < 0) device.back() = std::numeric_limits<float>::quiet_NaN();
        else device.at(winner) = 0.f;
    }
    if (!std::getenv("NULL_DEVICE")) *opt.device_logits_out = device.data();
    if (std::getenv("UNEXPECTED_HOST")) host.push_back(0);
    pending = true;
    return true;
}
'''


def fixture(native, dest):
    tree = native.parents[2]
    mock = dual.HERE / 'hy41_strata_mock.cpp'
    require(sha(mock) == MOCK and inventory(manifest(tree)) == build.TREE, 'wrong fixture or native sources')
    lib = tree.parent / 'build' / build.LIBS[0]
    for obj, pin in [('sampler.cpp.o', build.SAMPLER), ('gsq_draw.cpp.o', build.DRAW_OBJECT)]:
        (dest / obj).write_bytes(sp.check_output(['ar', 'p', lib, obj]))
        require(sha(dest / obj) == pin, 'wrong linked sampler object')
    serve = (native / 'serve.cpp').read_text()
    (dest / 'lines.inc').write_text(serve[serve.index('class Lines {'):serve.index('#include "gsq_dual.inc"')])
    main = (native / 'main.cpp').read_text()
    (dest / 'gate.inc').write_text(main[main.index('// LocalLLM gate:'):main.index('// End LocalLLM gate.')])
    text = mock.read_text()
    stub = text[text.index('struct SamplerConfig {'):text.index('#include "lines.inc"')]
    for old, new in ((stub, '#include "hy41_native_row.inc"\n'),
                     ('bool forward_prefill(', 'bool synthetic('),
                     ('#include "gsq_dual.inc"', FORWARD + '#include "gsq_dual.inc"'),
                     ('    return gsq_loop(state);', '    int rc = gsq_loop(state); check(!pinned); return rc;')):
        require(text.count(old) == 1, 'ambiguous mock binding')
        text = text.replace(old, new)
    (dest / 'fixture.cpp').write_text(text)
    compiler = [os.environ['CXX'], '-std=c++20', '-O3', '-fno-access-control', '-I', tree / 'engine/include']
    exe = dest / 'strata-hy4'
    sp.run([*compiler, '-pthread', '-I', native, '-I', dual.HERE, 'fixture.cpp', 'sampler.cpp.o', 'gsq_draw.cpp.o',
            '-o', exe], check=True, cwd=dest, timeout=60)
    outputs = []
    for mode in ('control', 'draw'):
        extra = [] if mode == 'control' else ['-DUSE_DRAW', 'gsq_draw.cpp.o']
        sp.run([*compiler, dual.HERE / 'hy41_draw.cpp', 'sampler.cpp.o', *extra, '-o', mode],
               check=True, cwd=dest, timeout=60)
        outputs.append(sp.check_output([dest / mode, 'cases'], timeout=40))
    require(outputs[0] == outputs[1] and len(outputs[0]) == 689*16, 'token or RNG mismatch')
    print('NATIVE_LINKED_OK 689 token/RNG cases')
    return exe


def rows(exe):
    for key in ('FAIL_ALLOC', 'NULL_DEVICE', 'UNEXPECTED_HOST', 'CORRUPT_COPY', 'FAIL_COPY'):
        with sp.Popen([exe], env={**os.environ, key: '1'}, stdin=sp.PIPE, stdout=sp.PIPE) as p:
            # A closed pipe is itself a request to exit. Keep it open through the second emission.
            if key == 'FAIL_COPY':
                p.stdin.write(b'BGEN 0 2 7\n')
                p.stdin.flush()
            rc = p.wait(timeout=6)
            result = p.stdout.read()
        if key == 'FAIL_COPY':
            require(rc == 3 and result.count(b'BT ') == 1 and b'BDONE' not in result,
                    'published stale row after failed readback')
        else:
            require(rc == 2 and b'READY' not in result, 'bad primer accepted: ' + key)
    with tempfile.TemporaryFile() as trace, patch.dict(os.environ, DENSE_ROWS='1'):
        with dual.pipe(exe, trace=trace) as (send, read):
            # The second seed forces the first uniform variate to round to
            # one. Fallback must not advance the slot twice or touch its peer.
            def job(slot, seed, size):
                return f'BGEN {slot} 128 temperature=0.9 seed={seed} ignore_eos={slot} ' + ','.join([str(81+slot)]*size)
            send(job(0, 921, 45) + '\n' + job(1, 63433462, 47))
            streams = [[], []]
            done = set()
            while len(done) < 2:
                row = read()
                if row[0] in ('DONE', 'BADM'):
                    continue
                b = int(row[1])
                require(b in (0, 1) and b not in done, 'unknown or finished slot')
                if row[0] == 'BT':
                    streams[b].append(int(row[2]))
                else:
                    require(row[0] == 'BDONE' and row[2:4] == ['128', 'length'] and
                            int(dict(s.split('=') for s in row[5:])['gsq_overlap']) > 0, 'lost overlap or EOS')
                    done.add(b)
            require(all(len(r) == 128 and len(set(r)) > 64 and 99 not in r for r in streams), 'degenerate draw')
        trace.seek(0)
        require(sorted(trace.read().splitlines()) == [b'MATCH -1']*128 + [b'MATCH 99']*128, 'missing reference draw')
    print('NATIVE_DUAL_OK 256 scheduler emissions matched ID and full RNG; 5 allocation/readback faults refused')


def high_template(payload, dest):
    from localllm.models.hy41 import template
    from serve import hy4_kind, server
    from serve.frontend import ChatTemplate
    path = payload / 'tokenizer/chat_template.jinja'
    publisher = dest / 'publisher.jinja'
    publisher.write_bytes(path.read_bytes().removeprefix(template.PREFIX))
    require(sha(publisher) == template.SOURCE_SHA256 and sha(path) == template.SHA256, 'template drift')
    tpl = ChatTemplate(path)
    raw = tpl.template.environment.from_string(publisher.read_text())
    messages = [{'role': 'user', 'content': '17 × 13?'}, {'role': 'assistant', 'content': '221'},
                {'role': 'user', 'content': 'And 9 × 7?'}]
    for turn in (messages[:1], messages):
        expected = raw.render(messages=turn, tools=None, add_generation_prompt=True, reasoning_effort='high')
        require('reasoning_effort:high' in expected and tpl.render(turn) == tpl.render(turn, reasoning_effort='high')
                == expected, 'High prompt differs from publisher')
    defaults = hy4_kind.SAMPLING_DEFAULTS.copy()
    keys = server.StrataEngine.sampling_keys(defaults, hy4=True).split()
    require(defaults == dict(temperature=.9, top_p=1., top_k=-1) and 'temperature=0.9' in keys and
            not any(k.startswith('top_k=') for k in keys), 'model sampling restricted')
    print('NATIVE_HIGH_OK single and multi-turn rendering matches publisher, unrestricted defaults')


def run(clean, payload, header):
    offline()
    tree = clean / 'tree'
    dual.placement(tree / build.NATIVE, header)
    with tempfile.TemporaryDirectory() as tmp:
        def compile_and_test(native, dest):
            exe = fixture(native, dest)
            rows(exe)
            protocol_checks(exe)
            return exe
        http.run(tree, header, Path(tmp), payload, compiler=compile_and_test)
        high_template(payload, Path(tmp))
    print('NATIVE_CPU_OK: synthetic forward and copies only, no inference timing')


if __name__ == '__main__':
    run(*(Path(s).resolve(strict=True) for s in sys.argv[1:]))
