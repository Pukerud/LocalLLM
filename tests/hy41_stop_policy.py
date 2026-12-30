"""Pinned CPU-only HY4 stop experiment. Run control and aligned in separate interpreters.

Real engine.cpp option parser, sampler, combined scheduler, tokenizer, chat
template, HTTP handler and SSE client. Synthetic logits, no network or GPU.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import os
from pathlib import Path
import shlex
import shutil
import socket
import sys
import tempfile
import threading
from unittest.mock import patch

import hy41_combined as combined
import hy41_strata_dual as dual
import hy41_strata_http as http
import hy41_strata_quality as quality
from hy41_combined import c, source, require, sha

HERE = dual.KIT.parent / 'hy41-stops'
sys.path.insert(0, str(HERE))
import policy
import trial_frontend

PACKAGE = 'd412d005ccf03717a6cd0d4d2e56b4946897ac390d717ea91b0a8c14e181092e'
ENGINE = '7a46a2ba571b28a28201dc006f46df83f54c3f32da76e2c6fbec7ac514612d64'
PATCHED = '83bd57526c66d5b6dff303ba6ce6c1882bc0ea53e65c42c8b5329b7076786ffc'

# Replace only the disposable mock sampler and its one-float input convention.
# For EOS the runner-up is Y. ignore_eos must select that instead, but still
# sample alternate EOT and pass it to the server. No changes to sampler.cpp.
SAMPLER = '''#include "sampler.cpp"
using strata::hy4_flash::SamplerConfig;
struct Sampler : strata::hy4_flash::Sampler {
    explicit Sampler(const SamplerConfig& c) : strata::hy4_flash::Sampler(c) {
        // Keep the existing CPU benchmark guard. Inherit pick() unchanged.
        if (c.temperature > 0 && c.excluded_token == 120025 &&
            !(c.temperature == .9f && c.top_k == 0 && c.top_p == 1.f && c.seed == 921)) std::abort();
    }
};
'''
LOGITS = '''        const int winner = static_cast<int>(logits.front());
        if (winner < 0 || winner >= int(logits.size())) return false;
        std::fill(logits.begin(), logits.end(), -1000.f);
        if (winner == 120025) logits[56] = -200.f;
        logits[winner] = 0.f;'''


def fixture(native, dest):
    """Supply the reviewed parser and full-vocabulary sampler to the CPU fixture."""
    real_compile = dual.compile_fixture
    require(sha(native / 'engine.cpp') == ENGINE, 'wrong native source')
    src = (native / 'engine.cpp').read_text()
    flags = src[src.index('bool has_flag('):src.index('/// Validate packed tensor shapes')]
    parser = src[src.index('    std::vector<int32_t> stop_ids = g.stop_tokens;'):src.index('    const auto is_stop =')]
    require('ss.stop_tokens = stop_ids;' in src and '--stop-ids' in parser, 'missing native binding')

    def compile_parser(folder, stage):
        mock = dual.HERE / 'hy41_strata_mock.cpp'
        require(mock.parent == dest / 'combined-fixture', 'not a disposable CPU copy')
        text = mock.read_text()
        stub = text[text.index('struct SamplerConfig {'):text.index('#include "lines.inc"')]
        for old, new in ((stub, SAMPLER),
                         ('        if (std::getenv("NONFINITE")', LOGITS + '\n        if (std::getenv("NONFINITE")'),
                         ('int main(int argc, char** argv) {', flags + 'int main(int argc, char** argv) {'),
                         ('n < 1 || n > 128)', 'n < 1 || n > 768)'),
                         ('kv.scripted.back() == 120025', '(kv.scripted.back() == 120025 || kv.scripted.back() == 120008)'),
                         ('    return gsq_loop(state);', '    const auto& g = state;\n' + parser +
                          '    state.stop_tokens = stop_ids;\n    return gsq_loop(state);')):
            require(text.count(old) == 1, 'ambiguous CPU substitution')
            text = text.replace(old, new)
        mock.write_text(text)
        compiler = [*shlex.split(os.environ.get('CXX', 'c++')), '-I', str(native.parents[1] / 'include')]
        with patch.dict(os.environ, CXX=shlex.join(compiler)):
            return real_compile(folder, stage)

    with patch.object(dual, 'compile_fixture', compile_parser):
        return combined.compile_combined(native, dest)


def package_copy(package, out, aligned):
    files = c.manifest(package)
    require(files.pop('offline.json') == PACKAGE and len(files) == 498 and
            files == json.loads((package / 'offline.json').read_bytes())['files'] and
            files[source.SERVER] == source.ROUTER, 'unexpected combined package')
    # No native executable in the temporary frontend tree.
    for folder in ('terminal', 'tokenizer'):
        shutil.copytree(package / folder, out / folder, copy_function=shutil.copyfile)
    before = c.manifest(out)
    require(before == {k: v for k, v in files.items() if k.startswith(('terminal/', 'tokenizer/'))},
            'private copy differs')
    if aligned:
        source.apply(out, HERE / 'router.patch')
        after = c.manifest(out)
        require(before.keys() == after.keys() and [k for k in before if before[k] != after[k]] == [source.SERVER]
                and after[source.SERVER] == PATCHED,
                'unexpected router edit')
    print('ROUTER', sha(out / source.SERVER), flush=True)


def reject_drift(svc):
    engine = svc.engine

    def refused(error):
        try:
            policy.align(svc)
        except RuntimeError as exc:
            require(str(exc) == error, 'unrelated refusal')
        else:
            raise RuntimeError('changed stop policy accepted')

    for value in ({policy.EOS}, policy.ENDS | {120030}):
        with patch.object(svc, 'stop_ids', value):
            refused('unexpected HY4 end controls')
    for key in ('eos', 'tokenizer.ggml.eos_token_id'):
        with patch.dict(svc.tok.special_ids, {key: policy.EOT}):
            refused('unexpected HY4 end controls')
    # Mutate both recorded argument lists together. Comparing them only to
    # each other would allow the same bad option on both sides.
    args = engine.proc.args
    for tail in ([], ['--stop-ids'], ['--stop-ids', '120025'], ['--stop-ids', '120025,120008,'],
                 ['--stop-ids', '120025', *policy.OPTION], ['--ignore-eos', *policy.OPTION],
                 ['--stop-ids=120025', *policy.OPTION]):
        changed = args[:-2] + tail
        with patch.object(engine.proc, 'args', changed), \
                patch.object(engine, 'spawn', (changed[0], changed[2:], *engine.spawn[2:])):
            refused('wrong native stop option')
    print('STOP_DENIAL_OK: two dialect, two tokenizer and seven argv changes')


def interrupt(engine, ids, peer, *, close):
    """Leave the consumer at ignored EOT, first by closing, then by signalling cancellation."""
    begun = [threading.Event(), threading.Event()]
    ends, waits = [], []
    wait = engine._bdone_after_eos

    def observe_wait(slot, *args, **kwargs):
        waits.append(slot)
        return wait(slot, *args, **kwargs)

    def observe(slot, put):
        def relay(line):
            if line and line.startswith('BT '):
                begun[slot].set()
            if line and line.startswith('BDONE '):
                parts = line.split()
                ends.append((int(parts[1]), int(parts[2]), parts[3]))
            put(line)
        return relay

    with ExitStack() as stack, ThreadPoolExecutor(1) as pool:
        for b, q in enumerate(engine.slot_q):
            stack.enter_context(patch.object(q, 'put', observe(b, q.put)))
        stack.enter_context(patch.object(engine, '_bdone_after_eos', observe_wait))
        cancel = threading.Event()
        opts = dict(cache_prompt=True, ignore_eos=True, temperature=0, seed=921)
        gen = engine.generate_batched(ids, 768, opts, cancel)
        try:
            require(next(gen) == 57, 'wrong initial consumer token')
            [slot] = [b for b, start in enumerate(begun) if start.is_set()]
            job = pool.submit(peer)
            require(begun[1-slot].wait(3), 'missing peer')
            require([next(gen) for _ in range(16)] == [57] * 15 + [policy.EOT], 'wrong interrupt point')
            if not close:
                cancel.set()
                require(list(gen) == [], 'consumer received data after cancellation')
        finally:
            gen.close()
        result = job.result(timeout=5)
        with engine.slot_cv:
            require(engine.slot_cv.wait_for(lambda: not any(engine.slot_busy), timeout=3), 'cancel not drained')
        g = result['timings']['gsq']
        require(g['slot'] == 1-slot and g['overlap_steps'] > 0 and result['content'] == 'X' * 48 and
                len(ends) == 2 and (1-slot, 49, 'stop') in ends and
                any(b == slot and 17 <= n < 768 and why == 'cancel' for b, n, why in ends) and
                slot not in waits and not engine.slot_held[slot] and not engine.slot_prompt[slot],
                'ignored EOT mistaken for completion or stale cancellation history')
    print('IGNORED_EOT_CANCEL_OK', 'close' if close else 'event', 'peer intact, two native completions')


def check(service, script, guard, aligned):
    api, engine, tk = quality.TrialAPI(), service.engine, service.tok
    original = script.read_text()
    encode = lambda s: tk.encode(s, parse_special=True)

    def write(pairs):
        require(not any(engine.slot_busy), 'unexpected active request')
        with script.open('w') as f:
            for phrase, sequence in pairs:
                key = encode(phrase)
                require(0 < len(key) <= 64 and 1 < len(sequence) <= 768, 'invalid test geometry')
                print(0, len(key), len(sequence), *key, *sequence, file=f)
            f.write(original)

    def drained():
        api.idle()
        require(engine.alive() and not engine.slot_claims and not engine.slot_releasing and
                not any(engine.slot_busy) and not getattr(engine, 'stale_frames', 0) and
                all(q.empty() for q in engine.slot_q), 'undrained slot')

    def ask(messages, count, api_finish, native_finish, *, high=True, reuse=False, ignore=False, cap=768, **extra):
        r = api.chat(messages, stream=True, deadline=20, cache_prompt=reuse, ignore_eos=ignore, cap=cap,
                     chat_template_kwargs={'reasoning_effort': 'high' if high else 'no_think'}, **extra)
        t, u = r['timings'], r['usage']
        g = t['gsq']
        require(r['finish'] == api_finish and g['finish'] == native_finish and
                t['predicted_n'] == u['completion_tokens'] == g['emissions'] == count and
                t['cache_n'] == u['prompt_tokens_details']['cached_tokens'] and
                t['prompt_n'] + t['cache_n'] == u['prompt_tokens'] and g['slot'] in (0, 1) and
                g['cold'] == int(not reuse) and g['greedy921'] == int(not extra.get('temperature')) and
                g['ignore_eos'] == int(ignore) and
                t['prompt_ms'] > 0 and g['interval_ms'] >= g['gap_ms'] > 0 and
                abs(t['predicted_per_second'] * g['interval_ms'] / 1000 - (count - 1)) < .001,
                'wrong finish, timing or accounting')
        return r

    first, second = '10000123', '50000123'
    filler = ''.join(f'Archive row {j}: ordinary paper and blue ink.\n' for j in range(240))
    prompt = (f'{filler}Batch identifier: {first}.\nDispatch code: {second}.\n'
              'What is the assigned batch identifier? Reply with only its eight digits.')
    setup = [dict(role='user', content=prompt)]
    follow = setup + [dict(role='assistant', content=first),
                      dict(role='user', content='What is the dispatch code? Only its eight digits.')]
    def response(n, text, end):
        tail = [120030, *encode(text), end]
        return ([57, 58] * 384)[:n-len(tail)] + tail

    for end in (policy.EOS, policy.EOT):
        for n in ((55, 768) if aligned else (768,)):
            write([(' the dispatch code?', response(35, second, end)),
                   (' assigned batch identifier?', response(n, first, end))])
            native = 'stop' if aligned or end == policy.EOS else 'length'
            a = ask(setup, n, 'stop', native, reuse=True)
            drained()
            slot = a['timings']['gsq']['slot']
            require(a['content'].strip() == first and a['reasoning'].strip() and
                    a['timings']['prompt_n'] == 2691 and not a['timings']['cache_n'] and
                    len(engine.slot_held[slot]) == 2691 + n - 1, 'invalid setup or committed history')
            if aligned:
                warm = ask(follow, 35, 'stop', 'stop', reuse=True)
                drained()
                cold = ask(follow, 35, 'stop', 'stop')
                drained()
                require(warm['timings']['gsq']['slot'] == slot and warm['timings']['cache_n'] == 2688 and
                        warm['timings']['prompt_n'] == 28 and cold['timings']['prompt_n'] == 2716 and
                        not cold['timings']['cache_n'] and warm['content'].strip() == second and
                        warm['reasoning'].strip() and all(warm[k] == cold[k] for k in ('content', 'reasoning')),
                        'ownership, checkpoint, answer or replay mismatch')
            print('END_CONTROL', 'EOS' if end == policy.EOS else 'EOT', n, 'stop', native, flush=True)
    write([(' assigned batch identifier?', [57, 58] * 384)])
    miss = ask(setup, 768, 'length', 'length')
    require(miss['timings']['prompt_n'] == 2691, 'unexpected capped setup')
    drained()
    print('NO_END_CONTROL 768 length length', flush=True)
    if not aligned:
        return

    # Ignore is request-local: a control may occur mid-stream. Never emit a
    # marker as text, and never wait for BDONE there or drop the remaining text.
    write([(' alpha test', [57] * 16 + [policy.EOT] + [56] * 16),
           (' beta test', [55] * 48 + [policy.EOS])])
    for ignore in (False, True):
        barrier = threading.Barrier(2)
        def peer(index):
            barrier.wait(timeout=3)
            if index:
                return ask('Run beta test', 49, 'stop', 'stop', high=False)
            finish = 'length' if ignore else 'stop'
            return ask('Run alpha test', 33 if ignore else 17, finish, finish, high=False, ignore=ignore, cap=33)
        with ThreadPoolExecutor(2) as pool:
            a, b = pool.map(peer, (0, 1))
        drained()
        rows = [r['timings']['gsq'] for r in (a, b)]
        require(a['content'] == 'Z' * 16 + ('Y' * 16 if ignore else '') and b['content'] == 'X' * 48 and
                {g['slot'] for g in rows} == {0, 1} and min(g['overlap_steps'] for g in rows) > 0,
                'crossed, premature or serialized stream')
    # The real sampler must choose Y instead of suppressed primary EOS. EOT
    # is still sampled, consumed silently, counted and retained in KV history.
    write([(' alpha test', [57, policy.EOS, 55, policy.EOT, 57, policy.EOT])])
    for opts in ({}, dict(temperature=.9, top_p=1., top_k=-1, min_p=0)):
        r = ask('Run alpha test', 6, 'length', 'length', high=False, ignore=True, cap=6, reuse=True, **opts)
        drained()
        held = engine.slot_held[r['timings']['gsq']['slot']]
        require(r['content'] == 'ZYXZ' and held[-5:] == [57, 56, 55, policy.EOT, 57],
                'wrong EOS exclusion or lost ignored token')
    print('SAMPLER_IGNORE_OK: greedy and unrestricted sampled, primary excluded, alternate counted')
    quality.exercise('cancel', guard)
    drained()
    for close in (True, False):
        write([(' alpha test', [57] * 16 + [policy.EOT] + [56] * 751),
               (' beta test', [55] * 48 + [policy.EOS])])
        interrupt(engine, encode('Run alpha test'), lambda: ask('Run beta test', 49, 'stop', 'stop', high=False),
                  close=close)
        drained()
        write([(' alpha test', [57, 56, 55, policy.EOT])])
        require(ask('Run alpha test', 4, 'stop', 'stop', high=False)['content'] == 'ZYX', 'bad post-cancel reply')
        drained()
    print('PAIRED_AND_CANCEL_OK: normal / ignored control, overlap, disconnect, fresh stats')


def run(args, dest):
    front = dest / 'overlay'
    package_copy(args.package, front, args.aligned)
    plan = policy.proposal() if args.aligned else c.recipe(32)
    require(plan == dict(c.recipe(), native_args=c.recipe()['native_args'] +
                         (list(policy.OPTION) if args.aligned else [])), 'other recipe change')
    original = http.check_http
    def check_http(svc, engine, *a, **kw):
        require(svc.stop_ids == policy.ENDS and engine.batch_eos_ids == (policy.ENDS if args.aligned else {policy.EOS}),
                'wrong experiment arm')
        if args.aligned:
            reject_drift(svc)
        if args.suite:
            return original(svc, engine, *a, **kw)
        return original(svc, engine, *a, vision_probe=lambda guard: check(svc, dest / 'scripted.txt', guard, args.aligned))
    def assemble(*a, **kw):
        return policy.align(trial_frontend.build_service(*a, **kw))
    with ExitStack() as stack:
        for name in ('connect', 'bind'):
            stack.enter_context(patch.object(socket.socket, name, side_effect=AssertionError('no network')))
        stack.enter_context(patch.object(c, 'recipe', return_value=plan))
        stack.enter_context(patch.object(http, 'check_http', check_http))
        if args.aligned:
            stack.enter_context(patch.object(trial_frontend, 'assemble', assemble))
        http.run(args.tree, args.header, dest, front, compiler=fixture)
    print('STOP_LAB_OK', 'aligned' if args.aligned else 'control', 'suite' if args.suite else 'controls',
          'CPU only; no model or GPU')


if __name__ == '__main__':
    c.offline()
    ap = argparse.ArgumentParser(description=__doc__)
    for field in ('tree', 'package', 'header'):
        ap.add_argument(field, type=Path)
    ap.add_argument('--aligned', action='store_true')
    ap.add_argument('--suite', action='store_true', help='run existing HTTP quality and benchmark fixtures instead')
    with tempfile.TemporaryDirectory() as tmp:
        run(ap.parse_args(), Path(tmp))
