"""Fake stock handoff on an isolated CPU host. Never issue or consume an actual permission.

Redirect every filesystem identity to a temporary directory. Mock stock, GPU,
Docker, root, processes and controls. No subprocesses, listeners or network.
"""
from contextlib import ExitStack, nullcontext
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

from hy41_strata_dual import KIT, require
sys.path.insert(0, str(KIT))
import commission as m
import hy41_strata_quality as tests
from hy41_strata_guard import refused


def transaction(tmp):
    with ExitStack() as stack:
        mock = lambda *a, **kw: stack.enter_context(patch.object(*a, **kw))
        no = lambda *a, **kw: (_ for _ in ()).throw(AssertionError('not a fixture operation'))
        mock(subprocess, 'Popen', side_effect=no)
        mock(socket.socket, 'connect', side_effect=no)
        mock(socket.socket, 'bind', side_effect=no)
        normal = {'phase': 'normal-hive', 'profile': m.c.MODEL}
        approval = tmp / 'normal.json'
        trial = tmp / 'trial.json'
        current = tmp / 'current'
        current.symlink_to('profiles/' + m.c.MODEL)
        approval.write_text(json.dumps(normal))
        events = []
        def start(path, value):
            require(path in (approval, trial) and not approval.exists() and not trial.exists(), 'conflicting grant')
            with path.open('x') as f:
                json.dump(value, f)
            events.append('issue:' + path.name)
            return path.lstat()
        def revoke(path, st):
            require(path.parent == tmp and m.seal.stamp(path.lstat()) == m.seal.stamp(st), 'stale revoke')
            events.append('close:' + path.name)
            path.unlink()
        mock(m, 'STATE', tmp)
        mock(m.H, 'ROOT', tmp)
        mock(m.H, 'RUN', tmp / 'run')
        mock(m.H, 'STOP', tmp / 'stop')
        mock(m.llama, 'STATE', tmp)
        mock(m.llama, 'APPROVAL', approval)
        mock(m.llama, 'TRIAL_APPROVAL', tmp / 'llama-trial.json')
        mock(m.llama, 'contract', return_value=normal)
        mock(m.llama, 'authorize_activation', side_effect=lambda: json.loads(approval.read_text()))
        mock(m.llama, 'preflight', return_value=None)
        mock(m.seal, 'AUTH', trial)
        mock(m.seal, 'PREVIOUS_AUTH', tmp / 'previous.json')
        mock(m.seal, 'HOME', tmp)
        mock(m.seal, 'root_dir', return_value=None)
        mock(m.seal, 'model_stamp', return_value={'input': 1})
        mock(m.seal, 'release_stamp', return_value={'runtime': 2})
        mock(m.files, 'checked_file', side_effect=lambda path, uid, **kw: path.lstat())
        mock(m, 'coordination', return_value=('lock',))
        mock(m, 'stock', return_value=('owner', 'marker', ('lock',)))
        mock(m, 'policy_hashes', return_value={'controller': 3})
        mock(m, 'stock_screen', return_value=None)
        mock(m, 'empty_port', return_value=None)
        mock(m, 'native_processes', return_value=[])
        mock(m, 'resources', return_value={})
        mock(m.package, 'trusted_layout', return_value=None)
        mock(m.S, 'CURRENT', current)
        mock(m.S, 'JOURNAL', tmp / 'journal')
        mock(m.S, 'package_current', return_value=True)
        mock(m.S, 'llama_marker', return_value=[1, 2, 3, 4])
        mock(m.S, 'llm_processes', return_value=[])
        mock(m.S, 'owned_wrappers', return_value={})
        mock(m.S, 'inspect_owned_workload', return_value={})
        mock(m.S, 'stop_owned_v31', side_effect=lambda profile: events.append('stop:' + profile))
        mock(m.S, 'run', side_effect=lambda cmd, **kw: events.append('start' if cmd == m.S.miner_command(
            'start', guarded=True) else 'unexpected'))
        mock(m.H, 'service_state', return_value='active')
        mock(m.H, 'gpu_jobs', return_value=[])
        mock(m.E, 'active_engine', return_value='none')
        mock(m.E, 'launch_gate', return_value=None)
        mock(m.E, 'docker_empty', return_value=None)
        mock(m.Q, 'health_gate', return_value=None)
        mock(m.Q, 'require_miner_environment', return_value=None)
        mock(m.Q, 'selector_reservation', side_effect=nullcontext)
        mock(m.Q, 'start_grant', side_effect=start)
        mock(m.Q, 'remove_grant', side_effect=revoke)
        policy = m.Prepared.__new__(m.Prepared)
        policy.parent = m.E.proc(os.getpid())
        policy.checked_at = time.monotonic()
        policy.used = False
        policy.pin, policy.plan, policy.chunk = 'a' * 64, m.c.recipe(), 32
        policy.boot = m.seal.BOOT.read_bytes()
        policy.selector = m.seal.stamp(current.lstat())
        policy.before = m.seal.stamp(approval.lstat())
        policy.baseline = m.stock()
        policy.inputs, policy.policies, policy.release = m.seal.model_stamp(), m.policy_hashes(), m.seal.release_stamp()
        policy.normal = m.inventory(normal)
        for obj, name, bad in ((m, 'stock', ('different',)), (m, 'coordination', ('replaced',)),
                               (m.seal, 'model_stamp', {}),
                               (m.seal, 'release_stamp', {}), (m, 'policy_hashes', {})):
            with patch.object(obj, name, return_value=bad), refused():
                policy.cut()
        with patch.object(policy, 'checked_at', time.monotonic() - 91), refused():
            policy.cut()
        with patch.object(m.seal, 'PREVIOUS_AUTH', approval), refused():
            policy.cut()
        require(not events and not policy.used, 'stop on changed preflight')
        policy.cut()
        require(not approval.exists() and trial.is_file() and policy.checkpoint() == policy.grant, 'bad cut')
        with refused():
            policy.cut()
        with refused():
            policy.return_to_llama()
        policy.closed_clean = True  # fixture: the real two-pidfd drain is tested separately
        for obj, name, bad in ((m.H, 'service_state', 'inactive'), (m.H, 'gpu_jobs', [1]),
                               (m.S, 'llama_marker', [1, 1, 1, 2]), (m, 'native_processes', [1]),
                               (m.H, 'read_lease', {}), (m.seal, 'release_stamp', {}),
                               (m.S, 'package_current', False), (m.llama, 'contract', {})):
            with patch.object(obj, name, return_value=bad), refused():
                policy.return_to_llama()
        with patch.object(m.Q, 'health_gate', side_effect=m.E.SafetyError('rental or hardware fault')), refused():
            policy.return_to_llama()
        require(events == ['stop:' + m.c.MODEL, 'close:normal.json', 'issue:trial.json'], 'premature rollback')
        policy.return_to_llama()
        with refused():
            policy.return_to_llama()
        require(events[3:] == ['close:trial.json', 'issue:normal.json', 'close:pause.json', 'start'] and
                not trial.exists() and m.H.read_lease() is None and json.loads(approval.read_text()) == normal,
                'wrong restoration order or count')
    print('MOCK_CUT_OK: changed preflight, exclusive grants, hold on faults, clean drain prerequisite, one explicit return')


def quality():
    r = {'timings': {'gsq': dict(slot=0, emissions=2, cold=1, ignore_eos=0, greedy921=1, finish='stop',
                                 gap_ms=8, overlap_steps=0), 'prompt_n': 45, 'predicted_n': 2, 'cache_n': 0},
         'usage': dict(prompt_tokens=45, completion_tokens=2), 'content': '221', 'reasoning': '', 'finish': 'stop',
         'ttft_s': .2, 'wall_s': .3}
    check = lambda x: x == '221'
    require(m.numeric_report(tests.validate(r, check)), 'unexpected private text')
    require(not m.numeric_report(r), 'raw fixture reply allowed')
    for bad in ({'content': '222'}, {'reasoning': 'unwanted'}, {'finish': 'length'},
                {'timings': {**r['timings'], 'cache_n': 9}}):
        try:
            tests.validate({**r, **bad}, check)
        except RuntimeError:
            continue
        raise RuntimeError('accepted invalid quality result')
    from PIL import Image
    from io import BytesIO
    import base64
    for circle in (True, False):
        url = tests.label('01234' if circle else '56789', circle)
        with Image.open(BytesIO(base64.b64decode(url.split(',')[1])), formats=('PNG',)) as image:
            image.load()
            require(image.size == (448, 336) and image.getpixel((224, 120))[0] == (240 if circle else 5), 'bad OCR input')
    import hive_trial
    require(tests.check_label('green triangle 01234', ('green', 'triangle'), '01234'), 'expected exact OCR')
    try:
        tests.check_label('private red triangle 99999', ('green', 'triangle'), '01234')
    except tests.LabelMismatch as exc:
        tag, detail = hive_trial.refusal(m.ProbeFailure(json.dumps([[20], exc.flags])))
        require(tag == 'hold' and detail == {'lines': [], 'probe': [20], 'label': [False, True, False]},
                'unexpected client detail')
    else:
        raise RuntimeError('wrong label accepted')
    for bad in (([0], []), ([False], []), ([1], ['secret', 1, True])):
        with refused():
            m.ProbeFailure(json.dumps(bad))
    print('QUALITY_CLIENT_OK: invalid replies refused, no raw output, synthetic shape and digit PNG checks')


def packets():
    # A successful child and finite numbers are insufficient. Check the real
    # receive path with private sockets, including duplicate keys and bad counts.
    from types import SimpleNamespace
    def reject(mode, packet):
        policy = SimpleNamespace(passed=set())
        a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        with a, b:
            b.sendall(b'report ' + packet)
            child = SimpleNamespace(wait=lambda timeout: 0)
            with refused():
                m.receive(policy, lambda _: {}, mode, child, a, time.monotonic()+3, [])
            require(not policy.passed, 'malformed mode credited')
    for mode in m.MODES:
        reject(mode, b'{"ok":1}')
    reject('cancel', b'{"disconnect":1,"disconnect":2,"reuse":1}')
    row = dict(total=8691, read=8691, cached=0, output=55, slot=1, overlap=0, ttft_s=.1, wall_s=1.)
    warm = dict(row, total=8716, read=44, cached=8672)
    cold = dict(row, total=8716, read=8716)
    packet = lambda: json.dumps(dict(setup=[row], warm=[warm], cold=[cold])).encode()
    m.trial_results.parse('turn_single', packet())
    for obj, changes in ((warm, dict(cached=8640, read=76)), (warm, dict(slot=0)), (warm, dict(overlap=True)),
                         (warm, dict(wall_s=float('nan'))), (cold, dict(output=54)), (cold, dict(reasoning=1)),
                         (cold, dict(read=44, cached=8672))):
        with patch.dict(obj, changes):
            reject('turn_single', packet())
    reject('turn_pair', packet())
    print('TRIAL_REPORT_OK: incomplete, duplicate, mismatched and private packets cannot pass')


def edge_failures():
    """Exercise the private child, executor, refusal packet and foreground HOLD with synthetic data."""
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace
    import hive_trial
    from trial_results import BoundaryMismatch, EdgeCheck as C

    class Fixture:
        def __init__(self, chunk):
            self.calls = 0

        def idle(self):
            pass

        def occupancy(self):
            return 0, 0

        def chat(self, *, messages, cache_prompt, **kwargs):
            self.calls += 1
            edge = mode == 'resident_edge'
            setup = len(messages) == 1
            warm = len(messages) == 3 and cache_prompt
            size = 64762 if edge else 2690 + (self.calls > 3)
            cached = (64736 if edge else 2688) if warm else 0
            total = size if setup else size + 25 if not edge else 65536 if len(messages) == 3 else 65561
            g = dict(slot=0, cold=int(not cache_prompt), ignore_eos=0, greedy921=1, finish='stop',
                     emissions=55, overlap_steps=0, interval_ms=1000.)
            u = dict(prompt_tokens=total, completion_tokens=55, prompt_tokens_details={'cached_tokens': cached})
            t = dict(gsq=g, prompt_n=total - cached, cache_n=cached, predicted_n=55, prompt_ms=100.)
            r = dict(timings=t, usage=u, reasoning='private', content='10000123' if setup else '50000123',
                     ttft_s=.1, wall_s=1.1, finish='stop')
            if self.calls == step:
                if check == C.CACHE_EXPECTED:
                    t['cache_n'] = u['prompt_tokens_details']['cached_tokens'] = cached + 1
                    t['prompt_n'] -= 1
                elif check in (C.LENGTH_AT_CAP, C.LENGTH_BELOW_CAP, C.FINISH, None):
                    require(kwargs['cap'] == 768, 'changed boundary cap')
                    if check in (C.LENGTH_AT_CAP, None):
                        t['predicted_n'] = g['emissions'] = u['completion_tokens'] = 768
                    if check is not None:
                        r['finish'] = g['finish'] = 'other' if check == C.FINISH else 'length'
                elif check == C.REPLAY_COUNT:
                    t['predicted_n'] = g['emissions'] = u['completion_tokens'] = 54
                else:
                    obj, key, bad = {
                        C.COUNTERS: (t, 'prompt_n', True), C.SLOT: (g, 'slot', 2), C.OVERLAP: (g, 'overlap_steps', 1),
                        C.SAMPLER: (g, 'greedy921', 0), C.COLD_FLAG: (g, 'cold', int(cache_prompt)),
                        C.EOS_FLAG: (g, 'ignore_eos', 1), C.EMISSIONS: (g, 'emissions', 54),
                        C.CACHE_REPORTS: (t, 'cache_n', 7), C.TOTAL: (u, 'prompt_tokens', total + 1),
                        C.READ: (t, 'prompt_n', 0), C.FINISH_MISMATCH: (r, 'finish', 'length'),
                        C.REASONING: (r, 'reasoning', ' '), C.ANSWER: (r, 'content', 'private'),
                        C.DURATIONS: (t, 'prompt_ms', float('nan')), C.FIRST_DELTA: (r, 'ttft_s', 1.1),
                        C.DECODE_INTERVAL: (g, 'interval_ms', 1102.), C.OWNER: (g, 'slot', 1),
                        C.REPLAY_REASONING: (r, 'reasoning', 'other'), C.REPLAY_ANSWER: (r, 'content', ' 50000123'),
                    }[check]
                    obj[key] = bad
            return r

    def guard(idle):
        return dict(ram_mib=24576, vram_free_mib=[4096]*4, temp_c=[78]*4, disk_bytes=128 << 30)

    count = 0
    with patch.object(tests, 'TrialAPI', Fixture), patch.object(tests, 'secrets', SimpleNamespace(randbelow=lambda _: 123)), \
            ThreadPoolExecutor(1) as pool:
        for mode, steps in (('carry_edges', 6), ('resident_edge', 4)):
            for step in range(1, steps + 1):
                for check in C:
                    # The setup length + 767 cannot exceed the resident bound with this cap.
                    if check == C.SETUP_LIMIT or (check == C.OWNER and step not in (2, 5)) or (
                            check in (C.REPLAY_ANSWER, C.REPLAY_REASONING, C.REPLAY_COUNT) and
                            step not in ((3, 6) if steps == 6 else (4,))):
                        continue
                    a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
                    with a, b:
                        policy = SimpleNamespace(passed=set())
                        job = pool.submit(tests.private_client, b.detach(), mode, 32)
                        child = SimpleNamespace(poll=lambda: None if not job.done() else 1)
                        try:
                            m.receive(policy, guard, mode, child, a, time.monotonic() + 4, [])
                        except BoundaryMismatch as exc:
                            tag, data = hive_trial.refusal(exc)
                            lines = data.pop('lines')
                            require(tag == 'hold' and lines and m.numeric_report(lines) and
                                    data == dict(edge_step=step, edge_check=int(check)), 'wrong or private refusal')
                            expected = b'edge ' + bytes((step, check))
                            require(exc.packet() == expected == job.exception(timeout=1).packet() and not policy.passed,
                                    'private detail, partial success or lost failure')
                            count += 1
                        else:
                            raise RuntimeError('accepted bad boundary response')
        # A clean stop exactly at the cap must pass every remaining check.
        mode, step, check = 'carry_edges', 4, None
        report = tests.exercise(mode, guard)
        require(m.trial_results.parse(mode, json.dumps(report))['records'][1]['setup']['output'] == 768,
                'rejected a valid last-token EOS')
    require(count == 212, 'incomplete boundary fault coverage')
    for mode, msg in (('solo', b'edge \x01\x01'), ('carry_edges', b'edge \x00\x01'),
                      ('resident_edge', b'edge \x05\x01'), ('carry_edges', b'edge \x01\xff'),
                      ('carry_edges', b'edge \x04\x1a'), ('carry_edges', b'edge \x04\x16'),
                      ('carry_edges', b'edge \x01\x13'), ('resident_edge', b'edge \x03\x15'),
                      ('resident_edge', b'edge \x01'), ('carry_edges', b'edge \x02\x01private')):
        try:
            BoundaryMismatch.unpack(mode, msg)
        except BoundaryMismatch:
            raise RuntimeError('credited malformed failure detail')
        except m.E.SafetyError:
            pass
        else:
            raise RuntimeError('accepted malformed failure detail')
    print('BOUNDARY_REFUSALS_OK:', count, 'injected failures, no private fields or partial credit')


def timing():
    import hy41_strata_bench as bench
    def reject(call):
        try:
            call()
        except RuntimeError:
            return
        raise RuntimeError('accepted invalid benchmark')
    stamps = [i/100 for i in range(20)] + [.45]
    require(bench.gaps(stamps) == dict(content_events=21, sse_p95_ms=10., sse_max_ms=260., sse_over_100ms=1),
            'lost tail latency')
    for bad in ([1], [2, 1], [0, float('nan'), 1]):
        reject(lambda: bench.gaps(bad))
    native = dict(slot=1, emissions=128, cold=1, ignore_eos=1, greedy921=0, finish='length',
                  interval_ms=2540., gap_ms=31., overlap_steps=100)
    metrics = dict(gsq=native, prompt_n=47, predicted_n=128, cache_n=0, prompt_ms=320.,
                   predicted_ms=2540., predicted_per_second=50.)
    reply = dict(content='private', reasoning='', timings=metrics, finish='length', ttft_s=.35, wall_s=3.,
                 usage=dict(prompt_tokens=47, completion_tokens=128, prompt_tokens_details={'cached_tokens': 0},
                            completion_tokens_details={'reasoning_tokens': 0}))
    run = lambda: bench.summarize(reply, 47, True, sampled=True)
    require(run()['decode_tok_s'] == 50. and m.numeric_report(run()), 'wrong denominator or private data')
    for obj, values in ((native, dict(greedy921=1, cold=0, ignore_eos=0, overlap_steps=0, emissions=127,
                                      gap_ms=float('nan'), interval_ms=2560., slot=True)),
                        (metrics, dict(cache_n=1, predicted_per_second=128/2.54, prompt_n=45)),
                        (reply, dict(content='', reasoning='private', finish='stop'))):
        for key, value in values.items():
            with patch.dict(obj, {key: value}):
                reject(run)
    reject(lambda: bench.summarize(reply, 47, True))
    reject(lambda: bench.summarize(reply, 47, True, code=bench.CODES[0]))
    with patch.object(bench, 'sample', side_effect=[{}, RuntimeError('interrupted')]) as attempts:
        reject(lambda: bench.series('sampled_solo', lambda _: {}))
        require(attempts.call_count == 2, 'retried failed sample')
    print('TIMING_GATES_OK: SSE tail, 127 intervals, flags, cache, loss of overlap and no partial result')


if __name__ == '__main__':
    m.c.offline()
    with tempfile.TemporaryDirectory() as folder:
        transaction(Path(folder))
    quality()
    packets()
    edge_failures()
    timing()
