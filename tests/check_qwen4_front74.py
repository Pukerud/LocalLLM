"""Replay native text protocol lines without a model, server or sockets.

Linux: python3 -ISB tests/check_qwen4_front74.py SERVER_PR CORE BASE ENGINES [PROMPT_CSV_SO]
Use a GPU-hidden network namespace, UID 1000. Original Strata sources (MIT,
scripts/hy41-strata/LICENSE.strata) are inputs, not part of this test tree.
"""
import ast
import hashlib
import importlib.util
import os
from pathlib import Path
import queue
import random
import resource
import socket
import stat
from statistics import median
import sys
import threading
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'scripts/qwen4')]
from localllm.qwen4 import cuda74_frontend as sessions, qwen4_heretic_overlay as overlay
import front74
import q4_work

METHODS = set('''last batch_eos_ids pen_from_key sampling_keys projection_key _send _send_for _update_info
    _take_control _release_preslot _quarantine_control _control _drain_control _done_finish
    _apply_bdone _parse_done _raise_if_closed_under _raise_if_fatal_gpu _bdone_after_eos
    _release_slot_when_done _park_slot _may_go_solo slot_read _turn_in_slot _shorter_waiting
    generate generate_batched pick_slot slots_view'''.split())
FIELDS = set('''_ctl_mode _ctl_result _yielded _last_done _ctl_erred _ctl_held DRAIN_TIMEOUT_S
    QUARANTINE_S BGEN_REFUSALS_MAX SLOT_PARK_S YIELDS_MAX SOLO_AGAIN_MAX SOLO_AGAIN_MIN_LEFT
    OWN_SLOT_WAIT_S'''.split())
CLASSES = set('''_RequestOwned EngineDied EngineClosing EngineNonFinite QueueWaitExpired GpuBusy'''.split())
CORE = set('''carry_leg add_carry prefill_leg_stats request_stats request_timings prompt_tokens_seen
    top_logprobs allowed_ids answer_speed'''.split())
IDS = [0, 1, 10, 99, 100, 99999, 100000, 248319]
SAMPLE = dict(temperature=1.0, top_p=.95, top_k=20, seed=432, frequency_penalty=.125,
              _strata_hold=(18, 777))
COUNTS = ('drafts_offered', 'drafts_accepted')


def no_bias(value):
    assert value is None
    return ''


def select(tree, kind, names):
    nodes = [x for x in tree.body if isinstance(x, kind) and x.name in names]
    assert {x.name for x in nodes} == names
    return nodes


def assign(tree, names):
    nodes = [x for x in tree.body if isinstance(x, ast.Assign) and len(x.targets) == 1
             and isinstance(x.targets[0], ast.Name) and x.targets[0].id in names]
    assert len(nodes) == len(names)
    return nodes


def bind(inputs, engines, accounting=False, extension=None, view=False):
    server, core, base = front74.render(*inputs, accounting=accounting, view=view, csv=extension is not None)
    assert server.count(overlay.GATE) == 3 and base == inputs[2]
    if not accounting and not view and extension is None:
        assert (server, core, base) == inputs
    for blob in (server, core, base, engines):
        compile(blob, '<frontend>', 'exec')
    s, c = ast.parse(server), ast.parse(core)
    for tree, required in ((s, accounting or view), (c, accounting)):
        imports = [n for n in tree.body if isinstance(n, ast.ImportFrom) and n.module == 'serve.server_parts'
                   for item in n.names if item.name == 'q4_work' and not item.asname]
        assert len(imports) == int(required)
    engine, = select(s, ast.ClassDef, {'StrataEngine'})
    # Only the INFO -> group/slot decisions, never the process constructor.
    ctor, = select(engine, ast.FunctionDef, {'__init__'})
    def assignment(target):
        i, = [i for i,stmt in enumerate(ctor.body) if isinstance(stmt,ast.Assign)
              and ast.unparse(stmt.targets[0]) == target]
        return i
    layout = ctor.body[assignment('asked'):assignment('self.slot_gs')+1]
    assert len(layout) == 12
    layout = compile(ast.Module(layout,type_ignores=[]), '<slot layout>', 'exec')
    engine.body = assign(engine, FIELDS) + select(engine, ast.FunctionDef, METHODS)
    # Extract real Service._run settlement and scrape code without its HTTP,
    # tokenizer, model, subprocess or loading machinery.
    service, = select(s, ast.ClassDef, {'Service'})
    run, = select(service, ast.FunctionDef, {'_run'})
    increments = [n for n in ast.walk(run) if isinstance(n, ast.AugAssign) and
                  ast.unparse(n.target) in {f"t['{k}']" for k in COUNTS}]
    assert len(increments) == 2
    update = compile(ast.Module(increments, type_ignores=[]), '<service totals>', 'exec')
    capture, = [x.finalbody[-2:] for x in ast.walk(run) if isinstance(x, ast.Try) and x.finalbody
                and 'segments.append(dict(segment_done))' in ast.unparse(x.finalbody[-1])
                and isinstance(x.finalbody[-1], ast.If)]
    assert isinstance(capture[0], ast.Assign) and ast.unparse(capture[0].targets[0]) == 'segment_done'
    capture = compile(ast.Module(capture, type_ignores=[]), '<service capture>', 'exec')
    settlement, = [x.body for x in ast.walk(run) if isinstance(x, ast.If) and x.body and
                   ast.unparse(x.body[0]) == 'last = request_stats(segments)']
    stop, = [i for i,x in enumerate(settlement) if ast.unparse(x).startswith('rate = answer_speed(')]
    settle = compile(ast.Module(settlement[:stop+1], type_ignores=[]), '<service settlement>', 'exec')
    done_event, = [x for x in ast.walk(run) if isinstance(x, ast.Assign) and
                   ast.unparse(x.targets[0]) == 'done' and "get('cache_n'," in ast.unparse(x.value)]
    response = compile(ast.Module([done_event],type_ignores=[]), '<service done>', 'exec')
    raw, = [x for x in ast.walk(s) if isinstance(x, ast.FunctionDef) and x.name == '_hy4_flash_completion']
    raw_handler = compile(ast.Module([raw],type_ignores=[]), '<raw completion>', 'exec')
    init, = select(service, ast.FunctionDef, {'__init__'})
    init_stats = [x for x in ast.walk(init) if isinstance(x,ast.Assign) and
                  ast.unparse(x.targets[0]) in ('self.totals','self.scrape_bucket','self._q4_missing')]
    assert len(init_stats) == 2+int(accounting)
    reset = compile(ast.Module(init_stats,type_ignores=[]), '<service counters>', 'exec')
    nodes = (select(ast.parse(engines), ast.ClassDef, CLASSES) +
             assign(ast.parse(base), {'HOLD_KEY', 'KEEP_CKPT_KEY', 'RATE_MIN_SPAN_S'}) + assign(c, {'NO_LINE'}) +
             select(c, ast.FunctionDef, CORE) + select(service,ast.FunctionDef,{'prometheus'}) +
             select(s, ast.FunctionDef, {'openai_chunks'}) + [engine])
    if extension:
        nodes += select(s, ast.FunctionDef, {'_q4_line'})
    ns = dict(os=os, queue=queue, threading=threading, time=time, EOS_IDS={999},
              COALESCE_PREFILL=0, PAR_COUNTERS=False, ADMIT_SHORT_FIRST=0, ENGINE_STALL_S=0,
              bias_api=SimpleNamespace(engine_key=no_bias,validate_request=lambda *a: None), btrace=lambda *a: None,
              LPLines=lambda _: [], refuse_for_split=lambda *a: None,
              Service=SimpleNamespace, uuid=SimpleNamespace(uuid4=lambda:SimpleNamespace(hex='0'*32)),
              capture=capture, update=update, settle=settle, reset=reset, response=response,
              raw_handler=raw_handler, accounting=accounting, view=view, layout=layout)
    if accounting or view:
        ns['q4_work'] = q4_work
    if extension:
        ns['prompt_csv'] = extension
    exec(compile(ast.Module(nodes, type_ignores=[]), '<pinned>', 'exec'), ns)
    return SimpleNamespace(**{k: v for k, v in ns.items() if not k.startswith('__')})


class Lines(queue.Queue):
    """Fail on unplanned waits. Callbacks advance a deterministic peer schedule."""
    def get(self, *args, **kwargs):
        if self.empty():
            raise AssertionError('unexpected native read')
        line = super().get(False)
        if callable(line):
            return line()
        return line


class Pipe:
    """Replace only native stdin/stdout and the clock for deferred cleanup."""
    def __init__(self, api, batch=False, cache=False):
        self.api = api
        self.commands, self.scripts, self.jobs, self.timers = [], [], [], []
        self.cancel = threading.Event()
        self.e = e = api.StrataEngine()
        e.batch, e.gen = 4, 1
        e.proc = SimpleNamespace(stdin=self)
        e.alive = lambda: True
        e._engine_died = lambda: api.EngineDied('fixture EOF')
        e.ctl, e.wlock, e.slot_cv = threading.Lock(), threading.Lock(), threading.Condition()
        # A waiting peer forces BGEN without a hole below an occupied slot.
        e.waiting, e.admitting, e.ctl_epoch = int(batch), 0, 0
        e.wait_lens, e.arrivals = [], []
        e.slot_order, e.slot_gs, e.slot_groups = [0, 2, 1, 3], 2, 2
        e.info = {'slot_cache': int(cache)}
        self.queues()
        self.before = e.last = dict(generated=876, decode_ms=1001, prompt_ms=555, reused=111,
                                    drafts_offered=401, drafts_accepted=221)
        # Delay callbacks until the generator has completed its own cleanup.
        def defer(target, dest):
            return SimpleNamespace(start=lambda: dest.append(target))
        self.local = SimpleNamespace(local=threading.local, Event=threading.Event,
                                     Thread=lambda target, daemon: defer(target, self.jobs),
                                     Timer=lambda _, target: defer(target, self.timers))

    def queues(self):
        e = self.e
        e.lines, e.slot_q = Lines(), [Lines() for _ in range(4)]
        e.slot_busy, e.slot_live, e.slot_used = [False]*4, [None]*4, [0]*4
        e.slot_held, e.slot_prompt = [[] for _ in range(4)], [[] for _ in range(4)]
        e.slot_claims, e.slot_releasing = set(), set()

    def script(self, kind, control, slot=()):
        self.scripts.append((kind, control, slot))
        return self

    def write(self, line):
        assert line.endswith('\n') and line.count('\n') == 1
        self.commands.append(line)
        if line.startswith(('GEN', 'BGEN')):
            assert self.e.ctl.locked() == bool(self.e.batch) and self.e.lines.empty()
            kind, control, slot = self.scripts.pop(0)
            assert line.split()[0] == kind
            if kind.startswith('BGEN'):
                number = int(line.split()[1])
                assert number in self.e.slot_claims
            else:
                assert not slot
            for event in control:
                if isinstance(event, str) and event.startswith('BADM '):
                    assert event.split()[1] == str(number)
                self.e.lines.put(event)
            for event in slot:
                if isinstance(event, str):
                    assert event.split()[1] == str(number)
                self.e.slot_q[number].put(event)
        else:
            assert line.split()[0] in ('BSTOP', 'BYIELD', 'STOP')

    def flush(self):
        pass

    def peer(self, line, *, waiting=0, short=False, busy=False, cancel=False):
        def step():
            self.e.waiting = waiting
            self.e.wait_lens = [[1]] if short else []
            self.e.slot_busy[3] = busy
            if cancel:
                self.cancel.set()
            return line
        return step

    def stale(self):
        self.e.gen += 1
        self.queues()
        self.e.slot_busy[0] = True
        self.e.slot_claims.add(0)
        self.e.slot_q[0].put('replacement')
        raise queue.Empty

    def run(self, *, budget=128, close=None, error=None, images=None, pending=False):
        e, api = self.e, self.api
        env = api.StrataEngine.generate_batched.__globals__
        old = env['threading']
        env['threading'] = self.local
        segment_before = e.last
        stream = e.generate(IDS, budget, SAMPLE, self.cancel, embeddings=images)
        seen = []
        try:
            for token in stream:
                seen.append(token)
                if len(seen) == close:
                    break
            assert error is None, error
        except (api.EngineDied, api.EngineClosing, api.EngineNonFinite, api.QueueWaitExpired, api.GpuBusy, ValueError) as exc:
            assert type(exc).__name__ == error, (exc, error)
        finally:
            try:
                stream.close()
                if pending == 'solo':
                    assert len(self.jobs) == 1 and e.ctl.locked() and not e.slot_releasing and not any(e.slot_busy)
                elif pending:
                    assert self.jobs and e.slot_releasing == {0} and e.slot_busy[0]
                while self.jobs:
                    if not e.DRAIN_TIMEOUT_S and pending != 'solo':
                        assert e.slot_busy[0] and e.slots_view()[0]['state'] == 'reading'
                    failures = []
                    fn = self.jobs.pop(0)
                    def drain():
                        try:
                            fn()
                        except Exception as exc:
                            failures.append(exc)
                    worker = threading.Thread(target=drain, daemon=True)
                    worker.start()
                    worker.join(timeout=2)
                    assert not worker.is_alive() and not failures, failures
                for fn in self.timers:
                    fn()
            finally:
                env['threading'] = old
        assert not e.ctl.locked() and not e.slot_releasing
        if not e.DRAIN_TIMEOUT_S and not api.view and pending != 'solo':
            assert e.slots_view()[0]['state'] == 'reading'  # stock: stale after the confirmed drain
        else:
            assert not any(e.slot_live) and all(s['state'] == 'idle' for s in e.slots_view())
        assert not self.scripts and e.lines.empty() and not e.admitting
        if e.gen == 1:
            assert not e.slot_claims and not any(e.slot_busy) and all(q.empty() for q in e.slot_q)
        else:
            assert e.slot_claims == {0} and e.slot_busy[0] and e.slot_q[0].get() == 'replacement'
        assert self.before == dict(generated=876, decode_ms=1001, prompt_ms=555, reused=111,
                                   drafts_offered=401, drafts_accepted=221)
        segments = []
        exec(api.capture, dict(self=SimpleNamespace(engine=e),segment_before=segment_before,segments=segments))
        assert segments == ([] if e.last is segment_before else [dict(e.last)])
        last = api.request_stats(segments)
        assert not {'_last_leg','_initial_yields','_missing_clock'} & last.keys()
        totals = dict.fromkeys(COUNTS, 0)
        exec(api.update, dict(t=totals, last=last))
        timing = api.request_timings(api.prompt_tokens_seen(len(IDS),last), sum(t is not None for t in seen), last)
        if last.get('drafts_offered') is not None:
            assert all(last[k] == totals[k] for k in COUNTS)
            if timing:
                assert timing['draft_n'] == totals[COUNTS[0]] and timing['draft_n_accepted'] == totals[COUNTS[1]]
        else:
            assert not timing or 'draft_n' not in timing and 'draft_n_accepted' not in timing
            assert totals == dict.fromkeys(COUNTS, 0) and last.get('drafts_accepted') is None
        return self.commands, seen, last, timing, e.slot_held


def done(n, p=8, *, finish='length', counts=(0, 0), reused=2, read=None, ms=4, decode=2):
    line = f'DONE {n} {p} {ms} {decode} {finish}'
    if counts is not None:
        line += f' {counts[1]} {counts[0]} {reused} 3 5 0 0 0.0 {p-reused if read is None else read} 0 chunk=4 experts_streamed=0'
    return line


def cases(api):
    rows = {}
    def check(name, reply, work, stats=None):
        commands, tokens, last, timing, held = reply
        assert tuple(last.get(k) for k in COUNTS) == work, (name, last, work)
        if stats:
            assert tuple(last.get(k) for k in ('generated','decode_ms','prompt_ms','prompt_read','reused')) == stats, (name,last)
        rows[name] = reply
        return commands, tokens

    zero, unknown = (0, 0), (None, None)
    fixed = api.accounting
    check('solo', Pipe(api).script('GEN', ['T 8', done(1, finish='stop', counts=(2, 0))]).run(), (2, 0))
    check('single', Pipe(api).script('BGEN', ['T 7', done(1), 'BADM 0 0']).run(budget=1), zero)
    for reason in ['stop', 'hold', 'length']:
        check('end-'+reason, Pipe(api, True).script('BGEN', ['T 7', done(1, finish=reason), 'BADM 0 0']).run(), zero)
    admit = ['T 5', done(1), 'BADM 0 1']
    check('batch', Pipe(api, True).script('BGEN', admit, ['BT 0 7', 'BDONE 0 2 stop 11']).run(), zero, (2,13,4,6,2))
    check('slot', Pipe(api, True).script('BGEN', ['T 5', done(1, counts=(2,0)), 'BADM 0 1'],
          ['BT 0 7', 'BT 0 8', 'BDONE 0 3 stop 11 read=2.5 drafts=4:2']).run(), (6,2), (3,13,6.5,6,2))
    for a, b in [((3,1), zero), (zero, (3,1)), ((3,1),(5,2)), (None,(3,1)), ((3,1),None)]:
        f = Pipe(api)
        f.script('GEN', ['T 1', 'T 2', f.peer('T 3', waiting=1), 'T 4',
                         f.peer(done(4, finish='cancel', counts=a, ms=12.5, decode=23.5))])
        f.script('BGEN', ['T 5', done(1,12,counts=b,reused=11,ms=.2,decode=1), 'BADM 0 1'],
                 ['BT 0 6', 'BT 0 7', 'BDONE 0 3 stop 12.0'])
        expected = (tuple(map(sum,zip(a,b))) if a and b else unknown) if fixed else b or unknown
        commands, tokens = check(f'promote-{a}-{b}', f.run(), expected, (7,36.5,12.5,6,2) if a else None)
        assert tokens == list(range(1,8)) and len(commands) == 3 and commands[1] == 'STOP\n'
        assert ' hold=14:777 pen_from=7 ' in commands[-1] and commands[-1].endswith(',1,2,3,4\n')
        assert all(' temperature=1.0 top_p=0.95 top_k=20 penalty_freq=0.125 penalty_last_n=64 seed=432' in cmd
                   for cmd in commands[::2])
    for times in (1,2):
        f = Pipe(api, True, True)
        for i in range(times):
            f.script('BGEN', ['T 5', done(1,8+4*i), 'BADM 0 1'],
                     [f.peer('BT 0 6'), 'BDONE 0 2 cancel 4 drafts=3:1'])
            if i+1 < times:
                f.script('GEN', ['T 7',f.peer('T 8',waiting=1),f.peer(done(2,10,finish='cancel',counts=(2,0),reused=9))])
        f.script('GEN', ['T 9', done(1,6+4*times,finish='stop',counts=(1,0),reused=5+4*times)])
        commands, tokens = check('return'+str(times), f.run(), (5*times-1,times) if fixed else (1,0),
                                 (4*times-1,8*times,4,6,2))
        assert commands.count('BSTOP 0\n') == times and tokens == [5,6,7,8]*(times-1)+[5,6,9], (times, commands, tokens)
    for batch in [False,True]:
        f = Pipe(api, batch)
        f.script('BGEN' if batch else 'GEN', [f.peer('PP 4 8', short=True), f.peer('YIELDED 0 4'),
                 done(0,finish='cancel',read=2,decode=0)] + (['BADM 0 0'] if batch else []))
        f.script('BGEN', ['T 5',done(1,reused=4),'BADM 0 1'], ['BT 0 7','BDONE 0 2 stop 12 drafts=2:1'])
        commands, tokens = check('yield'+str(batch), f.run(), (2,1), (2,14,8,6,2))
        assert commands[1] == 'BYIELD 0\n' and tokens == [None,5,7]
    f = Pipe(api, True)
    f.script('BGEN', ['ERR BGEN: slot busy']).script('BGEN',['T 5',done(1),'BADM 2 1'],['BT 2 6','BDONE 2 2 stop 1'])
    commands, _ = check('refused', f.run(), zero)
    assert [line.split()[:2] for line in commands] == [['BGEN','0'],['BGEN','2']]
    check('failed', Pipe(api, True).script('BGEN', ['ERR invalid']).run(error='ValueError'), unknown)
    check('fatal', Pipe(api, True).script('BGEN', ['ERR fatal GPU error: fixture']).run(error='EngineDied'), unknown)
    check('nonfinite', Pipe(api, True).script('BGEN', admit, ['BDONE 0 1 nonfinite 1']).run(error='EngineNonFinite'), zero)
    check('solo-close', Pipe(api).script('GEN',['T 1',done(1,finish='cancel',counts=(3,0))]).run(close=1), (3,0))
    check('close-eos', Pipe(api,True).script('BGEN', admit, ['BT 0 999','BDONE 0 2 stop 5 drafts=2:1']).run(close=2), (2,1))
    for close in (1,2):
        f = Pipe(api,True).script('BGEN', admit, ['BT 0 6','BDONE 0 2 cancel 5 drafts=3:1'])
        commands, _ = check('close'+str(close), f.run(close=close,pending=True), unknown if fixed else zero,
                            (None,None,4,6,2))
        assert commands[-1] == 'BSTOP 0\n'
    f = Pipe(api,True)
    f.e.DRAIN_TIMEOUT_S = 0
    f.script('BGEN',admit,['BDONE 0 1 cancel 1'])
    check('quarantine', f.run(close=1,pending=True), unknown)
    f = Pipe(api,True)
    f.e.DRAIN_TIMEOUT_S = 0
    f.script('BGEN',['T 5',done(1,finish='stop'),'BADM 0 0'])
    check('quarantine-ended', f.run(close=1,pending=True), unknown)
    f = Pipe(api,True)
    f.script('BGEN',admit,[f.peer('BT 0 6',cancel=True),'BT 0 7','BDONE 0 3 cancel 10 drafts=2:0'])
    commands, tokens = check('cancel', f.run(), (2,0), (3,12,4,6,2))
    assert commands.count('BSTOP 0\n') == 1 and tokens == [5]
    f = Pipe(api)
    f.script('GEN',[f.peer('PP 3 8',cancel=True),done(0,finish='cancel',read=1,decode=0)])
    commands, _ = check('partial-read', f.run(), zero)
    assert commands[-1] == 'STOP\n' and api.prompt_tokens_seen(len(IDS),f.e.last) == 3
    f = Pipe(api,True)
    commands, _ = check('stale', f.script('BGEN',admit,[f.stale]).run(error='EngineDied'), unknown if fixed else zero)
    assert len(commands) == 1
    f = Pipe(api)
    f.cancel._strata_queue_deadline = 0
    check('timeout', f.run(error='QueueWaitExpired'), unknown)
    for images, kind in [(True,'BGENI'),(False,'GENI')]:
        f = Pipe(api,images)
        check(kind, f.script(kind, ['T 5',done(1,finish='stop')]+(['BADM 0 0'] if images else [])).run(images='fixture'), zero)
    return rows


def slot_policy(api):
    # The observed launch arguments, with the corresponding .74 INFO
    # fields. These are simulated states, not reconstructed burst orders.
    def configure(e, option='2', groups=2, slot_read=0):
        args = ['--batch','4'] + (['--batch-groups',option] if option else [])
        e.info = {}
        e._update_info(f'INFO batch_slots=4 slot_cache=1 batch_groups={groups} slot_read={slot_read}')
        assert all(type(v) is int for v in e.info.values())
        env = dict(self=e,args=args)
        exec(api.layout,env)
        assert env['groups_run'] == groups
        return e.slot_groups,e.slot_gs

    e = Pipe(api).e
    assert configure(e,groups=1) == (2,0)
    assert configure(e,option='3') == (1,0)
    assert configure(e,slot_read=1) == (2,0) and e.slot_read
    for option in (None,'auto','2'):
        assert configure(e,option) == (2,2) and not e.slot_read
        assert e.slot_order == [0,2,1,3] and e.slot_group == [0,0,1,1]
    assert not e._turn_in_slot(IDS)
    # A held prefix or the last-used timestamp cannot override hole filling.
    e.slot_held[3], e.slot_used = list(IDS), [4,3,2,1]
    with e.slot_cv:
        for mask,expected in enumerate([0,2,0,2,0,1,0,3,2,2,0,2,0,1,0,None]):
            e.slot_busy = [bool(mask & (1 << i)) for i in range(4)]
            assert e.pick_slot(IDS) == expected

    # Hold real foreground readers after their first BT, when the control
    # queue has been returned but each still owns its slot. End three of
    # them out of order, leaving slot 3 alone. Refill 2 ahead of free 0.
    from concurrent.futures import ThreadPoolExecutor
    f = Pipe(api,True)
    e = f.e
    assert configure(e) == (2,2)
    held = {}
    def read(i, ready, release):
        stream = e.generate(IDS,2,SAMPLE,threading.Event())
        try:
            assert next(stream) == 10+i and next(stream) == 20+i
            ready.set()
            assert release.wait(10) and list(stream) == []
            assert e.last['generated'] == 2 and e.last['decode_ms'] == 4+i
        finally:
            stream.close()
    def check():
        with e.slot_cv:
            assert {i for i,busy in enumerate(e.slot_busy) if busy} == set(held) == e.slot_claims
            assert {s['slot'] for s in e.slots_view() if s['state'] == 'decoding'} == set(held)
            assert not e.slot_releasing and not e.ctl.locked() and e.lines.empty()
    def admit(slot,i):
        f.script('BGEN',[f'T {10+i}',done(1),f'BADM {slot} 1'],
                 [f'BT {slot} {20+i}',f'BDONE {slot} 2 length {2+i}'])
        ready, release = threading.Event(), threading.Event()
        future = pool.submit(read,i,ready,release)
        held[slot] = (release,future)
        if not ready.wait(3):
            future.result(timeout=1)
            raise AssertionError('missing BT')
        check()
    def end(slot):
        release,future = held.pop(slot)
        release.set()
        future.result(timeout=3)
        check()
    with ThreadPoolExecutor(max_workers=4) as pool:
        try:
            for i,slot in enumerate((0,2,1,3)):
                admit(slot,i)
                e.waiting = 0  # the first request saw a waiter, now others see busy slots
            for slot in (2,0,1):
                assert not e._may_go_solo(32,0,None)
                end(slot)
            assert e._may_go_solo(32,1,None) and not e._may_go_solo(31,0,None)
            assert not e._may_go_solo(32,2,None) and not e._may_go_solo(32,0,'image')
            admit(2,4)
            end(3)
            end(2)
        finally:
            for release,_ in held.values():
                release.set()
    assert [line.split()[:2] for line in f.commands] == [['BGEN',str(i)] for i in (0,2,1,3,2)]
    assert not e.waiting and not e.admitting and not f.scripts and all(q.empty() for q in e.slot_q)
    return f.commands


def isolation(api):
    e = api.StrataEngine()
    e.batch = 4
    barrier = threading.Barrier(4, timeout=3)
    def worker(i):
        assert e.last == {} and e._last_done is None
        e._last_done = done(i, counts=(3*i,i))
        e._parse_done(e._last_done)
        carry = {}
        api.carry_leg(carry, e.last)
        barrier.wait()
        assert e.last['generated'] == i and e._last_done == done(i, counts=(3*i,i))
        if api.accounting:
            assert q4_work.finish(carry, e.last, api.add_carry)['generated'] == i
        return e.last['drafts_offered']
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(worker, range(1,5))) == [3,6,9,12]
    assert e.last == {} and e._last_done is None


def bad_records(api):
    # Malformed positional counts must not consume a second control
    # exchange, including on close() when _drain_control owns the line.
    head = done(1,counts=None)
    good = done(1,counts=(3,1))
    wrong = ['+1 2', '1 ３', '1 1_0', '-0 0', '2 1', '1 1.0', '1 NaN', '1 '+('9'*5000),
             '0 9223372036854775808', '00 3']
    records = [[head+' '+x+' 0'] for x in wrong]
    records += [[head], [head+' 1 3'], [good+' drafts=3:1'], [good+' draft_n=3'], [good,good], [good,done(1)]]
    for index in range(8,16):
        for bad in ('drafts=3:1', 'draft_n=3', '9'*5000, 'NaN'):
            parts = good.split()
            parts[index] = bad
            records.append([' '.join(parts)])
    for tail in ['0', 'chunk=1', 'chunk=2 chunk=1', 'experts_streamed=4 chunk=2', 'chunk=3 experts_streamed=-1',
                 '1 0 0 1 2 chunk=1 experts_streamed=0', 'chunk='+('9'*5000)+' experts_streamed=1']:
        records.append([good.split('chunk=')[0]+tail])
    for lines in records:
        for close in (None, 1):
            f = Pipe(api,True).script('BGEN',['T 5',*lines,'BADM 0 0'])
            commands, tokens, last, timing, _ = f.run(close=close)
            assert tokens == [5] and len(commands) == 1
            assert last['generated'] == 1 and last['decode_ms'] == 2
            assert last['drafts_offered'] is last['drafts_accepted'] is None
            assert timing['predicted_ms'] == 2 and 'draft_n' not in timing
            if last.get('reused') is None:
                assert not {'cache_n','prompt_n','prompt_per_second'} & timing.keys()
            else:
                assert timing['cache_n'] == last['reused']
        f = Pipe(api,True).script('BGEN',['T 5',*lines,'BADM 0 1'],['BDONE 0 1 stop 3 drafts=2:0'])
        last = f.run()[2]
        assert last['decode_ms'] == 5 and last['drafts_offered'] is last['drafts_accepted'] is None
    for close in (None,1):
        f = Pipe(api).script('GEN',['T 5',head+' x 3 0'])
        assert f.run(close=close)[2]['drafts_offered'] is None
        f = Pipe(api,True).script('BGEN',['T 5','BADM 0 0'])
        assert f.run(close=close)[2].get('generated') is None
    for field in ['drafts', 'drafts=', 'drafts=4:', 'drafts=1:2', 'drafts=-1:0', 'drafts=4:1 drafts=4:1',
                  'drafts=9223372036854775808:1', 'drafts=1:0:0', 'drafts=３:1', 'drafts=1:1 read=1',
                  'extra=1', 'drafts=1:1 extra', 'draft=1:1', 'DRAFTS=1:1']:
        f = Pipe(api,True).script('BGEN',['T 5',done(1),'BADM 0 1'],['BDONE 0 1 stop 2 '+field])
        _, _, last, timing, _ = f.run()
        assert last['drafts_offered'] is last['drafts_accepted'] is None
        if 'read=' in field:
            assert timing is None
        else:
            assert 'draft_n' not in timing
    f = Pipe(api,True).script('BGEN',['T 5','BADM 0 1'],['BDONE 0 1 stop 2 drafts=2:0'])
    last = f.run()[2]
    assert 'reused' not in last and last['drafts_offered'] is last['decode_ms'] is None
    f = Pipe(api)
    f.script('GEN',[f.peer('T 7',waiting=1), f.peer(done(1,finish='cancel',counts=(1,0)))])
    f.script('BGEN',['T 5','BADM 0 0'])
    last = f.run()[2]
    assert last['generated'] is last['decode_ms'] is last['drafts_offered'] is None
    f = Pipe(api,True).script('BGEN',['T 5',done(1),'BADM 0 1'],['BDONE 0 1 stop'])
    last = f.run(error='ValueError')[2]
    assert last['generated'] is last['decode_ms'] is last['drafts_offered'] is None
    for eos in (False, True):
        f = Pipe(api,True).script('BGEN',['T 5',good,'BADM 0 1'],
                                  ['BT 0 999' if eos else 'BT 0 8',lambda: 'BDONE 1 2 stop 4 drafts=1:0'])
        last = f.run(close=2 if eos else None,error=None if eos else 'ValueError')[2]
        assert last['generated'] is last['decode_ms'] is last['drafts_offered'] is None
    valid = dict(drafts_offered=5, drafts_accepted=1)
    for bad in [{}, dict(drafts_accepted=0), dict(drafts_offered=1), dict(valid, drafts_accepted=True),
                dict(valid, drafts_offered=2.0), dict(valid, drafts_accepted=-1)]:
        for segments in [[bad,valid], [valid,bad]]:
            out = api.request_stats(segments)
            assert out['drafts_offered'] is out['drafts_accepted'] is None
    assert api.request_stats([valid,valid]) == dict(drafts_offered=10,drafts_accepted=2,
                                                   generated=None,decode_ms=None)


def terminals(api):
    # Previously, a conversion error during STOP left the control lock held
    # with BADM still queued. A bad EOS clock could strand a busy slot too.
    for field in ('bad', 'NaN', '1e1000', '１', '9'*5000):
        for close in (None, 1):
            for batch in (False,True):
                f = Pipe(api,batch)
                line = f'DONE 1 8 4 {field} stop 0 0 0'
                f.script('BGEN' if batch else 'GEN', ['T 5',line]+(['BADM 0 0'] if batch else []))
                commands, _, last, _, _ = f.run(close=close,error=None if close else 'ValueError')
                assert last['drafts_offered'] is last['generated'] is last['decode_ms'] is None
                assert commands[1:] == (['STOP\n'] if close and not batch else [])
        for eos in (False, True):
            f = Pipe(api,True).script('BGEN',['T 5',done(1),'BADM 0 1'],
                                      ['BT 0 999' if eos else 'BT 0 6',f'BDONE 0 2 stop {field}'])
            last = f.run(close=2 if eos else None, error=None if eos else 'ValueError')[2]
            assert last['drafts_offered'] is last['generated'] is last['decode_ms'] is None
    for tail in ['read=inf','read=NaN','read=3 read=2','read=1e1000']:
        f = Pipe(api,True).script('BGEN',['T 5',done(1),'BADM 0 1'],['BDONE 0 1 stop 3 '+tail])
        last = f.run()[2]
        assert last['drafts_offered'] is last['generated'] is last['decode_ms'] is None
    for line in ('BADM 1 0','BADM 0 2','BADM 0 0 extra','BADM 00 0','BADM 1 1','BADM 0 1 extra'):
        cont = line.split()[2] == '1'
        for close in (None, 1):
            f = Pipe(api,True).script('BGEN',['T 5',done(1,counts=(2,0)),lambda:line],
                                      ['BDONE 0 1 stop 3'] if cont else [])
            commands, seen, last, _, _ = f.run(close=close,pending=cont and close)
            assert seen == [5] and commands[1:] == (['BSTOP 0\n'] if cont and close else [])
            assert last.get('generated') is last.get('decode_ms') is last.get('drafts_offered') is None


def next_exchange(api):
    # Same engine, same queues: no missed terminal, no extra read, no
    # previous generation's counter contribution on the following call.
    for route in ('fifo','solo','admit'):
        for close in (None, 1):
            for bad in ('header','metadata','duplicate'):
                if bad == 'duplicate' and route != 'admit':
                    continue
                f = Pipe(api, route == 'admit')
                if route == 'fifo':
                    f.e.batch, f.e.silence_s, f.e.can_stop = 0, 0, True
                line = done(1,finish='stop',counts=(3,1))
                failed = {'header':[line.replace(' 4 2 stop',' 4 nan stop')],
                          'metadata':['DONE 1 8 4 2 stop 1 3 drafts=3:1'], 'duplicate':[line,line]}[bad]
                batch = route == 'admit'
                f.script('BGEN' if batch else 'GEN',['T 9',*failed]+(['BADM 0 0'] if batch else []))
                commands, seen, last, _, _ = f.run(close=close,error='ValueError' if bad == 'header' and not close else None)
                assert seen == [9] and last['drafts_offered'] is last.get('reused') is None
                assert commands[1:] == (['STOP\n'] if close and not batch else [])
                f.e.waiting = 0
                f.script('GEN',['T 8',done(1,finish='stop',counts=(6,2))])
                _, seen, last, _, _ = f.run()
                assert seen == [8] and (last['generated'],last['drafts_offered'],last['drafts_accepted']) == (1,6,2)
    # Native zero-token admission (slot read), then complete BDONE.
    admit = 'DONE 0 8 0.1 0.0 length 0 0 2 0 0 0 0 0.0 6 0 chunk=0 experts_streamed=0'
    f = Pipe(api, True).script('BGEN',[admit,'BADM 0 1'],['BT 0 6','BDONE 0 1 stop 1.0 read=2.5 drafts=3:1'])
    _, seen, last, _, _ = f.run()
    assert seen == [6] and (last['prompt_ms'],last['decode_ms'],last['generated'],last['drafts_offered']) == (2.6,1,1,3)
    chain = done(1,finish='stop',counts=(5,2)).replace('chunk=4','1 3 1 2 3 chunk=4')
    last = Pipe(api).script('GEN',['T 2',chain]).run()[2]
    assert [last[k] for k in (*COUNTS,'chunk','experts_streamed')] == [5,2,4,0]


def pending_solo(api):
    # Simulate a disconnect with DONE queued for the quarantine thread,
    # not for the request. Test both a first GEN and GEN after hand-back.
    commands = []
    for back in (False,True):
        f = Pipe(api,back,back)
        f.e.DRAIN_TIMEOUT_S = 0
        if back:
            f.script('BGEN',['T 5',done(1),'BADM 0 1'],[f.peer('BT 0 6'),'BDONE 0 2 cancel 4 drafts=3:1'])
        f.script('GEN',['T 7',done(1,10 if back else 8,finish='cancel',counts=(2,0))])
        sent, seen, last, _, _ = f.run(close=3 if back else 1,pending='solo')
        commands.append(sent)
        assert seen == ([5,6,7] if back else [7]) and sent[-1:] == ['STOP\n']
        if not api.accounting:
            if back:
                assert [last[k] for k in ('generated','decode_ms',*COUNTS)] == [4,12,3,1]
            else:
                assert f.e.last is f.before and last == {}
            continue
        assert f.e.last is not f.before and all(last[k] is None for k in ('generated','decode_ms',*COUNTS))
        if back:
            assert last['prompt_ms'] == 4 and last['prompt_read'] == 6 and last['reused'] == 2
        else:
            assert 'prompt_ms' not in last and 'reused' not in last
        first = dict(prompt_ms=4,reused=2,generated=2,decode_ms=6,drafts_offered=7,drafts_accepted=4)
        stats = api.request_stats([first,last])
        assert all(stats[k] is None for k in ('generated','decode_ms',*COUNTS))
        timing = api.request_timings(8,len(seen)+2,stats)
        if back:
            assert not {'draft_n','draft_n_accepted'} & timing.keys() and timing['predicted_ms'] is None
        else:
            assert timing is None
    return commands


def priority(api):
    # Even with a broken clock, preserve the native error that takes
    # priority. Short BDONE headers must not index a missing finish field.
    for reason, error in [('cancel','EngineClosing'),('nonfinite','EngineNonFinite')]:
        for route in ('fifo','solo','admit','slot'):
            f = Pipe(api, route in ('admit','slot'))
            if route == 'fifo':
                f.e.batch, f.e.silence_s, f.e.can_stop = 0, 0, True
            f.e.closing = True
            bad = f'DONE 1 8 1 NaN {reason} 1 2 0'
            if route == 'slot':
                f.script('BGEN',['T 9',done(1),'BADM 0 1'],[f'BDONE 0 1 {reason} nan'])
            elif route == 'admit':
                f.script('BGEN',['T 9',bad,'BADM 0 0'])
            else:
                f.script('GEN',['T 9',bad])
            last = f.run(error=error)[2]
            assert last['drafts_offered'] is last['generated'] is None
    for fail in ['BDONE 0','BDONE 0 1','BDONE 0 1 stop']:
        for eos in (False,True):
            f = Pipe(api,True).script('BGEN',['T 5',done(1),'BADM 0 1'],['BT 0 999' if eos else 'BT 0 6',fail])
            last = f.run(close=2 if eos else None,error=None if eos else 'ValueError')[2]
            assert last['drafts_offered'] is last['decode_ms'] is None
    for lines in [['DONE'],['DONE',done(1)], [done(1),'DONE 0 0']]:
        for cont in (0,1):
            for close in (None,1):
                f = Pipe(api,True).script('BGEN',['T 9',*lines,f'BADM 0 {cont}'],['BDONE 0 1 cancel 3'] if cont else [])
                cmds, tokens, last, _, _ = f.run(close=close,pending=bool(cont),error=None if close else 'ValueError')
                assert tokens == [9] and last['drafts_offered'] is None
                assert cmds[1:] == (['BSTOP 0\n'] if cont else [])
                f.e.waiting = 0
                f.script('GEN',['T 8',done(1,finish='stop',counts=(6,2))])
                assert f.run()[2]['drafts_offered'] == 6


def first_read(api):
    # The last solo command includes this request's generated tokens. Its
    # cache count is not an estimate of the *first* eight-token prompt.
    head = done(1,counts=None)
    bad = done(1,counts=(2,1)).replace('1 2 2 3','1 2 x 3')
    for first,reuse,read in [(head,None,None), (bad,None,None), (head+' 0 0 9',None,None),
                             (done(1,10,reused=9),None,None), (done(1,read=1),None,None),
                             (done(1,read=7),None,None), (head+' 0 0 2',2,None),
                             (done(1,reused=0),0,8), (done(1),2,6)]:
        for again in (False,True):
            f = Pipe(api,True,True)
            f.script('BGEN',['T 5',first,'BADM 0 1'],[f.peer('BT 0 6'),'BDONE 0 2 cancel 4 drafts=3:1'])
            if again:
                f.script('GEN',['T 7',f.peer('T 8',waiting=1),f.peer(done(2,10,finish='cancel',reused=9))])
                f.script('BGEN',['T 5',done(1,12,reused=11),'BADM 0 1'],[f.peer('BT 0 6'),'BDONE 0 2 cancel 4 drafts=3:1'])
            n = 10+4*again
            f.script('GEN',['T 9',done(1,n,finish='stop',counts=(1,0),reused=n-1)])
            commands, tokens, last, timing, _ = f.run()
            assert commands.count('BSTOP 0\n') == 1+again and tokens == [5,6,7,8]*again+[5,6,9]
            assert (last.get('reused'),last.get('prompt_read')) == (reuse,read)
            assert (last['prompt_ms'],last['generated'],last['decode_ms']) == (4,3+4*again,8+8*again)
            assert timing['predicted_ms'] == last['decode_ms'] and timing['predicted_n'] == last['generated']
            if reuse is None:
                assert last['drafts_offered'] is last['drafts_accepted'] is None
                assert not {'cache_n','prompt_n','prompt_per_second','draft_n'} & timing.keys()
            else:
                assert (timing['cache_n'],timing['prompt_n'],timing['draft_n']) == (reuse,8-reuse,4+3*again)
                assert timing['prompt_per_second'] == (8-reuse)*250
            f.script('GEN',['T 8',done(1,finish='stop',counts=(6,2))])
            _, seen, clean, timings, _ = f.run()
            assert seen == [8] and clean['generated'] == 1 and (timings['cache_n'],timings['draft_n']) == (2,6)
    # Neither a duplicate nor a foreign prompt length can stand in for
    # the first read. Test both ordinary consumption and a foreground drain.
    for close in (1,None):
        for route in ('fifo','solo','admit'):
            batch = route == 'admit'
            f = Pipe(api,batch)
            if route == 'fifo':
                f.e.batch, f.e.silence_s, f.e.can_stop = 0, 0, True
            wrong = done(1,10,finish='stop',reused=9)
            f.script('BGEN' if batch else 'GEN',['T 1',wrong]+(['BADM 0 0'] if batch else []))
            _, _, last, timing, _ = f.run(close=close)
            assert last.get('reused') is None and 'cache_n' not in timing and timing['predicted_ms'] == 2
        f = Pipe(api,True).script('BGEN',['T 5',head,done(1,reused=6),'BADM 0 0'])
        assert f.run(close=close)[2]['reused'] is None
    # A partial read is not the total if any of its pieces is missing.
    interrupted = done(0,finish='cancel',read=2,decode=0)
    for first,second,reuse in [(interrupted,head,2), (interrupted,head+' 0 0 4',2),
                               (done(0,finish='cancel',counts=None,decode=0),done(1,reused=4),None)]:
        f = Pipe(api,True)
        f.script('BGEN',[f.peer('PP 4 8',short=True),f.peer('YIELDED 0 4'),first,'BADM 0 0'])
        f.script('BGEN',['T 5',second,'BADM 0 1'],['BT 0 7','BDONE 0 2 stop 12 drafts=2:1'])
        sent, seen, last, timing, _ = f.run()
        assert sent[1] == 'BYIELD 0\n' and seen == [None,5,7]
        assert last['prompt_read'] is None and last.get('reused') == timing.get('cache_n') == reuse
        assert not {'prompt_n','prompt_per_second','prompt_per_token_ms'} & timing.keys()
        assert timing['predicted_per_second'] == 142.9
    # A yield *after* promotion is part of the longer continuation. Its
    # clock and work count, but it cannot supply original-prompt fields.
    for reuse in (None,0,2):
        f = Pipe(api)
        first = done(1,finish='cancel',counts=None) if reuse is None else done(1,finish='cancel',reused=reuse)
        f.script('GEN',[f.peer('T 1',waiting=1),f.peer(first)])
        f.script('BGEN',[f.peer('PP 7 9',short=True),f.peer('YIELDED 0 7'),
                         done(0,9,finish='cancel',reused=6,read=1,decode=0),'BADM 0 0'])
        f.script('BGEN',['T 2',done(1,9,reused=7),'BADM 0 1'],['BT 0 3','BDONE 0 2 stop 3'])
        sent, seen, last, timing, _ = f.run()
        assert seen == [1,None,2,3] and sent[3] == 'BYIELD 0\n'
        assert last.get('reused') == timing.get('cache_n') == reuse
        assert last.get('prompt_read') == (8-reuse if reuse is not None else None)
        assert (last['prompt_ms'],last['decode_ms'],last['generated']) == (8,7,3)
    print('first read: missing, impossible, zero, valid, repeated hand-backs, yields and FIFO drains passed')


def read_edges(api):
    # The first read covered [2,4); only resuming exactly at 4 can give
    # a contiguous count. Later reads don't increase original cache hits.
    for offset in (0,2,4,6):
        f = Pipe(api,True)
        f.script('BGEN',[f.peer('PP 4 8',short=True),f.peer('YIELDED 0 4'),
                         done(0,finish='cancel',read=2,decode=0),'BADM 0 0'])
        f.script('BGEN',['T 5',done(1,reused=offset),'BADM 0 1'],['BT 0 7','BDONE 0 2 stop 12 drafts=2:1'])
        _, _, last, timing, _ = f.run()
        assert last['reused'] == timing['cache_n'] == 2 and timing['predicted_per_second'] == 142.9
        if offset == 4:
            assert last['prompt_read'] == timing['prompt_n'] == 6 and timing['prompt_per_second'] == 750
        else:
            assert last['prompt_read'] is None and 'prompt_per_second' not in timing and 'prompt_n' not in timing
    # Two yields followed by an interrupted final read. The last read
    # covers one new token; the first two are not counted again as cache.
    for reason in ('cancel','nonfinite'):
        f = Pipe(api,True)
        for start in (2,4):
            f.script('BGEN',[f.peer(f'PP {start+2} 8',short=True),f.peer(f'YIELDED 0 {start+2}'),
                             done(0,finish='cancel',reused=start,read=2,decode=0),'BADM 0 0'])
        f.script('BGEN',[f.peer('PP 7 8',cancel=reason=='cancel'),
                         done(0,finish=reason,reused=6,read=1,decode=0),'BADM 0 0'])
        commands, seen, last, timing, _ = f.run(error='EngineNonFinite' if reason == 'nonfinite' else None)
        assert commands.count('BYIELD 0\n') == 2 and seen == [None]*3
        assert api.prompt_tokens_seen(8,last) == 7 and last['prompt_ms'] == 12
        assert (timing['cache_n'],timing['prompt_n'],timing['prompt_per_second']) == (2,5,416.7)
    # One yield before any output and one in a promotion. Count the
    # original partial read only, and include both sets of clocks and work.
    e = api.StrataEngine()
    e.batch = 4
    def leg(*args, **kw):
        e._parse_done(done(*args,**kw))
        return e.last
    original = leg(0,finish='cancel',read=2,decode=0)
    resumed = leg(1,finish='cancel',reused=4,counts=(3,1))
    promoted = leg(0,9,finish='cancel',reused=6,read=1,decode=0,counts=(1,0))
    later = leg(1,9,finish='cancel',reused=7,counts=(2,0))
    end = leg(1,10,finish='stop',reused=9)
    carry = {}
    api.carry_leg(carry,resumed,yields=1)
    api.carry_leg(carry,later,yields=2)
    assert carry['_initial_yields'] == 1
    last = q4_work.finish(carry,end,api.add_carry)
    stats = api.prefill_leg_stats([original,promoted],last,8,initial=carry['_initial_yields'])
    assert [stats[k] for k in ('reused','prompt_read','prompt_ms','generated','decode_ms',*COUNTS)] == [2,6,12,3,6,6,1]
    assert not any(k.startswith('_') for k in stats)
    # Contradictory terminal headers must not publish the last one's
    # clock, even if a third copy agrees with that one or BDONE follows.
    for close in (None,1):
        for cont in (False,True):
            bad = done(19,decode=1)
            f = Pipe(api,True).script('BGEN',['T 5',done(1),bad,bad,f'BADM 0 {int(cont)}'],
                                      ['BDONE 0 1 stop 2'] if cont else [])
            _, _, last, timing, _ = f.run(close=close,pending=cont and close)
            assert timing is None and all(last.get(k) is None for k in ('prompt_ms','generated','decode_ms','reused',*COUNTS))
            assert api.answer_speed(last,1,0.5) is None
        f = Pipe(api,True,True)
        f.script('BGEN',['T 1',done(1),'BADM 0 1'],[f.peer('BT 0 6'),'BDONE 0 2 cancel 4 drafts=3:1'])
        f.script('GEN',['T 9','DONE 1 10 NaN 1 stop'])
        _, _, last, timing, _ = f.run(close=3 if close else None,error=None if close else 'ValueError')
        assert last['reused'] == 2 and last['prompt_ms'] is last['generated'] is timing is None


def yield_markers(api):
    # PP is progress, not proof. YIELDED is an offset in the command's
    # prompt; even a plausible, contiguous resume cannot repair a conflict.
    canonical = 'YIELDED 0 4\n'
    valid = [(canonical,), (canonical,'YIELDED_OTHER 0 1\n')]
    unsafe = ['YIELDED 0 '+x for x in ('9'*5000,'²')]
    bad = ['YIELDED 0 '+x for x in ('3','7','9','４','04','4 extra',' 4')]
    samples = valid + [(canonical,canonical), ('YIELDED 0 5',canonical)]
    samples.extend((x,) for x in bad+unsafe)
    for x in ('YIELDED\n','YIELDED\t0 3\n',' YIELDED 0 3\n'):
        samples.extend([(x,canonical),(canonical,x)])
    for batch in (False,True):
        # Do not let the stricter accounting parser trigger a new resume.
        f = Pipe(api,batch)
        f.script('BGEN' if batch else 'GEN',[f.peer('PP 4 8',short=True),f.peer('YIELDED\t0 4\n'),
                 'T 5',done(1,finish='stop')]+(['BADM 0 0'] if batch else []))
        sent,seen,last,timing,_ = f.run()
        assert sent[1:] == ['BYIELD 0\n'] and seen == [None,5]
        assert last['prompt_read'] is None and 'prompt_per_second' not in timing
        for close in (None,1):
            for marks in samples:
                f = Pipe(api,batch)
                invalid = marks[0] in unsafe
                f.script('BGEN' if batch else 'GEN', [f.peer('PP 4 8',short=True),
                         *(f.peer(m) for m in marks),done(0,finish='cancel',read=2,decode=0)]
                         + (['BADM 0 0'] if batch else []))
                if not close and not invalid:
                    f.script('BGEN',['T 5',done(1,reused=4),'BADM 0 1'],['BT 0 7','BDONE 0 2 stop 12 drafts=2:1'])
                sent,seen,last,timing,_ = f.run(close=close,error='ValueError' if invalid and not close else None)
                assert sent[1] == 'BYIELD 0\n' and last['reused'] == timing['cache_n'] == 2
                if marks in valid:
                    assert last['prompt_read'] == timing['prompt_n'] == (2 if close else 6)
                    assert timing['prompt_per_second'] == (500 if close else 750)
                else:
                    assert last['prompt_read'] is None and not {'prompt_n','prompt_per_second'} & timing.keys()
                if close or invalid:
                    assert seen == [None] and len(sent) == (3 if close else 2)
                else:
                    assert seen == [None,5,7] and timing['predicted_per_second'] == 142.9
                f.script('GEN',['T 8',done(1,finish='stop')])
                assert f.run()[2]['prompt_read'] == 6
    # BADM ends an admission. A marker arriving after its DONE must not
    # confer a valid read, even if the numbers happen to match.
    f = Pipe(api,True)
    f.script('BGEN',[f.peer('PP 4 8',short=True),done(0,finish='cancel',read=2,decode=0),
                     f.peer('YIELDED 0 4'),'BADM 0 0'])
    f.script('BGEN',['T 5',done(1,reused=4),'BADM 0 0'])
    assert f.run()[2]['prompt_read'] is None


def other_routes(api):
    # Run the pinned raw handler, including direct timings['prompt_n']
    # access, against an in-memory one-request engine, not a real server.
    from contextlib import nullcontext
    engine = api.StrataEngine()
    engine.hy4_engine, engine.batch = True, 0
    engine.info, engine.max_context, engine.model_path = {'hy4_flash_raw_completion':True}, 128, 'fixture'
    svc = SimpleNamespace(engine=engine,model_arch='hy4-flash',ensure_loaded=lambda:None,
                          _turn=lambda cancel:nullcontext(),tok=SimpleNamespace(encode=lambda *a,**kw:IDS,decode=str))
    env = dict(vars(api),svc=svc)
    exec(api.raw_handler,env)
    responses = []
    client = SimpleNamespace(_json=lambda code,obj:responses.append((code,obj)),_watch_client=lambda event:None)
    for tail in (None, (2,0)):
        def generate(ids, count, sampling, cancel):
            assert ids is IDS and count == 2 and sampling['_hy4_flash_raw'] == (True,False)
            engine._parse_done(done(count,finish='stop',counts=tail))
            return [1,2]
        engine.generate = generate
        env['_hy4_flash_completion'](client,{'prompt':'fixture','n_predict':2})
        code, obj = responses[-1]
        timing = obj['timings']
        assert code == 200 and timing['prompt_n'] == (6 if tail else 8) and timing['predicted_per_second'] == 500
    # Those engines expand pictures from placeholders. Qwen4 GENI's
    # text already includes the image-pad IDs and n is the sent ID count.
    for flag in ('inkling_engine','ling32_engine'):
        e = api.StrataEngine()
        e.batch = 0
        setattr(e,flag,True)
        e._parse_done(done(1,12,reused=3),**({'expected':8} if api.accounting else {}))
        assert e.last['prompt_tokens'] == 12 and e.last['prompt_read'] == 9 and e.last['reused'] == 3
    return responses


def clocks(api):
    good = Pipe(api).script('GEN',['T 1','T 2',done(2,finish='stop',counts=(3,1))]).run()[2]
    broken = Pipe(api,True).script('BGEN',['T 5',done(1),'BADM 0 1'],['BDONE 0 1 stop 3 read=inf']).run()[2]
    f = Pipe(api,True,True)
    f.script('BGEN',['T 5',done(1),'BADM 0 1'],[f.peer('BT 0 6'),'BDONE 0 2 cancel 4 read=inf'])
    f.script('GEN',['T 8',done(1,10,finish='stop',reused=9)])
    returned = f.run()[2]
    for parts in ([broken],[returned],[broken,good],[good,broken],[good,returned,good]):
        last = api.request_stats(parts)
        assert last['prompt_ms'] is None and api.request_timings(8,3,last) is None
        assert api.answer_speed(last,3,1.5) is None
    assert api.answer_speed({},3,1.5) == 2.0  # no native engine clock (mock)
    assert api.answer_speed(good,2,1.5) == 1000.0
    # Use the real settlement, history, timings and scrape bucket. No
    # HTTP, storage, telemetry, or real latency histogram is required.
    cache = dict(parked=0,parks=0,restores=0,evictions=0,refused={})
    svc = SimpleNamespace(engine=SimpleNamespace(),history=[],latencies=SimpleNamespace(observe=lambda *a:None),
                          status_lock=threading.Lock(),live_reqs={},status={},loaded=lambda:True,
                          conv_log=SimpleNamespace(poll=lambda *a:cache))
    svc.model_for = lambda req:'fixture'
    exec(api.reset,dict(self=svc,time=time))
    def settle(parts, output=2):
        svc.engine.last = parts[-1]
        env = dict(vars(api), self=svc, segments=parts, n=output, before=None, admission_rejected=False,
                   st=dict(first_token=time.time()-1,started=time.time()-2), ids=IDS, finish=parts[-1]['finish'],
                   timings=None, thinking_n=0,
                   inkling_images=False,hy4_images=False,request_id='synthetic',sampling=None,
                   first_engine_token_s=0.25,recovery_count=0,repeat_coverage=0)
        with svc.status_lock:
            exec(api.settle,env)
        # The service has released its lock and the engine's next request
        # could already have replaced .last. Only this run's segments count.
        svc.engine.last = dict(reused=99)
        exec(api.response,env)
        events = [('done',env['done'])]
        role, final = api.openai_chunks(svc,{},IDS,None,None,128,threading.Event(),run=events)
        assert role['choices'][0]['delta']['role'] == 'assistant'
        assert final.get('timings') == env['timings'] and final['usage']['completion_tokens'] == output
        cached = final['usage']['prompt_tokens_details']['cached_tokens']
        assert 0 <= cached <= len(IDS) and cached == (svc.history[-1]['reused'] or 0)
        return env['rate']
    def gauges():
        lines = api.prometheus(svc).splitlines()
        return {l.split()[0]:round(float(l.split()[1]),9) for l in lines if l.startswith('llamacpp:') and '_tokens_seconds ' in l}
    both = {'llamacpp:prompt_tokens_seconds':1500.0,'llamacpp:predicted_tokens_seconds':1000.0}
    assert settle([good]) == 1000.0 and svc.last_timings['draft_n'] == 3
    assert gauges() == both
    settle([good])
    assert settle([good,broken]) is None and svc.last_timings is None
    assert all(svc.history[-1][key] is None for key in ('prompt_ms','decode_ms','decode_tok_s','engine_generated',*COUNTS))
    assert gauges() == {} and svc.totals['requests'] == 3 and svc.totals['output_tokens'] == 6
    assert [svc.totals[k] for k in COUNTS] == [6,2]
    settle([q4_work.partial(good)])
    assert gauges() == {'llamacpp:prompt_tokens_seconds':1500.0}
    assert svc.last_timings['predicted_ms'] is None and 'draft_n' not in svc.last_timings
    settle([good])
    assert gauges() == both and gauges() == dict.fromkeys(both,0)
    no_reuse = Pipe(api).script('GEN',['T 1','T 2',done(2,finish='stop',counts=None)]).run()[2]
    for parts in ([no_reuse],[no_reuse,good],[good,no_reuse]):
        known = parts[0] is good
        old = svc.totals.copy()
        assert settle(parts,2*len(parts)) == svc.last_timings['predicted_per_second'] == 1000.0
        assert svc.history[-1]['reused'] == (2 if known else None)
        assert svc.totals['reused'] - old['reused'] == (2 if known else 0)
        assert svc.totals['prompt_tokens'] - old['prompt_tokens'] == 8
        assert 'draft_n' not in svc.last_timings and ('cache_n' in svc.last_timings) == known
        expect = {'llamacpp:predicted_tokens_seconds':1000.0}
        if known:
            expect['llamacpp:prompt_tokens_seconds'] = 750.0
        assert gauges() == expect
    f = Pipe(api,True,True)
    f.script('BGEN',['T 5',done(1,counts=None),'BADM 0 1'],[f.peer('BT 0 6'),'BDONE 0 2 cancel 4 drafts=3:1'])
    f.script('GEN',['T 9',done(1,10,finish='stop',counts=(1,0),reused=9)])
    assert settle([f.run()[2]],3) == 375.0 and 'cache_n' not in svc.last_timings
    assert svc.history[-1]['reused'] is svc.history[-1]['prompt_read'] is None
    assert gauges() == {'llamacpp:predicted_tokens_seconds':375.0}
    f = Pipe(api)
    f.script('GEN',[f.peer('PP 3 8',cancel=True),done(0,finish='cancel',read=1,decode=0)])
    sent, seen, empty, _, _ = f.run()
    assert sent[1:] == ['STOP\n'] and seen == [None] and empty['generated'] == 0
    assert settle([empty],0) is None and svc.history[-1]['prompt_tokens'] == 3
    assert gauges() == {'llamacpp:prompt_tokens_seconds':250.0,'llamacpp:predicted_tokens_seconds':0}
    f = Pipe(api)
    short = done(0,finish='cancel',counts=None,decode=0)+' 0 0 2'
    f.script('GEN',[f.peer('PP 3 8',cancel=True),short])
    assert settle([f.run()[2]],0) is None and svc.last_timings['cache_n'] == 2
    assert 'prompt_per_second' not in svc.last_timings
    assert gauges() == {'llamacpp:predicted_tokens_seconds':0}
    f = Pipe(api,True)
    f.script('BGEN',[f.peer('PP 4 8',short=True),f.peer('YIELDED 0 4'),
                     done(0,finish='cancel',read=2,decode=0),'BADM 0 0'])
    f.script('BGEN',['T 5',done(1,counts=None),'BADM 0 1'],['BT 0 7','BDONE 0 2 stop 12 drafts=2:1'])
    assert settle([f.run()[2]]) == 142.9 and svc.last_timings['cache_n'] == 2
    assert svc.history[-1]['prompt_read'] is None and 'prompt_n' not in svc.last_timings
    assert gauges() == {'llamacpp:predicted_tokens_seconds':round(2000/14,9)}
    # Stop one scrape after the locked bucket swap, before rendering. A
    # settlement here must affect exactly the NEXT bucket, not this one.
    from concurrent.futures import ThreadPoolExecutor
    for before,after in ((broken,good),(good,broken)):
        snapshot, release = threading.Event(), threading.Event()
        def loaded():
            snapshot.set()
            assert release.wait(3)
            return True
        settle([before])
        svc.loaded = loaded
        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(gauges)
            try:
                assert snapshot.wait(3) and not svc.status_lock.locked()
                settle([after])
            finally:
                release.set()
            assert future.result(timeout=3) == (both if before is good else {})
        svc.loaded = lambda:True
        assert gauges() == (both if after is good else {})


def segments(api):
    # Replay three reasoning segments with native hand-offs and a yielded
    # prefill. Check the exact Service._run increments on nonzero totals.
    first = Pipe(api)
    first.script('GEN',[first.peer('T 1',waiting=1),first.peer(done(1,finish='cancel',counts=(2,0)))])
    first.script('BGEN',['T 2',done(1,9,reused=8,counts=(1,0)),'BADM 0 1'],
                 ['BT 0 3','BDONE 0 2 stop 5 drafts=3:1'])
    second = Pipe(api,True)
    second.script('BGEN',[second.peer('PP 4 8',short=True),second.peer('YIELDED 0 4'),
                          done(0,finish='cancel',read=2,decode=0),'BADM 0 0'])
    second.script('BGEN',['T 4',done(1,reused=4),'BADM 0 1'],['BT 0 5','BDONE 0 2 stop 4 drafts=1:1'])
    third = Pipe(api).script('GEN',['T 6',done(1,finish='stop',counts=(4,0))])
    parts = [pipe.run()[2] for pipe in (first,second,third)]
    saved = [dict(p) for p in parts]
    totals = dict(drafts_offered=21,drafts_accepted=8)
    for i in (None,0,1,2):
        records = list(parts)
        if i is not None:
            records[i] = dict(records[i], drafts_offered=None)
        last = api.request_stats(records)
        assert [last[k] for k in ('generated','decode_ms','prompt_ms','prompt_read','reused')] == [6,17,16,6,2]
        timing = api.request_timings(8,6,last)
        exec(api.update, dict(t=totals,last=last))
        if i is None:
            assert (timing['draft_n'],timing['draft_n_accepted']) == (11,2)
        else:
            assert last['drafts_offered'] is last['drafts_accepted'] is None
            assert 'draft_n' not in timing and 'draft_n_accepted' not in timing
        # Existing cumulative fields sum reported requests only. An omitted
        # increment is not an assertion of zero work on the incomplete one.
        assert totals == dict(drafts_offered=32,drafts_accepted=10) and parts == saved


def quiet_cancel(api):
    f = Pipe(api, True)
    def quiet():
        f.cancel.set()
        raise queue.Empty
    f.script('BGEN',['T 5',done(1),'BADM 0 1'],[quiet,quiet,'BDONE 0 1 cancel 4 drafts=1:0'])
    commands, tokens, last, _, _ = f.run()
    assert tokens == [5,None,None] and commands[1:] == ['BSTOP 0\n']
    assert (last['generated'],last['decode_ms'],last['drafts_offered']) == (1,6,1)
    return commands


def handback_cancel(api):
    # Last points to the slot leg itself, not a fresh solo DONE: a client
    # leaves while a peer holds the control lines after the hand-back.
    f = Pipe(api, True, True)
    lock = f.e.ctl
    def acquire(timeout):
        if f.commands:
            assert not lock.locked()
            f.cancel.set()
            return False
        return lock.acquire(timeout=timeout)
    f.e.ctl = SimpleNamespace(acquire=acquire,release=lock.release,locked=lock.locked)
    f.script('BGEN',['T 5',done(1),'BADM 0 1'],[f.peer('BT 0 6'), 'BDONE 0 2 cancel 4 drafts=3:1'])
    commands, seen, last, _, _ = f.run()
    assert f.cancel.is_set()
    assert seen == [5,6] and len(commands) == 2 and commands[-1] == 'BSTOP 0\n'
    assert (last['generated'],last['decode_ms']) == ((2,6) if api.accounting else (4,12))
    assert (last['drafts_offered'],last['drafts_accepted']) == (3,1)
    return commands


def guard_view(api):
    # A changed view, even on the same generation, never belongs to an
    # earlier drain. Also veto the wrong terminal slot and replaced tables.
    n = 0
    for cont in (False,True):
        modes = ['record','generation','views','number','busy','releasing','claims','new-claim','front',
                 'queue','queues','held','cv','lines','short','eof','released','not-releasing']
        modes += ['late-table']
        if cont:
            modes += ['wrong-admission','extra-admission','bad-clock','bad-finish','bad-count','bad-extra','bad-read']
        for mode in modes:
            n += 1
            f = Pipe(api)
            e = f.e
            e.ctl.acquire()
            e.slot_busy[0] = True
            e.slot_claims.add(0)
            record = e.slot_live[0] = {'state':'reading'}
            if mode == 'late-table':
                e.slot_live.clear()
            timeouts = []
            e._end_out_of_step = lambda born, msg: timeouts.append(born)
            env = e._quarantine_control.__globals__
            old = env['threading']
            env['threading'] = f.local
            try:
                def terminal():
                    if mode == 'late-table':
                        e.slot_live.append(record)
                    if mode == 'record':
                        e.slot_live[0] = dict(record)
                    if mode == 'views':
                        e.slot_live = list(e.slot_live)
                    if mode == 'generation':
                        e.gen += 1
                        f.queues()
                        e.slot_live[0] = dict(record)
                        e.slot_busy[0] = True
                        e.slot_claims.add(0)
                    if mode in ('claims','releasing','busy','held'):
                        name = 'slot_'+mode
                        setattr(e,name,getattr(e,name).copy())
                    if mode == 'new-claim':
                        e.slot_claims.add(0)
                    if mode == 'released':
                        e.slot_busy[0] = False
                    if mode == 'not-releasing':
                        e.slot_releasing.discard(0)
                    if mode == 'queues':
                        e.slot_q = list(e.slot_q)
                    if mode == 'queue':
                        e.slot_q[0] = Lines()
                    if mode == 'cv':
                        e.slot_cv = threading.Condition()
                    if mode == 'lines':
                        e.lines = Lines()
                    if mode.startswith('bad-'):
                        return {'bad-clock':'BDONE 0 2 stop nan','bad-finish':'BDONE 0 2 none 2',
                                'bad-count':'BDONE 0 -1 stop 3','bad-extra':'BDONE 0 2 stop 1 drafts=0:1',
                                'bad-read':'BDONE 0 2 stop 1 read=inf'}[mode]
                    if mode == 'short':
                        return 'BDONE 0 2 stop' if cont else 'BADM 0'
                    if mode == 'front':
                        return 'BDONE 00 2 stop 1' if cont else 'BADM 0 0 extra'
                    if mode == 'eof':
                        return None
                    slot = int(mode == 'number')
                    return f'BDONE {slot} 2 stop 1' if cont else f'BADM {slot} 0'
                admission = {'wrong-admission':'BADM 1 1','extra-admission':'BADM 0 1 x'}.get(mode,'BADM 0 1')
                e.lines.put(admission if cont else terminal)
                if cont:
                    e.slot_q[0].put(terminal)
                e._quarantine_control('BADM', e.gen, e.lines, 0, True)
                while f.jobs:
                    f.jobs.pop(0)()
            finally:
                env['threading'] = old
            assert not e.ctl.locked() and e.slot_live[0] == record, (cont,mode)
            assert timeouts == ([1] if mode == 'eof' else [])
            if mode == 'generation':
                assert e.slot_busy[0] and e.slot_claims == {0}
    return n


def compare(old, new):
    assert old.keys() == new.keys()
    def other(x):
        return {k:v for k,v in (x or {}).items() if k not in (*COUNTS,'draft_n','draft_n_accepted')}
    for k, (commands, tokens, last, timing, held) in old.items():
        a,b,c,d,e = new[k]
        if k in ('quarantine','quarantine-ended'):
            assert last == {} and c == dict(generated=None,decode_ms=None,drafts_offered=None,drafts_accepted=None)
            assert (commands,tokens,timing,held) == (a,b,d,e)
        elif k == 'promote-None-(3, 1)':
            assert (last['reused'],last['prompt_read'],timing['cache_n']) == (11,1,11)
            assert c['reused'] is c.get('prompt_read') is None and 'cache_n' not in d and 'prompt_n' not in d
            assert d['predicted_ms'] == timing['predicted_ms'] == 36.5
            expected = dict(last,reused=None)
            del expected['prompt_read']
            assert (commands,tokens,other(expected),held) == (a,b,other(c),e)
        else:
            assert (commands,tokens,other(last),other(timing),held) == (a,b,other(c),other(d),e), k
    print('matching exchanges', len(old), 'commands', sum(len(x[0]) for x in old.values()))


def load(path):
    # Exact private build for CPython 3.10. No import by ambient search path.
    p = path.lstat()
    assert sys.version_info[:2] == (3,10) and path.resolve(strict=True) == path and stat.S_ISREG(p.st_mode)
    assert p.st_uid == path.parent.stat().st_uid == 1000 and p.st_nlink == 1
    assert not (p.st_mode | path.parent.stat().st_mode) & 0o077
    assert hashlib.sha256(path.read_bytes()).hexdigest() == '9385240f3cbe4d930bb68b538890ff98b59523059580a900cb0113bb9a3557ac'
    spec = importlib.util.spec_from_file_location('prompt_csv', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def serialize(api):
    ext, fast = api.prompt_csv, api._q4_line
    def stock(head, prompt):
        return f"{head} {','.join(str(int(t)) for t in prompt)}"
    for ids in [[],[0,-1],[1,True],[2**500],[1,248320],['1'],[1.5],(1,2),[0]*1048577]:
        assert ext.encode(ids) is ext.encode_line('GEN',ids) is None
        assert fast('GEN',ids,None) == stock('GEN',ids)
    for head in ['é','x'*65537,42]:
        assert ext.encode_line(head,IDS) is None and fast(head,IDS,None) == stock(head,IDS)
    for ids in [[None],['invalid']]:
        try:
            fast('GEN',ids,None)
        except (TypeError,ValueError):
            pass
        else:
            raise AssertionError('conversion error suppressed')
    rng = random.Random(74123)
    domain = list(range(248320))
    assert ext.encode(domain) == ','.join(map(str,domain))
    for head in ['GEN 42','BGEN 2 512','x'*65536]:
        assert ext.encode_line(head,domain) == stock(head,domain)
    for i in range(500):
        ids = rng.choices(domain,k=rng.randrange(1,1024))
        head = f'BGEN {i%4} 7 seed={i+1}'
        assert fast(head,ids,None) == stock(head,ids)
    for n in (3508,28588,131072,1048576):
        ids = rng.choices(domain,k=n)
        head = 'BGEN 0 192 temperature=1.0 top_p=0.95 top_k=20 seed=432'
        a, b = lambda:stock(head,ids), lambda:fast(head,ids,None)
        assert a() == b()
        timings = {a:[], b:[]}
        count = max(1,200000//n)
        for _ in range(3):
            for fn in (a,b,b,a):
                start = time.perf_counter_ns()
                for _ in range(count):
                    fn()
                timings[fn].append((time.perf_counter_ns()-start)/count/1e6)
        print('command only ms', n, *(round(median(timings[fn]),6) for fn in (a,b)))


def main(pr, core, base, engines, extension=None):
    if (not __debug__ or not sys.flags.isolated or not sys.flags.no_site or not sys.dont_write_bytecode or
            sys.platform != 'linux' or os.getuid() != 1000 or os.geteuid() != 1000 or
            os.getenv('CUDA_VISIBLE_DEVICES') != '' or os.getenv('NVIDIA_VISIBLE_DEVICES') != 'void' or
            resource.getrlimit(resource.RLIMIT_CORE)[0] or socket.if_nameindex() != [(1, 'lo')] or
            any(k.startswith('STRATA_') for k in os.environ)):
        raise RuntimeError('Need python3 -ISB, UID 1000, GPU-hidden offline namespace, cores disabled')
    def deny(event, args):
        if event.startswith(('socket.', 'subprocess.', 'os.exec', 'os.spawn', 'os.fork', 'os.system')):
            raise AssertionError('external operation: '+event)
    sys.addaudithook(deny)
    inputs = (overlay.final_server(pr.read_bytes()), core.read_bytes(), base.read_bytes())
    engines = sessions.patched(sessions.ARCH, engines.read_bytes())
    for i in range(3):
        broken = list(inputs)
        broken[i] += b' '
        try:
            front74.render(*broken, accounting=True)
        except ValueError:
            continue
        raise AssertionError('changed input accepted')
    old, new = bind(inputs,engines), bind(inputs,engines,True)
    original, corrected = cases(old), cases(new)
    compare(original, corrected)
    visual = bind(inputs,engines,view=True)
    assert cases(visual) == original
    viewed = bind(inputs,engines,True,view=True)
    assert cases(viewed) == corrected
    assert slot_policy(old) == slot_policy(new) == slot_policy(visual) == slot_policy(viewed)
    print('numeric INFO, 16 busy masks, four concurrent readers and out-of-order releases: 0 2 1 3 -> 2')
    checks = guard_view(viewed)
    assert checks == guard_view(visual) == 45
    for api in (visual,viewed):
        f = Pipe(api,True).script('BGEN',['T 9','DONE 1 8 0.5 nan cancel 0 0 0','BADM 0 0'])
        f.e.DRAIN_TIMEOUT_S = 0
        assert f.run(close=1,pending=True)[1] == [9]
    print('delayed BADM 0 and BADM 1 + BDONE: released view reading -> idle;', checks, 'ownership checks')
    assert quiet_cancel(old) == quiet_cancel(new)
    segments(new)
    print('quiet cancellation, three segments, known-only totals and incomplete reports passed')
    assert handback_cancel(old) == handback_cancel(new)
    print('handback with cancelled wait: 4/12 -> 2/6 tokens/ms (no second DONE)')
    isolation(old)
    isolation(new)
    bad_records(new)
    terminals(new)
    for api in (new,viewed):
        next_exchange(api)
        priority(api)
        first_read(api)
        read_edges(api)
        yield_markers(api)
        clocks(api)
    print('YIELDED slot, offset, repeated, truncated, late and overlong marker checks and STOP drains passed')
    assert other_routes(old) == other_routes(new) == other_routes(viewed)
    print('yield continuity, nonfinite partial reads, conflicting headers and raw handler compatibility passed')
    print('same-engine next replies, closure priority, partial clocks, history, OpenAI usage and concurrent scrape windows passed')
    assert pending_solo(old) == pending_solo(new) == pending_solo(viewed)
    print('delayed solo and hand-back, malformed terminal and STOP drains passed')
    key = 'promote-(3, 1)-(0, 0)'
    for rows in (original,corrected):
        stats = rows[key][2]
        print('3/1 then 0/0: offered accepted generated ms', *(stats[k] for k in (*COUNTS,'generated','decode_ms')))
    if extension:
        ext = load(extension)
        for view in (False,True):
            both = bind(inputs,engines,True,ext,view)
            assert cases(bind(inputs,engines,False,ext,view)) == original and cases(both) == corrected
        serialize(both)
    print('PASS',sys.version.split()[0], 'pinned frontend CPU replay; no engine or inference')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
