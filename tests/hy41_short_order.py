"""CPU-only two-slot admission experiment. Count work, never estimate GPU timings.

Compare the two reviewed schedulers and a disposable overlay. In deterministic
mode replace only the input queue: one dot terminates a poll, not a request.
Use the original asynchronous queue for the independent protocol regressions.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from unittest.mock import patch

import hy41_combined as combined
import hy41_strata_dual as dual
from hy41_combined import c, source, require, sha

ORDER = dual.KIT.parent / 'hy41-order' / 'order.patch'
CHANGED = 'be634647d9fd23e05fd5420354c27f3dde6e32c3c8a5f7e81b82a5d5e0697bff'
POLL = '''class Lines {
public:
    static std::shared_ptr<Lines> start() {
        std::fputs("start\\n", stderr);
        return std::make_shared<Lines>();
    }
    bool eof() const { return std::feof(stdin); }
    bool next(std::string& out) {
        out.clear();
        for (;;) {
            int ch = std::fgetc(stdin);
            if (ch == EOF) std::abort();
            if (ch == '\\n') break;
            out.push_back(static_cast<char>(ch));
        }
        if (out != ".") return true;
        std::fputs("poll\\n", stderr);
        return false;
    }
    bool try_next(std::string& out) { return next(out); }
};
'''


def build(tree, dest, *, order=False, polls=True):
    original = dual.compile_fixture
    dest.mkdir()
    native = tree / source.NATIVE

    def overlay(folder, stage):
        require(folder == native and stage == dest, 'wrong fixture directory')
        copy = stage / 'overlay'
        copy.mkdir()
        for name in ('gsq_dual.inc', 'serve.cpp', 'main.cpp', 'gsq_turn.inc', 'gsq_replay.inc'):
            if (native / name).exists():
                shutil.copyfile(native / name, copy / name)
        if order:
            source.apply(copy, ORDER)
            require(sha(copy / 'gsq_dual.inc') == CHANGED, 'unexpected order delta')
        if polls:
            file = copy / 'serve.cpp'
            text = file.read_text()
            file.write_text(text[:text.index('class Lines {')] + POLL + text[text.index('double ms_since('):])
        return original(copy, stage)

    # compile_mock still authenticates the source and the CPU substitutes before overlay().
    with patch.object(dual, 'compile_fixture', overlay):
        return dual.compile_mock(native, dest)


def command(b, tag, n, cap, cache=False):
    return f'BGEN {b} {cap} cache_prompt={int(cache)} seed=921 temperature=0 ' + ','.join([str(tag)] * n)


def run(exe, turns):
    lines = [s for actions in turns for s in (*actions, '.')]
    env = dict(os.environ, MOCK_GSQ_CHUNK='32', MOCK_GSQ_TRACE='1', TURN_FAST_FIXTURE='1')
    p = subprocess.run([exe], input='\n'.join([*lines, 'QUIT', '']), check=True, timeout=10,
                       text=True, capture_output=True, env=env)
    output = [s.split() for s in p.stdout.splitlines()]
    require('batch_slots=2' in output[0] and output[1] == ['READY', '1048576', 'stop'], 'bad startup')
    trace = p.stderr.splitlines()
    require(trace.count('start') == 1, 'missing end of primer')
    ticks = []
    for line in trace[trace.index('start') + 1:]:
        if line == 'poll':
            ticks.append([])
        else:
            ticks[-1].append(tuple(map(int, line.split())))
    require(len(ticks) == len(turns) and all(1 <= len(t) <= 2 and len({s[0] for s in t}) == len(t)
                                           for t in ticks), 'skipped pass, repeated slot or unexpected work')
    events = output[2:]
    require(all(f[0] in {'DONE', 'RESUME', 'BADM', 'BT', 'BDONE'} for f in events) and
            [int(f[1]) for f in events if f[0] == 'BT'] == [s[0] for t in ticks for s in t if s[3]],
            'output differs from forward calls')
    return ticks, events


def pair(exe, lengths, lead, skew, cap=128, *, reordered=False):
    turns = [[] for _ in range(max((n+31)//32 + cap-1 + (skew if b != lead else 0)
                                    for b, n in enumerate(lengths)))]
    tags = (31, 41)
    for b in (lead, 1-lead):
        turns[0 if b == lead else skew].append(command(b, tags[b], lengths[b], cap))
    ticks, events = run(exe, turns)
    order = [1, 0] if reordered else [0, 1]
    joint = [[step[0] for step in t] for t in ticks if len(t) == 2]
    require(joint and all(pair_order == order for pair_order in joint), 'unexpected joint pass order')
    admitted, done, counts, overlap = [], set(), [0, 0], [0, 0]
    for f in events:
        b = int(f[1])
        if f[0] == 'DONE':
            require(f[8] == '0', 'unrequested reuse')
        elif f[0] == 'BADM':
            require(f[2] == '1' and b not in admitted, 'bad admission')
            admitted.append(b)
        elif f[0] == 'BT':
            require(b in admitted and b not in done and int(f[2]) == tags[b], 'crossed streams')
            if counts[b] and 0 < counts[1-b] < cap:
                overlap[b] += 1
            counts[b] += 1
        else:
            stats = dict(s.split('=') for s in f[5:])
            require(f[0] == 'BDONE' and b not in done and f[3] == 'length' and int(f[2]) == counts[b] == cap and
                    stats['gsq_cold'] == stats['gsq_greedy921'] == '1' and stats['gsq_ignore'] == '0' and
                    int(stats['gsq_overlap']) == overlap[b] > 0, 'wrong completion or missing overlap')
            done.add(b)
    require(admitted == [lead, 1-lead] and done == {0, 1} and sum(f[0] == 'DONE' for f in events) == 2,
            'lost request')
    flat = [s for tick in ticks for s in tick]
    first, gaps = [], []
    for b, n in enumerate(lengths):
        reads = [(i, min(n-i, 32), int(i+32 >= n)) for i in range(0, n, 32)]
        decode = [(n+i, 1, 1) for i in range(cap-1)]
        require([s[1:] for s in flat if s[0] == b] == reads + decode, 'changed work or geometry')
        require([i for i, tick in enumerate(ticks) if any(s[0] == b for s in tick)] ==
                list(range(0 if b == lead else skew, len(reads)+len(decode)+(0 if b == lead else skew))),
                'slot missed its turn')
        at = [i for i, s in enumerate(flat) if s[0] == b and s[3]]
        first.append(at[0]+1)
        gaps.append([width for j, pos, width, _ in flat[at[0]+1:at[-1]] if j != b and pos < lengths[j]])
    return ticks, first, gaps


def reset(exe):
    # Cancel either slot after the reordered pass. Its replacement must see
    # the normal 0,1 order, even when admitted in the same poll as BSTOP.
    for b in (0, 1):
        turns = [[command(0, 31, 45, 8)], [command(1, 41, 47, 8)],
                 [f'BSTOP {b}', command(b, 55, 47, 8)], *([[]] * 8)]
        ticks, events = run(exe, turns)
        require([s[0] for s in ticks[1]] == [1, 0] and [s[0] for s in ticks[2]] == [0, 1], 'stale order')
        ends = [f[1:4] for f in events if f[0] == 'BDONE']
        require(ends == [[str(b), str(1-b), 'cancel'], [str(1-b), '8', 'length'], [str(b), '8', 'length']] and
                [int(f[2]) for f in events if f[:2] == ['BT', str(b)]] == [31] * (1-b) + [55]*8,
                'wrong cancellation or stale tokens')
    # An exact cached prefix of one tile is not a fresh two-tile read.
    turns = [[command(0, 31, 32, 1, True)], [command(0, 31, 45, 4, True), command(1, 41, 47, 4)],
             [], [], [], []]
    ticks, events = run(exe, turns)
    require(ticks[1] == [(0, 32, 13, 1), (1, 0, 32, 0)] and events.count(['RESUME', '32']) == 1 and
            [f[1:4] for f in events if f[0] == 'BDONE'] == [['0', '1', 'length'], ['0', '4', 'length'],
                                                         ['1', '4', 'length']], 'changed cached routing')
    print('ORDER_RESET_OK both cancellations, same-poll replacements and exact cache')


def compare(tuned, combined_tree, tmp):
    for tree, pin in ((tuned, source.BASE), (combined_tree, combined.TREE)):
        require(source.inventory(c.manifest(tree)) == pin, 'unreviewed tree')
    a = build(tuned, tmp / 'tuned')
    b = build(combined_tree, tmp / 'combined')
    new = build(combined_tree, tmp / 'order', order=True)
    for lengths in ((45, 47), (47, 45)):
        for lead in (0, 1):
            for skew in (0, 1, 2, 9):
                prior = pair(a, lengths, lead, skew)
                old = pair(b, lengths, lead, skew)
                changed = pair(new, lengths, lead, skew, reordered=skew == 1 and lead == 0)
                require(prior == old and sum(map(len, old[0])) == 258, 'unmatched baselines')
                if skew == 1 and lead == 0:
                    require(old[1:] == ([2, 5], [[32, lengths[1]-32], []]) and
                            changed[1:] == ([3, 4], [[lengths[1]-32], []]), 'unexpected trade-off')
                else:
                    require(old == changed, 'changed another phase')
                print('ORDER_CASE', lengths, lead, skew, 'first calls / peer tiles', old[1:], changed[1:])
    for pair_sizes in ((32, 47), (45, 32), (33, 64), (64, 33), (65, 47), (47, 65), (384, 45), (45, 384)):
        before = pair(b, pair_sizes, 0, 1, 24)
        eligible = all(32 < n <= 64 for n in pair_sizes)
        after = pair(new, pair_sizes, 0, 1, 24, reordered=eligible)
        require((before != after) == eligible, 'two-tile bounds')
    reset(new)
    print('ORDER_MATCHED_OK 16 admission cells x 3 arms, 258 calls each; 8 additional size controls')
    # Real asynchronous queue, no dot script. Exercise checkpoint, fault,
    # cancellation, image and long joining-read regressions as well.
    from hy41_strata_followup import protocol
    from hy41_strata_tune import observe
    prior = build(tuned, tmp / 'async-tuned', polls=False)
    native = build(combined_tree, tmp / 'async', order=True, polls=False)
    protocol(native, preflight=True)
    for short in (0, 1):
        observe(prior, 32, short, join_stride=4)
        observe(native, 32, short, join_stride=4, replay=True)
    print('ORDER_CPU_OK: synthetic decisions only; no GPU timing or inference')


if __name__ == '__main__':
    c.offline()
    parser = argparse.ArgumentParser(description=__doc__)
    for n in ('tuned', 'combined'):
        parser.add_argument(n, type=lambda s: Path(s).resolve(strict=True))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        compare(args.tuned, args.combined, Path(folder))
