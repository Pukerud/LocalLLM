"""Screen HY4 block placements with header arithmetic only. No launcher, CUDA or settings output.

Keep four devices, all whole expert blocks, both contexts and the 5 GiB primary
budget. Hold all non-expert memory fixed at the historical *per-card* high-water
marks. The result is a shortlist, not a fit proof, speed prediction or override.
"""
import argparse
from itertools import combinations, permutations
import json
from pathlib import Path
import sys

from hy41_strata_dual import KIT, placement, require
sys.path.insert(0, str(KIT))
import candidate as c


def screen(tree, header):
    c.offline()
    old, size = placement(tree / 'engine/src/hy4flash_gguf', header)
    evidence = json.loads((c.ROOT / 'results/hy41-strata-lan-20261229.json').read_bytes())
    recipe = c.recipe(32)
    start = recipe['expert_payload_mib']
    primary_cap = 1024 * int(recipe['native_args'][recipe['native_args'].index('--expert-vram') + 1])
    physical = evidence['loopback']['groups_and_benchmarks_min_vram_free_mib']
    free = [physical[i] for i in (0, 1, 3, 2)]
    require(evidence['release']['inventory_sha256'] == '1f1905f4142afd15f1b737f52b0c8efabfd8828f4d31289bc991a46bbbe1e8a3'
            and free == [6970, 5184, 5261, 5264] and primary_cap == 5120 and old.count(0) == 4 and
            sum(size) == sum(start) == 58581 and recipe['min_free_vram_mib'] == 4096, 'incompatible baseline')
    # Block zero is dense. Five routed blocks do not fit even at the lightest size.
    blocks = range(1, 42)
    local = [i for i in blocks if not old[i]]
    remote = [i for i in blocks if old[i]]
    direct = start[0] + min(size[i] for i in remote)
    require(direct > primary_cap and 5 * min(size[1:]) > primary_cap, 'revisit the search bounds')
    require(sum(size) > primary_cap + 2 * (24576 - recipe['min_free_vram_mib']),
            'revisit four-device lower bound')
    print('PRIMARY_MIB', primary_cap, 'cheapest direct addition', direct, 'min five', 5 * min(size[1:]))
    best = {}
    counts = {}
    def evaluate(group, loads, moves):
        counts[group] = counts.get(group, 0) + 1
        remaining = tuple(f + s - n for f, s, n in zip(free, start, loads))
        if loads[0] > primary_cap or min(remaining) < recipe['min_free_vram_mib']:
            return
        # Maximize worst estimated headroom; tie-break on remaining cards,
        # then keep the first deterministic assignment in enumeration order.
        key = tuple(sorted(remaining))
        if group not in best or key > best[group][0]:
            best[group] = key, tuple(loads), remaining, moves

    # Qwen-style contiguous ranges, all orders; still a primary + peers, not a pipeline.
    prefix = [0]
    for amount in size[1:]:
        prefix.append(prefix[-1] + amount)
    for cuts in combinations(range(1, 41), 3):
        spans = list(zip((0, *cuts), (*cuts, 41)))
        part = [prefix[b] - prefix[a] for a, b in spans]
        for order in permutations(range(4)):
            begin, end = spans[order.index(0)]
            if end - begin != 4:
                continue
            loads = [0] * 4
            for owner, amount in zip(order, part):
                loads[owner] = amount
            evaluate('contiguous4', loads, (cuts, order))
    # One move cannot fit. Enumerate every 3-change route to 4 primary blocks
    # plus those routes with one or two distinct additional peer transfers.
    transfers = [(i, dst) for i in remote for dst in (1, 2, 3) if old[i] != dst]
    for remove in local:
        for a, b in combinations(remote, 2):
            for receiver in (1, 2, 3):
                loads = start.copy()
                moves = ((remove, receiver), (a, 0), (b, 0))
                for i, dst in moves:
                    loads[old[i]] -= size[i]
                    loads[dst] += size[i]
                evaluate('three_moves', loads, moves)
                if loads[0] > primary_cap:
                    continue
                for i, dst in transfers:
                    if i in (a, b):
                        continue
                    extra = loads.copy()
                    extra[old[i]] -= size[i]
                    extra[dst] += size[i]
                    evaluate('four_moves', extra, moves + ((i, dst),))
                    for j, other in transfers:
                        if j <= i or j in (a, b):
                            continue
                        final = extra.copy()
                        final[old[j]] -= size[j]
                        final[other] += size[j]
                        evaluate('five_moves', final, moves + ((i, dst), (j, other)))
    for name, n in counts.items():
        if name not in best:
            print(name, n, 'no payload-only fit')
            continue
        key, loads, remaining, moves = best[name]
        require(sum(loads) == sum(size) and sum(free) == sum(remaining), 'lost expert bytes')
        print(name, n, 'logical MiB', loads, 'estimated free', remaining, 'assignment', moves)
    print('HEADER_SCREEN_OK: no device or allocator probe; unchanged production layout')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('tree', 'header'):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    screen(a.tree, a.header)
