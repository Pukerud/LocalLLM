"""Qualification scorer only. No socket or inference."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hy41_combined_turns import dialogue


class TurnGate(unittest.TestCase):
    def sample(self, fault=None, paired=True):
        phases = []
        queries = []

        class Fixture:
            def chat(self, **data):
                queries.append(data)
                slot = int('20000123' in data['messages'][0]['content'])
                setup = len(data['messages']) == 1
                cold = not data['cache_prompt']
                n = 2685 if paired else 8691
                cached = 0 if cold or setup else (n - 1) // 32 * 32
                total = n + (0 if setup else 25)
                if not cold and not setup and fault == 'offset':
                    cached -= 32
                g = dict(slot=slot, cold=int(cold), ignore_eos=0, greedy921=1, finish='stop', emissions=55,
                         overlap_steps=int(paired), interval_ms=1000.)
                u = dict(prompt_tokens=total, completion_tokens=55, prompt_tokens_details={'cached_tokens': cached})
                t = dict(gsq=g, prompt_n=total - cached, cache_n=cached, predicted_n=55, prompt_ms=100.)
                if not cold and not setup:
                    if fault == 'slot':
                        g['slot'] ^= 1
                    if fault == 'type':
                        g['greedy921'] = True
                    if fault == 'count':
                        t['prompt_n'] += 1
                    if fault == 'finite':
                        t['prompt_ms'] = float('nan')
                    if fault == 'serial':
                        g['overlap_steps'] = 0
                return dict(timings=t, usage=u, content=str((1 if setup else 5) + slot) + '0000123',
                            reasoning='synthetic' if not cold or fault != 'parity' else 'different',
                            ttft_s=.1, wall_s=1.1, finish='stop')

        def run(*actions):
            phases.append(len(actions))
            return dict(peak=len(actions), rows=[a() for a in actions])

        report = dialogue(Fixture(), run, paired=paired, randbelow=lambda n: 123)
        self.assertEqual(phases, [2 if paired else 1] * 3)
        self.assertNotIn('synthetic', json.dumps(report))
        self.assertNotIn('10000123', json.dumps(report))
        for setup, warm, cold in zip(*[iter(queries[i:i+phases[0]]) for i in range(0, len(queries), phases[0])]):
            self.assertEqual(setup['conversation_id'], warm['conversation_id'])
            self.assertEqual(warm, dict(cold, cache_prompt=True))
            self.assertEqual(set(warm['messages'][1]), {'role', 'content'})

    def test_single_and_paired(self):
        self.sample(paired=False)
        self.sample()

    def test_fail_closed(self):
        for key in ('offset', 'slot', 'type', 'count', 'finite', 'serial', 'parity'):
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                self.sample(key)
