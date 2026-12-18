"""CPU-only checks for bounded Nano95 tuning evidence and exact cold-request guards."""
import contextlib
import io
import json
import unittest
from unittest.mock import MagicMock, patch

from nano95_live_client import MODEL

import nano95_scale_client as scale
import nano95_tune_client as tune


class FakeClient:
    def __init__(self, raw=41053, actual=41068, cache=0, text='732618 519064 681357 908243'):
        self.raw = raw
        self.actual = actual
        self.cache = cache
        self.text = text
        self.posted = 0

    def obj(self, path, data, timeout=20):
        assert path == '/tokenize' and data['add_special'] is False and data['parse_special'] is False
        return {'tokens': [1] * self.raw}

    def chat(self, prompt, *, cap, stream, reasoning_effort, deadline):
        assert cap == 192 and stream and reasoning_effort == 'low' and deadline > 0
        self.posted += 1
        return {'content': self.text, 'finish': 'stop', 'usage': {'prompt_tokens': self.actual, 'completion_tokens': 24},
                'timings': {'prompt_n': self.actual, 'cache_n': self.cache, 'prompt_per_second': 1360, 'predicted_per_second': 80},
                'wall_s': 30.5, 'ttft_s': 30.2}


class CapacityClient(unittest.TestCase):
    def test_fixed_fixture_four_keys_are_deterministic_and_order_is_graded(self):
        a = tune.corpus('cold41k')
        self.assertEqual(a, tune.corpus('cold41k'))
        self.assertTrue(tune.cold(FakeClient(), 'cold41k', tune.CTX128)['pass'])
        wrong = FakeClient(text='519064 732618 681357 908243')
        out = tune.cold(wrong, 'cold41k', tune.CTX128)
        self.assertFalse(out['pass'])
        self.assertEqual(out['matches'], 2)

    def test_oversize_is_rejected_before_generation(self):
        c = FakeClient(raw=147269)
        with self.assertRaisesRegex(RuntimeError, 'pre-count'):
            tune.cold(c, 'over128k', tune.CTX128)
        self.assertEqual(c.posted, 0)

    def test_cached_or_truncated_requests_do_not_count_as_cold(self):
        for c in (FakeClient(cache=3), FakeClient(actual=38000)):
            with self.subTest(c=c), self.assertRaisesRegex(RuntimeError, 'truncation or cache reuse'):
                tune.cold(c, 'cold41k', tune.CTX128)

    def test_restored_lan_proofs_are_a_dict_in_the_output_envelope(self):
        client = MagicMock()
        client.chat.side_effect = [
            {'content': '63', 'reasoning': 'fixture only', 'finish': 'stop'},
            {'model': MODEL, 'choices': [{'finish_reason': 'stop', 'message': {'content': 'red blue'}}]},
        ]
        args = ['nano95_scale_client.py', '--lan', '--mode', 'lan-smoke', '--context', '131072', '--proposals', '0']
        out = io.StringIO()
        with patch('sys.argv', args), patch.object(scale, 'API', return_value=client), contextlib.redirect_stdout(out):
            scale.main()
        self.assertTrue(json.loads(out.getvalue())['lan_smoke']['key_free'])
        self.assertEqual(client.chat.call_count, 2)

    def test_no_unbounded_lan_or_mtp_high_context_in_client(self):
        for args in (['--lan', '--mode', 'compare', '--context', '1048576', '--proposals', '0'],
                     ['--mode', 'compare', '--context', '1048576', '--proposals', '3'],
                     ['--mode', 'over256k', '--context', '262144', '--proposals', '0']):
            with self.subTest(args=args), patch('sys.argv', ['nano95_scale_client.py', *args]), \
                    patch.object(scale, 'API') as api, self.assertRaises(RuntimeError):
                scale.main()
            api.assert_not_called()


if __name__ == '__main__':
    unittest.main()
