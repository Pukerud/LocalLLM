"""In-memory HY4 client and matched document test protocol. No sockets or weights."""
from io import BytesIO
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hy41_document as doc
import hy41_chat as chat


def chunks():
    def chunk(delta, finish=None):
        return dict(model=chat.MODEL, choices=[dict(index=0, delta=delta, finish_reason=finish)])
    end = chunk({}, 'stop')
    end['timings'] = dict(prompt_n=24, cache_n=12000, predicted_n=4, prompt_ms=100,
                          gsq=dict(slot=0, emissions=4, interval_ms=66, overlap_steps=0, cold=0,
                                   ignore_eos=0, greedy921=1, finish='stop'))
    usage = dict(prompt_tokens=12024, completion_tokens=4, prompt_tokens_details=dict(cached_tokens=12000),
                 completion_tokens_details=dict(reasoning_tokens=1))
    return [chunk({'reasoning_content': 'private'}), chunk({'content': '  visible\n'}), end,
            dict(model=chat.MODEL, choices=[], usage=usage)]


def wire(data, *, done=True):
    body = b': keep-alive\n\n' + b''.join(b'data: ' + json.dumps(x).encode() + b'\n\n' for x in data)
    stream = BytesIO(body + (b'data: [DONE]\n\n' if done else b''))
    stream.status = 200
    stream.getheader = lambda *a: 'text/event-stream'
    return stream


class ChatTests(unittest.TestCase):
    def test_scope_visible_only_and_exact_spacing(self):
        c = chat.Chat(effort='high', preserve=True)
        original = c._request('one')
        output = []
        with patch.object(chat, 'HTTPConnection') as connection:
            connection.return_value.getresponse.return_value = wire(chunks())
            stats = c.ask('one', output.append)
            connection.return_value.close.assert_called_once_with()
            self.assertEqual(json.loads(connection.return_value.request.call_args.args[2]), original)
        self.assertEqual(output, ['  visible\n'])
        follow = c._request('two')
        self.assertEqual(follow['messages'][1], dict(role='assistant', content=output[0]))
        self.assertNotIn('private', json.dumps([follow, stats]))
        self.assertEqual(follow['conversation_id'], original['conversation_id'])
        self.assertNotEqual(chat.Chat()._request('one')['conversation_id'], original['conversation_id'])
        self.assertEqual(follow['chat_template_kwargs'], dict(reasoning_effort='high', preserved_thinking=True))
        self.assertEqual((stats['read'], stats['cached'], stats['output']), (24, 12000, 4))
        self.assertLessEqual(stats['ttft_s'], stats['visible_s'])
        with self.assertRaises(ValueError):
            chat.Chat(effort='off', preserve=True)

    def test_opt_in_exact_history_is_private_to_one_chat(self):
        c = chat.Chat(exact_history=True)
        data = chunks()
        data[0]['choices'][0]['delta']['reasoning_content'] = '  private\n\n'
        output = []
        with patch.object(chat, 'HTTPConnection') as conn:
            conn.return_value.getresponse.side_effect = [wire(data), wire(chunks())]
            stats = c.ask('one', output.append)
            c.ask('two', output.append)
            sent = json.loads(conn.return_value.request.call_args.args[2])
        self.assertEqual(sent['messages'][1]['reasoning_content'], '  private\n\n')
        self.assertTrue(sent['chat_template_kwargs']['preserved_thinking'])
        self.assertNotIn('private', json.dumps([output, stats, chat.Chat()._request('one')]))
        with self.assertRaises(ValueError):
            chat.Chat(effort='off', exact_history=True)

    def test_incomplete_invalid_and_inconsistent_counters(self):
        for fault in ('eof', 'wrong_model', 'missing_usage', 'error', 'length', 'cached', 'nonfinite', 'tools', 'duplicate'):
            seq = chunks()
            if fault == 'wrong_model': seq[0]['model'] = 'other'
            if fault == 'missing_usage': seq.pop()
            if fault == 'error': seq.insert(1, {'error': 'failed'})
            if fault == 'length': seq[-2]['choices'][0]['finish_reason'] = 'length'
            if fault == 'cached': seq[-2]['timings']['cache_n'] -= 1
            if fault == 'nonfinite': seq[-2]['timings']['gsq']['interval_ms'] = float('nan')
            if fault == 'tools': seq[0]['choices'][0]['delta']['tool_calls'] = [{}]
            if fault == 'duplicate': seq.append(seq[-1])
            c = chat.Chat()
            with self.subTest(fault=fault), patch.object(chat, 'HTTPConnection') as connection:
                connection.return_value.getresponse.return_value = wire(seq, done=fault != 'eof')
                with self.assertRaises(ValueError):
                    c.ask('one', lambda *_: None)
                connection.assert_called_once()
                self.assertEqual(len(c._request('two')['messages']), 1)

    def test_live_scorer_rejects_partial_prefix(self):
        # Synthetic turn checkpoints have their own fixture, not the live rule.
        pair = dict(setup=dict(total=14361, output=7), warm=dict(cached=14336))
        with patch.object(doc, '_triplet', return_value=pair):
            with self.assertRaises(ValueError):
                doc.dialogue('high_exact', None)

    def test_pair_same_new_question_and_retained_misses(self):
        pairs = []
        for i, mode in enumerate(doc.MODES + doc.EXACT):
            calls = []
            def send(body, *, exact_history):
                setup = not calls
                calls.append(body)
                cold = not body['cache_prompt']
                cached = 14003 if i > 1 and not setup and not cold else 0
                total = 14000 if setup else 14030
                answer = dict(role='assistant', content='10000000' if setup else '50000000')
                if exact_history:
                    answer['reasoning_content'] = '  private\n'
                return answer, dict(
                    cached=cached, read=total-cached, total=total, slot=0, output=4, cold=int(cold),
                    ttft_s=1, visible_s=2, wall_s=3, interval_ms=45, prompt_ms=800, greedy921=1,
                    ignore_eos=0, overlap=0, reasoning=int(mode != 'off'))
            with patch.object(doc.secrets, 'randbelow', return_value=0):
                pairs.append(doc.dialogue(mode, send))
            self.assertEqual(calls[2], dict(calls[1], cache_prompt=False))
            self.assertTrue(calls[1]['cache_prompt'])
            self.assertEqual(calls[1]['messages'][:1], calls[0]['messages'])
            self.assertEqual(len(calls[1]['messages']), 3)
            self.assertEqual('reasoning_content' in calls[1]['messages'][1], mode == 'high_exact')
            self.assertNotIn('private', json.dumps(pairs))
        for name, result in doc.summary(pairs).items():
            self.assertEqual(result['hits'], 3 if name == 'high_exact' else 2)
            self.assertEqual(result['wall_s']['median_paired_ratio'], 1)
        with self.assertRaises(ValueError):
            doc.summary(pairs[:-1])


if __name__ == '__main__':
    unittest.main()
