"""Multi-turn text client for the trusted-LAN HY4 GSQ server. No logs or retries.

By default only visible messages go back on the wire. In High, --exact-history
also keeps the model's streamed reasoning in memory and sends it back to the
same LAN server. This changes subsequent input and consumes context. No TLS.
"""
import argparse
from http.client import HTTPConnection, HTTPException
import json
import math
from pathlib import Path
import secrets
import sys
import time

HOST = '192.168.1.69'
PORT = 8080
MODEL = 'hy4.1-flash-gsq-rco-q3_k_s-gcsa'


def require(ok):
    if not ok:
        raise ValueError('Unexpected HY4 response; no history appended')


def events(payload, timeout):
    # Fixed origin. No proxy, redirects, keys, remote media, tools or retry.
    conn = HTTPConnection(HOST, PORT, timeout=timeout)
    try:
        conn.request('POST', '/v1/chat/completions', json.dumps(payload, separators=(',', ':')),
                     {'Content-Type': 'application/json', 'Connection': 'close'})
        r = conn.getresponse()
        if r.status != 200:
            raise HTTPException(f'HTTP {r.status}')
        require('text/event-stream' in r.getheader('Content-Type', ''))
        while True:
            line = r.readline(1 << 20)
            require(line and line.endswith(b'\n'))
            if not line.startswith(b'data:'):
                continue
            data = line[5:].strip()
            if data == b'[DONE]':
                return
            yield json.loads(data)
    finally:
        conn.close()


def _turn(payload, write, *, timeout=900, exact_history=False):
    """Return the assistant message for this conversation only, and numeric metrics."""
    if exact_history:
        options = payload['chat_template_kwargs']
        require(options.get('preserved_thinking') is True and options.get('reasoning_effort') == 'high')
    start = time.monotonic()
    first = visible = usage = timing = finish = None
    text, history = [], []
    source = events(payload, timeout)
    try:
        for event in source:
            now = time.monotonic()
            require('error' not in event and event.get('model') == MODEL and now - start < timeout)
            if 'usage' in event and event['usage'] is not None:
                require(usage is None)
                usage = event['usage']
            if event.get('timings') is not None:
                require(timing is None)
                timing = event['timings']
            for choice in event.get('choices', []):
                delta = choice['delta']
                require(finish is None and choice['index'] == 0 and not delta.get('tool_calls'))
                part = delta.get('content') or ''
                extra = delta.get('reasoning_content') or ''
                require(isinstance(part, str) and isinstance(extra, str))
                if first is None and (part or extra):
                    first = now - start
                if exact_history and extra:
                    history.append(extra)
                if part:
                    if visible is None:
                        visible = now - start
                    text.append(part)
                    write(part)
                finish = choice.get('finish_reason')
    finally:
        source.close()
    wall = time.monotonic() - start
    require(usage and timing and text and finish == 'stop' and wall < timeout)
    native = timing['gsq']
    cached = usage['prompt_tokens_details']['cached_tokens']
    total = usage['prompt_tokens']
    generated = usage['completion_tokens']
    thinking = usage['completion_tokens_details']['reasoning_tokens']
    require(all(type(n) is int for n in (total, cached, generated, thinking, timing['prompt_n'], timing['cache_n'],
                                        timing['predicted_n'], native['emissions'], native['overlap_steps'],
                                        native['slot'], native['cold'], native['greedy921'], native['ignore_eos'])) and
            all(native[k] in (0, 1) for k in ('slot', 'cold', 'greedy921', 'ignore_eos')) and
            all(type(ms) in (int, float) and math.isfinite(ms) and ms >= 0
                for ms in (timing['prompt_ms'], native['interval_ms'])) and
            0 <= cached == timing['cache_n'] < total == cached + timing['prompt_n'] and
            0 <= thinking <= generated and 0 <= native['overlap_steps'] < generated and
            generated == native['emissions'] == timing['predicted_n'] and native['finish'] == finish)
    message = {'role': 'assistant', 'content': ''.join(text)}
    if history:
        # Never trim, insert tags, reconstruct or print a prior reasoning field.
        message['reasoning_content'] = ''.join(history)
    return message, dict(total=total, cached=cached, read=total - cached, output=generated, reasoning=thinking,
                         ttft_s=first, visible_s=visible, wall_s=wall, prompt_ms=timing['prompt_ms'],
                         slot=native['slot'], interval_ms=native['interval_ms'], cold=native['cold'],
                         greedy921=native['greedy921'], ignore_eos=native['ignore_eos'], overlap=native['overlap_steps'])


class Chat:
    def __init__(self, *, effort='high', preserve=False, exact_history=False, fast=False):
        if effort not in ('high', 'off') or ((preserve or exact_history) and effort != 'high'):
            raise ValueError('Use preserved thinking with High only')
        # Keep library callers on the server's sampling policy unless requested.
        self._sampling = dict(temperature=0.9, top_p=1.0, top_k=64) if fast else {}
        self._exact_history = exact_history
        self._scope = secrets.token_hex(24)
        self._history = []
        self._options = {'reasoning_effort': 'high' if effort == 'high' else 'no_think'}
        if preserve or exact_history:
            self._options['preserved_thinking'] = True

    def _request(self, question):
        if not question.strip():
            raise ValueError('Expected a question')
        return dict(model=MODEL, conversation_id=self._scope, cache_prompt=True, **self._sampling,
                    chat_template_kwargs=dict(self._options), stream=True, stream_options={'include_usage': True},
                    messages=[*(dict(m) for m in self._history), {'role': 'user', 'content': question}])

    def ask(self, question, write):
        payload = self._request(question)
        message, stats = _turn(payload, write, exact_history=self._exact_history)
        self._history = [*payload['messages'], message]
        return stats


def display(text):
    # Never interpret model output as terminal escape codes.
    print(''.join(c for c in text if c.isprintable() or c in '\n\t'), end='', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--document', type=Path, help='send this UTF-8 text file as part of the first question')
    p.add_argument('--effort', choices=('high', 'off'), default='high')
    p.add_argument('--model-sampling', action='store_true',
                   help='use server sampling instead of the faster top-64 candidate limit')
    opt = p.add_mutually_exclusive_group()
    opt.add_argument('--preserve-thinking', action='store_true', help='ask for server-side reasoning history in High')
    opt.add_argument('--exact-history', action='store_true', help='retain and resend streamed reasoning in High')
    a = p.parse_args()
    if a.effort == 'off' and (a.preserve_thinking or a.exact_history):
        p.error('history options require High')
    chat = Chat(effort=a.effort, preserve=a.preserve_thinking, exact_history=a.exact_history,
                fast=not a.model_sampling)
    sampling = 'server sampling' if a.model_sampling else 'fast sampling (top 64)'
    if a.exact_history:
        print('High history: resending the model’s reasoning to this server over plaintext HTTP.', file=sys.stderr)
    print(f'Trusted LAN only: http://{HOST}:{PORT} · {a.effort} · {sampling} · /quit to exit', file=sys.stderr)
    try:
        if a.document and (a.document.is_symlink() or not a.document.is_file()):
            p.error('expected a regular text file')
        prefix = a.document.read_text(encoding='utf-8') + '\n\n' if a.document else ''
        while True:
            q = input('> ')
            if q.strip() == '/quit':
                return
            if not q.strip():
                continue
            row = chat.ask(prefix + q, display)
            prefix = ''
            rate = ''
            if row['output'] > 1 and row['interval_ms'] > 0:
                rate = f" · {(row['output'] - 1) * 1000 / row['interval_ms']:.2f} tok/s decode"
            print(f"\n{row['cached']:,} cached / {row['read']:,} read · visible {row['visible_s']:.2f}s · "
                  f"total {row['wall_s']:.2f}s{rate}", file=sys.stderr)
    except (EOFError, KeyboardInterrupt):
        return
    except (OSError, ValueError, KeyError, TypeError, AttributeError, HTTPException) as exc:
        raise SystemExit(f'Chat interrupted ({type(exc).__name__}); no retry.') from None


if __name__ == '__main__':
    main()
