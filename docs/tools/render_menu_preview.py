#!/usr/bin/env python3
"""Convert a captured HostLLM ANSI menu to standalone, screenshot-ready HTML."""
import html
import re
import sys

SGR = re.compile(r'\x1b\[(0|(?:1;)?38;5;[0-9]{1,3})m')
CUBE = (0, 95, 135, 175, 215, 255)


def render(raw):
    text = raw.replace('\r\n', '\n').rstrip('\n')
    plain = SGR.sub('', text)
    if not plain.startswith('╭') or not plain.endswith('╯') or 'HostLLM' not in plain:
        raise ValueError('Capture the color Unicode HostLLM menu, without a shell prompt or transcript header.')
    if any(not c.isprintable() and c != '\n' for c in plain):
        raise ValueError('Unexpected terminal control sequence in menu capture.')
    parts = []
    pos = 0
    span = False
    for token in SGR.finditer(text):
        parts.append(html.escape(text[pos:token.start()]))
        if span:
            parts.append('</span>')
        mode = token[1]
        span = mode != '0'
        if span:
            n = int(mode.rsplit(';', 1)[1])
            if 16 <= n <= 231:
                r, g, b = (CUBE[(n - 16) // x % 6] for x in (36, 6, 1))
            elif 232 <= n <= 255:
                r = g = b = 8 + 10 * (n - 232)
            else:
                raise ValueError('Unexpected terminal palette entry.')
            bold = ';font-weight:700' if mode.startswith('1;') else ''
            parts.append(f'<span style="color:#{r:02x}{g:02x}{b:02x}{bold}">')
        pos = token.end()
    parts.append(html.escape(text[pos:]))
    if span:
        parts.append('</span>')
    return PAGE.replace('<!-- MENU -->', ''.join(parts))


PAGE = '''<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>HostLLM menu</title>
<style>
  * { box-sizing: border-box }
  body { margin: 0; background: #0b111b; }
  #capture { display: inline-block; padding: 22px;
    background: radial-gradient(ellipse at 10% 0%, #173b4a, transparent 68%), #101827; }
  .window { background: #101720; color: #e0e7ef; border: 1px solid #364553;
    border-radius: 13px; box-shadow: 0 12px 26px #080d1680; overflow: hidden; }
  header { height: 44px; display: grid; grid-template-columns: 1fr auto 1fr;
    align-items: center; padding: 0 16px; background: #1b2530; border-bottom: 1px solid #364553;
    color: #c1cdd8; font: 600 13px system-ui, sans-serif; letter-spacing: .03em; }
  .dots { display: flex; gap: 7px; } .dots i { width: 9px; height: 9px; border-radius: 50%; background: #617486; }
  .dots i:first-child { background: #69c5be; }
  header small { justify-self: end; color: #a6b5c4; font: 500 12px system-ui, sans-serif; }
  pre { margin: 0; padding: 15px 18px 17px; font: 400 16px/22px "DejaVu Sans Mono", "Cascadia Mono", Consolas, monospace;
    font-variant-ligatures: none; tab-size: 4; }
</style>
<div id="capture"><div class="window">
  <header><span class="dots" aria-hidden="true"><i></i><i></i><i></i></span><span>HostLLM — Profile menu</span><small>HiveOS</small></header>
  <pre><!-- MENU --></pre>
</div></div>
</html>'''


if __name__ == '__main__':
    try:
        print(render(sys.stdin.read()))
    except ValueError as exc:
        sys.exit(str(exc))
