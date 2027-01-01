#!/usr/bin/env python3
"""Read-only HostLLM display: modern TTY dashboard, plain output for logs/NO_COLOR.
No start, stop, selection, install, network inference, update or activation operation.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import unicodedata

from localllm.core.engine_safety import SafetyError, owner_home, proc, same_process
from localllm.core import hosting_lifecycle as H
from localllm.hive import model_library as library, switch_status as status
from localllm.qwen4 import qwen4_heretic_profile as Qwen4
from localllm.models.glimmer import profile as Glimmer
from localllm.models.hy41 import profile as Hy41
from localllm.models.nano95 import profile as Nano95

BASE = owner_home() / '.local/state/locallm-strata'
CURRENT = Path('/hive/miners/custom/llm-hosting/current')
CANDIDATE = 'unsloth-v31-iq4xs-q8-cvec-2slot-v0159'
TUNED = CANDIDATE + '-tuned'
SC117 = status.SC117
NATIVE66 = status.Unsloth.HIVE_PROFILE
QWEN4 = Qwen4.HIVE_PROFILE
NANO95 = Nano95.PROFILE
GLIMMER = Glimmer.PROFILE
HY41 = Hy41.PROFILE
AJAX = status.Ajax.PROFILE
LLAMA_NAMES = {NANO95: 'NemoChonk Heretic', GLIMMER: 'Muse Glimmer 1.5', HY41: 'Hy4.1-Flash GSQ-RCO + GCSA',
               AJAX: 'Ajax + Odysseus'}
PROFILES = {
    AJAX: 'Ajax 9B Q8_0 / Odysseus Agent / 1x256K',
    'swift15u-q8': 'Swift 1.5 Uncensored Q8',
    'iq3_s-sc117-abliterated-ple-q8-2slot-v0146': 'SC117 Q8 PLE / Strata 0.1.46',
    'unsloth-v31-iq4xs-q8-cvec-2slot-v0146': 'Unsloth V3.1 IQ4_XS / Strata 0.1.46',
    CANDIDATE: 'Unsloth V3.1 IQ4_XS / Strata 0.1.59',
    TUNED: 'Unsloth V3.1 IQ4_XS / Strata 0.1.59 TUNED',
    NATIVE66: 'Unsloth V3.1 IQ4_XS / .66 / 512K YaRN2 / UI64K',
    QWEN4: 'Qwen4-35B-A3B Heretic Q8 / native 1M',
    NANO95: 'NemoChonk Nano 95B Heretic MXFP4 / Pixtral',
    GLIMMER: f'Muse Glimmer 1.5 30B Uncensored / {Glimmer.SLOTS}x native 1M',
    HY41: f'Hy4.1-Flash 220B GSQ-RCO {Hy41.A.QUANT} + GCSA / {Hy41.SLOTS}x native 1M',
}
STATES = (
    ('unsloth-v31-iq4xs-q8-cvec-2slot-trial', 'unsloth-v31-iq4xs-q8-cvec-2slot', 'Unsloth V3.1 IQ4_XS / Strata 0.1.46'),
    (CANDIDATE + '-trial', CANDIDATE, 'Unsloth V3.1 IQ4_XS / Strata 0.1.59'),
    (TUNED + '-trial', TUNED, 'Unsloth V3.1 IQ4_XS / Strata 0.1.59 TUNED'),
    (NATIVE66 + '-trial', NATIVE66, 'Unsloth .66 retained native262K state'),
    (NATIVE66 + '-yarn2-524k-trial', NATIVE66, 'Unsloth .66 / 512K YaRN2 / UI64K'),
    (Qwen4.ENGINE89_HOME.name, QWEN4, 'Qwen4 Heretic Q8 / Strata 0.1.89 / native 1M'),
    (Qwen4.CUDA89_HOME.name, QWEN4, 'Qwen4 Heretic Q8 / Strata 0.1.89 / native 1M'),
    (Qwen4.CUDA74_HOME.name, QWEN4, 'Qwen4 Heretic Q8 / Strata 0.1.74 / native 1M'),
    (QWEN4, QWEN4, 'Qwen4 Heretic Q8 / native 1M / BF16 vision'),
    (SC117.STATE_NAME, SC117.PROFILE, 'SC117 Q8 PLE / Strata 0.1.46'),
)
ANSI = re.compile(r'\x1b\[[0-9;]*m')


def query(args):
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=5)
        return r.stdout.strip() if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def selected_profile():
    try:
        raw = os.readlink(CURRENT)
        key = raw.removeprefix('profiles/')
        return key if raw == 'profiles/' + key and key in PROFILES else None
    except OSError:
        return None


def live_strata():
    for name, profile, label in STATES:
        path = BASE / name / 'server.json'
        try:
            if path.parent.is_symlink() or path.is_symlink() or not path.is_file() or path.stat().st_size > 65536:
                continue
            state = json.loads(path.read_text())
            identity = state['identity']
            if state.get('profile') == profile and same_process(identity, proc(identity['pid'])):
                key = SC117.HIVE_PROFILE if profile == SC117.PROFILE else profile
                return key, label
        except (OSError, ValueError, KeyError, TypeError, SafetyError):
            continue
    return None, 'Strata (profile unverified)'


def running_label(active):
    if active == 'strata':
        return live_strata()[1]
    return {'none': 'idle', 'qwen38': 'Swift / llama.cpp', 'unmanaged': 'unmanaged workload',
            'unknown': 'UNKNOWN - starts blocked'}.get(active, 'unverified workload')


def compute_summary(raw):
    """nvidia-smi repeats a shared PID once per GPU. Never display argv/full paths."""
    if raw is None:
        return 'UNKNOWN'
    rows = set()
    for row in csv.reader(raw.splitlines(), skipinitialspace=True):
        if len(row) >= 2 and row[0].strip().isdigit():
            rows.add((int(row[0]), Path(row[1].strip()).name))
    if not rows:
        return 'idle'
    names = sorted({''.join(c for c in n if c.isalnum() or c in '-_.')[:28] for _, n in rows})
    return f'{len(rows)} process' + ('es' if len(rows) != 1 else '') + ' (' + ', '.join(names) + ')'


def gpu_rows(raw):
    if raw is None:
        return None
    result = []
    for row in csv.reader(raw.splitlines(), skipinitialspace=True):
        try:
            index, used, total = map(int, row)
            if index < 0 or used < 0 or total <= 0 or used > total:
                raise ValueError
            result.append((index, used, total))
        except (ValueError, TypeError):
            return None
    return result


def gpu_summary(raw):
    rows = gpu_rows(raw)
    return '  VRAM GiB ' + ('UNKNOWN' if rows is None else ' | '.join(f'GPU{i} {u/1024:.1f}/{t/1024:.0f}' for i, u, t in rows))


def native66_authorized():
    try:
        from localllm.models.unsloth import unsloth_v31_v0166_profile as P
        P.authorize_activation()
        return True
    except (SafetyError, OSError, ValueError):
        return False


def qwen4_authorized():
    try:
        grant=Qwen4.authorize_activation()
        return grant['case'] if grant['phase']=='normal-hive' else None
    except (SafetyError, OSError, ValueError):
        return None


def llama_authorized(policy):
    try:
        grant = policy.authorize_activation()
        return grant[policy.RECIPE_KEY] if grant['phase'] == 'normal-hive' else None
    except (SafetyError, OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def nano95_authorized():
    return llama_authorized(Nano95)


def ajax_authorized():
    # Display hint only. The privileged selector verifies the complete contract again.
    from localllm.hive import ajax_profile
    return llama_authorized(ajax_profile)


def glimmer_authorized():
    return llama_authorized(Glimmer)


def api_activity(llama_live, *, endpoint=Nano95.LAN, strata_model=None):
    # A clear Docker list does not mean the LLM listener is idle. This is display
    # only; the privileged switch still checks ownership, requests and sockets.
    requests = None
    if llama_live or strata_model:
        try:
            requests = status.counts(status.get(endpoint, '/metrics'), strata_model=strata_model)
        except (OSError, SafetyError, ValueError, TypeError, AttributeError, KeyError):
            pass
    sockets = query(['ss', '-Htn', 'state', 'established', '( sport = :8080 )'])
    return {'requests': requests, 'connections': None if sockets is None else len(sockets.splitlines())}


def hy41_strata():
    # Routing hint only. The boot-bound Strata contract is NOT a llama.cpp grant.
    try:
        return status.hy41_strata()
    except OSError:
        return False


def snapshot(active):
    containers = query(['docker', 'ps', '--format', '{{.ID}}'])
    if containers is None and os.geteuid() != 0:
        containers = query(['sudo', '-n', 'docker', 'ps', '--format', '{{.ID}}'])
    octa = query(['systemctl', 'is-active', 'osn.service'])
    selected = selected_profile()
    profile, running = live_strata() if active == 'strata' else (None, running_label(active))
    strata_route = hy41_strata()
    if selected == HY41 and strata_route and active in ('strata', 'unmanaged', 'none'):
        profile = selected
    elif active == 'unmanaged' and selected in LLAMA_NAMES:
        profile = selected
    elif active == 'qwen38':
        profile = status.SWIFT
    # API availability is not permission to stop. A live process may still be loading.
    api_state = 'CHECK'
    endpoint, llama_live, strata_model = status.LOCAL, False, None
    if profile in status.CHOICES and containers == '':
        try:
            want = status.hy41_target() if profile == HY41 and strata_route else status.target(profile)
            if status.ready(want):
                api_state = 'API LIVE'
                endpoint = want.endpoint
                if want.version:
                    strata_model = want.model
                    if profile == HY41:
                        running = LLAMA_NAMES[HY41] + ' / Strata'
                elif profile in LLAMA_NAMES:
                    running = LLAMA_NAMES[profile] + ' / llama.cpp'
                    llama_live = True
            else:
                api_state = 'NOT READY'
        except (SafetyError, OSError, ValueError, TypeError, KeyError, AttributeError):
            pass
    elif active == 'none':
        api_state = 'IDLE'
        if (selected in status.CHOICES and containers == '' and octa == 'active' and
                H.RUN.is_file() and not H.STOP.exists()):
            api_state, running = 'WAITING', 'Hive run marked; waiting for the model API'
    api = api_activity(llama_live, endpoint=endpoint, strata_model=strata_model)
    if (llama_live or strata_model == HY41) and api['requests'] is None:
        api_state = 'CHECK'
    glimmer = glimmer_authorized()
    return {
        'active': active, 'running': running, 'selected': selected, 'api_state': api_state,
        'inventory': library.inventory(glimmer), 'free': library.free_space(), 'hy41_strata': strata_route,
        'api': api, 'glimmer_case': glimmer, 'hy41_case': llama_authorized(Hy41), 'ajax_case': ajax_authorized(),
        'docker': 'UNKNOWN' if containers is None else ('BUSY' if containers else 'clear'),
        'admission': octa if octa in ('active', 'inactive', 'failed', 'activating', 'deactivating') else 'unknown',
        'compute': compute_summary(query(['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader,nounits'])),
        'gpus': gpu_rows(query(['nvidia-smi', '--query-gpu=index,memory.used,memory.total', '--format=csv,noheader,nounits'])),
        'native66_authorized': native66_authorized(), 'qwen4_case': qwen4_authorized(), 'nano95_drafts': nano95_authorized(),
    }


def cells(text):
    return sum(0 if unicodedata.combining(c) else (2 if unicodedata.east_asian_width(c) in ('W', 'F') else 1)
               for c in ANSI.sub('', text))


def clip(text, width):
    """Truncate ANSI-decorated text without cutting an escape sequence or wide character."""
    if cells(text) <= width:
        return text
    result, used = [], 0
    for token in re.split(r'(\x1b\[[0-9;]*m)', text):
        if ANSI.fullmatch(token):
            result.append(token)
            continue
        for c in token:
            n = 0 if unicodedata.combining(c) else (2 if unicodedata.east_asian_width(c) in ('W', 'F') else 1)
            if used + n > max(0, width - 1):
                return ''.join(result) + '~' + ('\x1b[0m' if '\x1b[' in text else '')
            result.append(c)
            used += n
    return ''.join(result)


class Paint:
    def __init__(self, width=80, color=False, unicode=True):
        self.width = max(32, min(92, width))
        self.color = color
        self.unicode = unicode
        self.lines = []

    def ink(self, text, kind='text'):
        codes = {'border': '38;5;240', 'title': '1;38;5;81', 'accent': '1;38;5;81',
                 'muted': '38;5;245', 'ok': '38;5;114', 'warn': '38;5;221',
                 'bad': '38;5;203', 'text': '38;5;252'}
        return f'\x1b[{codes[kind]}m{text}\x1b[0m' if self.color else str(text)

    def edge(self, kind):
        if self.unicode:
            a, b = {'top': ('╭', '╮'), 'mid': ('├', '┤'), 'bottom': ('╰', '╯')}[kind]
            self.lines.append(self.ink(a + '─' * (self.width - 2) + b, 'border'))
        else:
            self.lines.append('+' + '-' * (self.width - 2) + '+')

    def row(self, text=''):
        content = clip(text, self.width - 6)
        side = '│' if self.unicode else '|'
        self.lines.append(self.ink(side, 'border') + '  ' + content + ' ' * (self.width - 4 - cells(content)) + self.ink(side, 'border'))

    def columns(self, left, right):
        room = self.width - 6
        gap = room - cells(left) - cells(right)
        self.row(left + ' ' * max(1, gap) + right)

    def section(self, name, hint=''):
        self.columns(self.ink(name, 'accent'), self.ink(hint, 'muted'))

    def option(self, item, selected, note, tone, suffix='', *, compact=False):
        mark = ('•' if self.unicode else '*') if selected else ' '
        left = self.ink(f'{mark} [{item.model.number}]', 'ok' if selected else 'accent')
        label = item.model.title + suffix
        room = self.width - 6
        if cells(label) + 7 > room or (compact and cells(label) + cells(note) + (18 if selected else 8) > room):
            label = {NATIVE66: 'Unsloth V3.1 IQ4_XS', NANO95: 'NemoChonk 95B', GLIMMER: 'Muse Glimmer 1.5',
                     HY41: 'Hy4.1-Flash + GCSA', status.SWIFT: 'Swift 1.5 Q8'}.get(item.model.key, label)
        left += ' ' + self.ink(label, 'ok' if selected else 'text')
        right = self.ink(note, tone)
        if selected:
            right = self.ink('SELECTED', 'ok') + '  ' + right
        if cells(left) + cells(right) < room:
            self.columns(left, right)
        else:
            self.row(left)
            if selected and cells(right) > room:
                self.row(self.ink('SELECTED', 'ok'))
                right = self.ink(note, tone)
            self.row(' ' * max(0, room - cells(right)) + right)


def model_note(item, data):
    key = item.model.key
    if item.invalid:
        return 'CHECK FILES', 'bad'
    if item.missing:
        if item.model.manual:
            return 'MISSING / ' + item.model.manual, 'muted'
        action = 'RESUME' if any(part for _, part in item.missing) else 'DOWNLOAD'
        if not item.remaining:
            action = 'VERIFY'
        free = data.get('free')
        if free is not None and free < item.remaining + library.FLOOR:
            action = 'LOW SPACE'
        return f'{action}  {library.size(item.remaining):>10}', 'warn'
    if item.setup:
        return f'NEEDS SETUP  {library.size(item.downloaded):>10}', 'warn'
    note = 'LOCKED'
    if key == status.SWIFT:
        note = '2x256K / default'
    elif key == SC117.HIVE_PROFILE:
        note = '2x256K / .46 trial'
    elif key == NATIVE66 and data.get('native66_authorized'):
        note = '512K YaRN2 / TRIAL'
    elif key == QWEN4 and data.get('qwen4_case'):
        note = '1M / VERIFIED'
    elif key == NANO95 and data.get('nano95_drafts') is not None:
        drafts = data['nano95_drafts']
        note = '2x512K / ' + (f'MTP{drafts}' if drafts else 'MTP off')
    elif key == GLIMMER and data.get('glimmer_case'):
        note = '2x1M / ' + data['glimmer_case']
    elif key == AJAX and data.get('ajax_case'):
        note = '1x256K / Agent :7011'
    elif key == HY41:
        if data.get('hy41_strata'):
            note = '2x1M / Strata'
        elif data.get('hy41_case') == Hy41.CASE:
            note = '2x1M / Q4 KV'
    return f'{note}  {library.size(item.downloaded):>10}', 'warn' if note == 'LOCKED' else 'text'


def model_rows(p, data, *, compact):
    items = library.ordered(data['inventory'].values())
    free = data.get('free')
    space = 'Disk unknown' if free is None else library.size(free) + ' free'
    if free is not None and p.width >= 66:
        space += ' / ' + library.size(max(0, free - library.FLOOR)) + ' for downloads'
    p.section('HIVE MODELS', space)
    group = None
    for item in items:
        if group != item.group:
            group = item.group
            rows = [i for i in items if i.group == group]
            hint = {'ON DISK': 'select to switch', 'CHECK FILES': 'review in storage',
                    'NEEDS DOWNLOAD': 'enter number to download', 'UNAVAILABLE': 'manual review'}[group]
            if group == 'NEEDS DOWNLOAD' and any(row.model.manual for row in rows):
                hint = 'enter number for options'
            p.columns(p.ink(f'{group} ({len(rows)})', 'ok' if group == 'ON DISK' else 'warn'),
                      p.ink(hint if p.width >= 50 else '', 'muted'))
        note, tone = model_note(item, data)
        suffix = ''
        if item.model.key == GLIMMER and data.get('glimmer_case'):
            suffix = ' ' + Glimmer.recipe(data['glimmer_case'])[0]
        p.option(item, item.model.key == data['selected'], note, tone, suffix, compact=compact)


def controls(p):
    line = ''
    for key, description in (('s', 'Storage / delete'), ('r', 'Refresh'), ('d', 'Details'),
                             ('9', 'Stop owned LLM'), ('10', 'Update'), ('11', 'Exit / q')):
        entry = p.ink(f'[{key}]', 'accent') + ' ' + description
        if line and (key == '9' or cells(line) + 2 + cells(entry) > p.width - 6):
            p.row(line)
            line = ''
        line += ('  ' if line else '') + entry
    p.row(line)


def render_menu(data, *, width=80, color=False, unicode=True, height=None):
    """Pure rendering. On short SSH screens avoid repeating the selected model and GPU headers."""
    p = Paint(width, color, unicode)
    compact = height is not None and height < 29 and p.width >= 78
    state = data.get('api_state', 'CHECK')
    live = state == 'API LIVE'
    badge = ('● ' if unicode else '') + state
    p.edge('top')
    p.columns(p.ink('HostLLM', 'title') + '  ' + p.ink('HiveOS', 'muted'), p.ink(badge, 'ok' if live else 'warn'))
    if not compact:
        p.edge('mid')
    p.row(p.ink('RUNNING ', 'muted') + p.ink(data['running'], 'ok' if live else 'muted'))
    if not compact or data['selected'] not in data['inventory']:
        p.row(p.ink('HIVE    ', 'muted') + p.ink(PROFILES.get(data['selected'], 'unrecognized selection')))
    safe = data['docker'] == 'clear' and data['admission'] == 'active'
    safety = f'Docker {data["docker"]} / OctaSpace {data["admission"]}'
    if not compact:
        safety += ' / renters first'
    line = p.ink('SAFETY  ', 'muted') + p.ink(safety, 'ok' if safe else 'warn')
    if compact:
        p.columns(line, p.ink(data['compute']))
    elif p.width < 53:
        p.row(p.ink('Docker ' + data['docker'], 'ok' if safe else 'warn'))
        p.row(p.ink('OctaSpace ' + data['admission'], 'ok' if safe else 'warn'))
    else:
        p.row(line)
    if (api := data.get('api')) is not None:
        counts, sockets = api['requests'], api['connections']
        busy = bool(sockets or (counts and any(counts)))
        summary = 'TCP unknown' if sockets is None else f'{sockets} open TCP'
        if counts is not None:
            summary += f' / {counts[0]} running / {counts[1]} queued'
        elif data['active'] == 'strata':
            summary += ' / requests unknown'
        if p.width < 53 and counts is not None:
            summary = f'TCP {sockets if sockets is not None else "?"} / {counts[0]} run / {counts[1]} wait'
        p.row(p.ink('API     ' if p.width >= 53 else '', 'muted') + p.ink(summary, 'warn' if busy or sockets is None else 'text'))
        if busy:
            p.row(p.ink('        Let requests finish; close idle clients before switching.', 'warn'))
    if not compact:
        p.row(p.ink('COMPUTE ', 'muted') + p.ink(data['compute']))
    rows = data['gpus']
    if rows is None:
        p.row(p.ink('VRAM    UNKNOWN', 'warn'))
    elif rows:
        nbar = 3 if compact or p.width < 72 else 7
        parts = []
        for i, used, total in rows:
            count = max(0, min(nbar, round(nbar * used / total)))
            bar = ('━' if unicode else '#') * count + ('─' if unicode else '.') * (nbar - count)
            tone = 'warn' if used / total > .94 else 'accent'
            prefix = f'G{i} ' if compact else f'GPU{i} '
            parts.append(prefix + p.ink(bar, tone) + f' {used / 1024:.1f}/{total / 1024:.0f}G')
        per_row = 4 if compact else (2 if p.width >= 62 else 1)
        for i in range(0, len(parts), per_row):
            p.row('  '.join(parts[i:i+per_row]))
    p.edge('mid')
    model_rows(p, data, compact=compact)
    p.edge('mid')
    controls(p)
    if not compact:
        p.row(p.ink('On disk is not approval. Trusted, firewalled LAN only.' if p.width >= 61 else
                    'Trusted LAN only.', 'muted'))
    p.edge('bottom')
    return '\n'.join(p.lines)


def details():
    print('HostLLM / Hive profile details (read-only)')
    print('  [12] Swift: llama.cpp, Q8_K_XL, BF16 vision, MTP, xhigh.')
    print('  [18] SC117: Strata .46, Q8 PLE, CPU vision, solo MTP; trial.')
    print('  [24] Unsloth V3.1 .66: 524288 per chat via YaRN2 (trained 262144); UI output 65536.')
    print('       Separate long-context state; native state retained. API default unlimited.')
    print('  [25] Qwen4 Heretic Q8_0 / Q8 Engram / BF16 CPU vision / q4_lite.')
    print('       Native 1048576 per chat; no Flash-Next projection, draft substitution or state reuse.')
    qwen4_case=qwen4_authorized()
    print('       ' + (f'Exact Qwen4 recipe: {qwen4_case}; see bounded validation.' if qwen4_case else 'LOCKED pending real Qwen4 qualification.'))
    print('  [26] NemoChonk Nano 95B Heretic: native MXFP4 routed experts, Q8_0 dense, BF16 Pixtral.')
    print(f'       llama.cpp 752103e, {Nano95.SLOTS} x {Nano95.CTX} fixed, F16 KV, MTP off on LAN.')
    print('       Requires its own locally qualified exact root permission.')
    print(f'  [27] OpenUncensored Muse Glimmer 1.5 30B: {Glimmer.SLOTS} x {Glimmer.CTX} fixed, F16 KV, BF16 vision, xhigh.')
    case = glimmer_authorized()
    print('       llama.cpp b4db4eb / ' + (case or 'LOCKED'))
    if case:
        quant, drafts, sampling = Glimmer.recipe(case)
        assistant = f'DFlash-2 Q4_K, {sampling}, up to {drafts} proposals' if drafts else 'off'
        print(f'       Target: {quant}; assistant: {assistant}.')
    print('  [29] Ajax 9B Q8_0 + LoRA / F16 vision / one GPU, 262144 positions, one slot.')
    print('       Odysseus Agent (login) :7011, tool + thinking routers share GPU 0, API :8080.')
    print(f'  [28] Hy4.1-Flash GSQ-RCO + GCSA: {Hy41.SLOTS} x {Hy41.CTX} native, {Hy41.KV_TYPE.upper()} KV, Q8 CPU vision.')
    print(f'       220B {Hy41.A.QUANT} + BF16 Engram / GPU experts')
    print('       ' + ('Strata: separate boot-bound approval required.' if hy41_strata() else
                     (llama_authorized(Hy41) or 'LOCKED')))
    print('  [s] Storage: inspect missing files, download size and removable weights.')
    print('  Hive switches leave rentals and independently started sessions alone.')
    print('  Admission stays running. Key-free API: trusted, firewalled LAN only.')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--active', default='unknown')
    ap.add_argument('--plain', action='store_true', help='ASCII borders and no ANSI colour')
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--menu', action='store_true')
    mode.add_argument('--status', action='store_true')
    mode.add_argument('--gpus', action='store_true')
    mode.add_argument('--details', action='store_true')
    mode.add_argument('--selected', action='store_true')
    mode.add_argument('--wait-idle', choices=status.CHOICES, help='wait briefly for existing API clients to drain')
    mode.add_argument('--wait-ready', choices=status.CHOICES, help='observe startup without starting or restarting anything')
    a = ap.parse_args()
    if a.wait_idle or a.wait_ready:
        try:
            status.watch(a.wait_idle or a.wait_ready, draining=bool(a.wait_idle))
        except KeyboardInterrupt:
            sys.exit('[Hive] Wait cancelled. No background action queued.')
        except SafetyError as error:
            sys.exit(f'[Hive] {error}')
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            sys.exit('[Hive] Cannot verify API or Hive status. Refresh the menu and check the miner log.')
    elif a.menu:
        color = sys.stdout.isatty() and not a.plain and 'NO_COLOR' not in os.environ and os.environ.get('TERM') != 'dumb'
        unicode = not a.plain and 'utf' in (sys.stdout.encoding or '').lower()
        terminal = shutil.get_terminal_size((80, 24))
        print(render_menu(snapshot(a.active), width=terminal.columns, height=terminal.lines if sys.stdout.isatty() else None,
                          color=color, unicode=unicode))
    elif a.status:
        d = snapshot(a.active)
        print('  Running  ' + d['running'] + ' / ' + d['api_state'])
        print('  Hive     ' + PROFILES.get(d['selected'], 'unrecognized selection'))
        print(f'  Safety   Docker {d["docker"]} | OctaSpace {d["admission"]} | renters first')
        print('  Compute  ' + d['compute'])
    elif a.gpus:
        print(gpu_summary(query(['nvidia-smi', '--query-gpu=index,memory.used,memory.total', '--format=csv,noheader,nounits'])))
    elif a.selected:
        print(selected_profile() or '')
    else:
        details()


if __name__ == '__main__':
    main()
