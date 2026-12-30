"""Data-only verification of one combined candidate against the exact tuned build.

No importing the development builder on the worker. Never a fallback selector.
"""
import json
import stat

import candidate as c
import host_review as host

PIN = 'd412d005ccf03717a6cd0d4d2e56b4946897ac390d717ea91b0a8c14e181092e'
NATIVE = '879dee85f618aba421ff7844e243cff3173d3d787ad218c35adf79a98e1fab49'
SIZE = 135437920
# The manifest embeds the predecessor inventory, not its executable. Bind the
# latter independently even in offline inventory checks without a mounted copy.
TUNED_NATIVE = 'ab5f3908bcd3c85d13665e94f16d0a039394dc3e81a0526a3fd050a6059b1c5b'
ROUTER = '8dba7445f02493cd5c360681ab2f441be6298a765ca98a76f8c34bc62f9d77ba'
TREE = '4fe1350af1d4a4d943ae25180bc9d79bf29c1b74dbd0360924464a2a888c5a89'
TOOLS = {
    'compile.sh': 'f4d1cbbe97add9df5243394e34ed006b73c5d4e3f7eb7abdcfaf4458fd2f9d96',
    'source.py': '76d920a1c1b7e5c8df495541c80f8b6e7e874784eeb7752954fd64410b3172ff',
    'package.py': '759ef84a0354152c1c076c15593212649adf8eb0ae36a04f68371abd85e4ad05',
}
INPUTS = {
    'hy41-followup/turn.patch': '536dec2af89ed5830377ee79c881a1dd29264f4311f6de14883d17df6663a899',
    'hy41-followup/gsq_turn.inc': 'f6a8e5e45611a3d36380d0d2a0cc2627e5dcbc756e889c4eb1b1bf33ea32ae09',
    'hy41-decode/widths.patch': '434c29e9b4f7e79d684c2c56b8d64496e3c4dd4f7a0408f8aba0bb41ddd458ba',
    'hy41-combined/gsq_replay.inc': '57d6dadcd6edfc2dadc1d00aeddf1d287478d60f5878f6b9f52212a601b66dac',
    'hy41-combined/qualification.patch': '6526daadb57c23ae2f0ed3348e52e364ea156e905378aef4194c5e9b07dd28ce',
}
SERVER = 'terminal/serve/server.py'


def sources():
    root = c.HERE.parent
    return {**{root / name: value for name, value in INPUTS.items()},
            **{root / 'hy41-combined' / name: value for name, value in TOOLS.items()}}


def changes():
    return dict(source=TREE, inputs=INPUTS, tools=TOOLS, prior=host.PIN)


def inventory(pin, payload, *, offline_copy=False):
    c.offline()
    info, exe = payload / 'offline.json', payload / 'strata-hy4'
    c.require(payload.resolve() == payload and pin == PIN == c.sha(info) and
              all(c.sha(path) == digest for path, digest in sources().items()), 'unreviewed combined payload')
    saved = json.loads(info.read_bytes())
    c.require(host.NATIVE == TUNED_NATIVE and saved['combined'] == changes() and
              saved['build_tools'] == host.tools(True) and
              saved['tuning'] == host.INPUTS and all(c.sha(host.INPUT_DIR / name) == digest
              for name, digest in host.INPUTS.items()) and saved['files'][SERVER] == ROUTER and
              saved['files']['strata-hy4'] == NATIVE and exe.stat().st_size == SIZE,
              'invalid combined inputs, executable or router')
    if offline_copy:
        files = c.manifest(payload)
        c.require(stat.S_IMODE(exe.stat().st_mode) == 0o400 and files.pop('offline.json') == PIN and
                  files == saved['files'] and len(files) == 498, 'inactive combined payload differs')
    return saved


def compare(earlier, tuned, payload):
    c.offline()
    host.compare(earlier, tuned / 'runtime')
    control = host.inventory(host.PIN, tuned / 'runtime')
    c.require(control['files'][SERVER] == '72f97288b2775c38fd8f9ab2d9a465af92a7a6760b852ce6c3073820c970ef82' and
              c.sha(tuned / 'runtime/strata-hy4') == TUNED_NATIVE, 'wrong tuned router or executable')
    control.update(combined=changes())
    control['files'].update({SERVER: ROUTER, 'strata-hy4': NATIVE})
    c.require(inventory(PIN, payload) == control, 'unexpected delta from tuned runtime')
