"""Authenticate the native-only delta without importing builders or running the engine."""
import hashlib
import json
import stat

import candidate as c
import host_review as tuned

PIN = 'da6b20018f31c1c2f252c8d75fe8113d0ce5904c0f3932f780a9a4f2352262a9'
NATIVE = '2c0845db7cb3b60872e4fdbc64897eed410a80e770dd3b4a1fe429f3f67a11e6'
SIZE = 135425048
TREE = 'fcdc2460586b8ef4d086dbea5ee0ccb4620ecc5f715a5a6bcadf63c2f3dd610c'
LIBRARIES = 'c14caf237b68c20196bc40583b58ff92ab8b763ab125d4784068552de907946d'
INPUTS = {
    'hy41-draw/draw.patch': '6f878576a19d189da71e595c765d11bb512ab4b3cc95f5f8b78e87249040d4c3',
    'hy41-draw/gsq_draw.cpp': '280a596b8fdb9ea793a057e62a448a08aa247124c8ae00796edc0d13bccffb61',
    'hy41-native/engine.patch': '2427490336b2f859b0f63383f7eb36ede6dae1d9f7364b20a8c045975d69efd3',
    'hy41-native/gsq_row.inc': '08232294d0bb699dac562d7bc76bd3e2e9acb14ca03b971afa26eaa7369356a8',
}
TOOLS = {
    'build.py': '5d2154c37544cbea145a5d719186b5674b79b5ec5ae4bed28dc9cb3a290623ff',
    'freeze.py': '640b223767d3ee1d7551a3da7eff1c645ab2621bca751429e2a3fb10508ab3f9',
}


def sources():
    root = c.HERE.parent
    return {**{root / k: v for k, v in INPUTS.items()}, **{root / 'hy41-native' / k: v for k, v in TOOLS.items()}}


def inventory(pin, payload, *, offline_copy=False):
    c.offline()
    info, exe = payload / 'offline.json', payload / 'strata-hy4'
    c.require(payload.resolve() == payload and pin == PIN and c.sha(info) == PIN, 'not the native inventory')
    saved = json.loads(info.read_bytes())
    desc = dict(source=TREE, prior=tuned.PIN, inputs=INPUTS, link_inputs=LIBRARIES, tools=TOOLS)
    c.require(saved['native_decode'] == desc and all(c.sha(f) == h for f, h in sources().items()) and
              saved['files']['strata-hy4'] == NATIVE and exe.stat().st_size == SIZE and
              saved['build_tools'] == tuned.tools(True) and saved['tuning'] == tuned.INPUTS and
              all(c.sha(tuned.INPUT_DIR / k) == v for k, v in tuned.INPUTS.items()), 'native build differs')
    # Reconstruct the exact tuned inventory (router, tokenizer, ABI and recipe included).
    prior = dict(saved, files={**saved['files'], 'strata-hy4': tuned.NATIVE})
    del prior['native_decode']
    raw = (json.dumps(prior, indent=2, sort_keys=True) + '\n').encode('ascii')
    c.require(hashlib.sha256(raw).hexdigest() == tuned.PIN, 'unexpected native package delta')
    if offline_copy:
        files = c.manifest(payload)
        c.require(stat.S_IMODE(exe.stat().st_mode) == 0o400 and files.pop('offline.json') == PIN and
                  len(files) == 498 and files == saved['files'], 'inactive native payload differs')
    return saved


def compare(control, previous, payload):
    """Compare against the actual sealed tuned tree, not the held combined build."""
    baseline = previous / 'runtime'
    tuned.compare(control, baseline)
    saved = inventory(PIN, payload)
    prior = tuned.inventory(tuned.PIN, baseline)
    c.require(saved['files'] == {**prior['files'], 'strata-hy4': NATIVE}, 'unexpected non-engine payload change')
