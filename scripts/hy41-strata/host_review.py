"""Identity of one independently inspected HY4 host build. Data checks only.

The control's builder remains unchanged. The private host builder is identified
by digest, not imported or executed on a worker. Neither version is a selector.
"""
import json
import stat

import bundle
import candidate as c

PIN = '199b374985e5bd2ea91ed61ec635853c0a68548499561b0d956d37d8484c7b22'
NATIVE = 'ab5f3908bcd3c85d13665e94f16d0a039394dc3e81a0526a3fd050a6059b1c5b'
CONTROL = '1f1905f4142afd15f1b737f52b0c8efabfd8828f4d31289bc991a46bbbe1e8a3'
CONTROL_NATIVE = '218addc8b34334db2e6dc8c2056e4f5cb028dea90da5fdcdcb1aef15561ea70b'
CONTROL_BUILDER = '63d59655b3522388d5d85a3d6dd48f612d942f98b560b70ea68547a033e1fa3f'
HOST_BUILDER = '2d55609e8d54b379a69732dcbd57f637866d018603a03df765b598272c693c2d'
INPUT_DIR = c.HERE.parent / 'hy41-tuning'
INPUTS = {
    'linear.patch': '8f27ffb6b7771cf347c9ff7a9cf2c2ee8dd3b8a36b419b5f12e417d06b024d83',
    'sample.patch': 'f921973bb8fe71683706a3363b542a0a03e4f6bbcf18d89cbae25b33dfae25cf',
    'turns.patch': '890d7d17113c80b19051e228b1240fc1bd236ffd921ab4d6593cb5572bb7d394',
    'gsq_sample.inc': '9d4e94fd00d252a64fd573b5c3f1b47dd76bdf5b92f25eb1255eef615c38ca7e',
    'vision_tile.inc': '2f99dae5088c441b96e473cf53957082f501857ccd319740c85deaba20547e4f',
}


def tools(host):
    data = {n: c.sha(c.HERE / n) for n in bundle.BUILD_TOOLS}
    c.require(data['bundle.py'] == CONTROL_BUILDER, 'unexpected control builder')
    if host:
        data['bundle.py'] = HOST_BUILDER
    return data


def inventory(pin, payload, *, offline_copy=False):
    c.offline()
    info, exe = payload / 'offline.json', payload / 'strata-hy4'
    c.require(payload.resolve() == payload and pin == PIN and c.sha(info) == PIN, 'not the reviewed host inventory')
    saved = json.loads(info.read_bytes())
    c.require(saved['build_tools'] == tools(True) and saved['tuning'] == INPUTS and
              all(c.sha(INPUT_DIR / name) == digest for name, digest in INPUTS.items()) and
              saved['files']['strata-hy4'] == NATIVE and exe.stat().st_size == 135411704, 'host build differs')
    if offline_copy:
        files = c.manifest(payload)
        c.require(stat.S_IMODE(exe.stat().st_mode) == 0o400 and files.pop('offline.json') == PIN and
                  files == saved['files'] and len(files) == 498, 'inactive payload differs')
    return saved


def compare(control, payload):
    """Reject changes outside the native executable, builder digest and five extra inputs."""
    c.offline()
    old = control / 'runtime/offline.json'
    c.require(c.sha(old) == CONTROL, 'not the sealed control')
    original, host = json.loads(old.read_bytes()), inventory(PIN, payload)
    c.require(original['build_tools'] == tools(False) and original['files']['strata-hy4'] == CONTROL_NATIVE and
              'tuning' not in original, 'wrong baseline')
    original['files']['strata-hy4'] = NATIVE
    original.update(build_tools=tools(True), tuning=INPUTS)
    c.require(host == original, 'unexpected recipe, model or runtime difference')
