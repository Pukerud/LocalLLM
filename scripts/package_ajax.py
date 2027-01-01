"""Offline, deterministic Ajax operator bundle. Does not install files, grant permission or run Hive."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
STOCK = '/home/user/LocalLLM'
OLD = '/opt/hostllm-ae7df89'
SIDE = '/opt/hostllm-ajax2'
DISPATCH = '8297db1d1b6b63c2e7bbe4e85e3998ebbe1b31484c1a5fb22e875c6e20ac60c9'
CANDIDATE = '4be33639032bfed527a1ea5565c8614111a4170356ef5d38872a8640f974eac0'
PROFILE = 'ajax-9b-q8-odysseus'
FILES = (
    'HostLLM.sh', 'localllm/__init__.py', 'hive-llm-miner/profile-menu.sh',
    *(f'scripts/{name}.py' for name in ('run', 'model_storage', 'model_storage_guard', 'hy41_to_qwen4',
                                       'ajax', 'ajax_agent', 'ajax_gateway', 'ajax_prepare')),
    *(f'localllm/hive/{name}.py' for name in ('hostllm_menu', 'switch_status', 'model_storage', 'model_library',
                                             'ajax_profile', 'ajax_assets', 'ajax_supervisor')),
    *(f'hive-llm-miner/profiles/{PROFILE}/{name}' for name in
      ('h-manifest.conf', 'h-config.sh', 'h-run.sh', 'h-stats.sh', 'llm-hosting.conf')),
    'scripts/ajax/app.lock', 'scripts/ajax/router.lock',
)


def source(name):
    path = REPO / name
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError('Non-regular console source: ' + name)
    return path.read_text(encoding='utf-8')


def console(shell):
    init, = (line for line in shell.splitlines() if line.startswith('SCRIPT_DIR='))
    shell = shell.replace(init, f'''SCRIPT_DIR={STOCK}
MENU_DIR={SIDE}
[[ $EUID == 1000 ]] || exit 1
case "${{1-}}" in
    ''|--show-menu|--storage|--details) ;;
    *) echo 'Usage: hostllm [--show-menu [--plain] | --storage | --details]' >&2; exit 2 ;;
esac
export PYTHONDONTWRITEBYTECODE=1''')
    for original in ('PYTHONDONTWRITEBYTECODE=1 python3', '/usr/bin/python3 -B'):
        shell = shell.replace(original + ' "$SCRIPT_DIR/scripts/run.py"', '/usr/bin/python3 -ISB "$MENU_DIR/scripts/run.py"')
    for script in ('model_storage', 'hy41_to_qwen4'):
        shell = shell.replace(f'"$SCRIPT_DIR/scripts/{script}.py"', f'"$MENU_DIR/scripts/{script}.py"')
    shell = shell[:shell.index('check_update() {')] + '''check_update() {
    echo 'Pinned operator menu ajax2. Do not update the serving checkout.'
}

''' + shell[shell.index('stop_owned_engines() {'):]
    if 'git_cmd' in shell or shell.count('"$MENU_DIR/scripts/') != 7:
        raise ValueError('Unexpected console entrypoints')
    return shell


def build(dispatcher):
    if hashlib.sha256(dispatcher).hexdigest() != DISPATCH:
        raise ValueError('Expected the unmodified ae7df89 HostLLM dispatcher')
    files = {name: source(name) for name in FILES}
    files['dispatcher'] = dispatcher.decode().replace(OLD, SIDE)
    files['localllm/__init__.py'] += f"\n__path__.append('{STOCK}/localllm')\n"
    storage = 'localllm/hive/model_storage.py'
    files[storage] = files[storage].replace('from localllm.layout import REPO', 'REPO = Path(__file__).resolve().parents[2]')
    files['HostLLM.sh'] = console(files['HostLLM.sh'])
    data = json.dumps(files, sort_keys=True, separators=(',', ':')).encode('ascii')
    if len(files) != 26 or hashlib.sha256(data).hexdigest() != CANDIDATE:
        raise ValueError('Candidate differs from the tested snapshot; independently review before repinning')
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dispatcher', type=Path, help='Local copy of the prior root-to-operator script')
    parser.add_argument('output', type=Path, help='New, private JSON artifact (exclusive creation)')
    args = parser.parse_args()
    if not sys.flags.isolated or not sys.flags.no_site or os.getuid() != 1000 or os.geteuid() != 1000:
        parser.error('Use isolated Python (-ISB) as the unprivileged build user')
    os.umask(0o077)
    data = build(args.dispatcher.read_bytes())
    with args.output.open('xb') as out:
        out.write(data)
        out.flush()
        os.fsync(out.fileno())
    print(CANDIDATE, len(data), 'bytes; inactive package only')


if __name__ == '__main__':
    main()
