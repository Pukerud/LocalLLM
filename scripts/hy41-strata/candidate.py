"""Offline, opt-in HY4.1 Strata candidate. No launcher, authorization or lifecycle actions."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REV = '233fe3b3d56092434d36943ce7128b102cda3534'
HEADER = '0616b481d47ac9739a93f25182d88b98dc10b7549a5b4149c4aaf79853d70fd7'
MODEL = 'hy4.1-flash-gsq-rco-q3_k_s-gcsa'
CTX = 1048576
SLOTS = 2


def require(ok, error):
    if not ok:
        raise RuntimeError(error)


def offline():
    require(sys.platform == 'linux' and os.getuid() == os.geteuid() == 1000 and
            os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('NVIDIA_VISIBLE_DEVICES') == 'void',
            'Separate CPU development host only. Require GPU-hidden UID1000.')
    os.umask(0o077)
    sys.dont_write_bytecode = True


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def manifest(folder):
    paths = sorted(folder.rglob('*'))
    require(all(not p.is_symlink() and (p.is_dir() or p.is_file()) for p in paths), 'unexpected tree entry')
    return {p.relative_to(folder).as_posix(): sha(p) for p in paths if p.is_file()}


def recipe(chunk=32):
    """Review data only. The future supervisor must independently validate every pin and physical GPU."""
    require(type(chunk) is int and chunk in (32, 64, 128), 'unreviewed quantum')
    sys.path.insert(0, str(ROOT))
    from localllm.models.hy41 import assets as A, template
    # Direct GGUF: no converted weight pack. The token map is in the trunk.
    args = ['--native', str(A.WEIGHTS / A.FIRST), '--engram', str(A.WEIGHTS / A.ENGRAM),
            '--vision-shard', str(A.WEIGHTS / A.VISION), '--vision-mode', 'cpu',
            '--hy4-device', '0', '--hy4-peer-device', '1', '--gpu-mode', 'peer',
            '--resident-experts', '--expert-vram', '5', '--no-dense-q8', '--no-decode-graphs',
            '--context', str(CTX), '--kv', 'q4_0', '--no-elastic', '--kv-resident', '65536',
            '--conversation-cache-mib', '0', '--conversation-cache-slots', '0',
            '--session-cache-dir', 'off', '--session-cache-slots', '0', '--session-cache-max-gib', '0',
            '--draft', 'off', '--parallel', str(SLOTS), '--localllm-gsq-dual']
    switches = {'PREFILL_CHUNK': chunk, 'PREFILL_LAYER_MAJOR': 0, 'PREFILL_BORROW': 0,
                'INDEXER': 1, 'SWA_RING': 1, 'IDX_HMMA_LEGACY': 0, 'PEER_TIER': 1,
                'PEER_COMPUTE': 1, 'PEER_DENSE_TP': 0, 'PEER_GRAPHS': 0, 'PEER_TOKEN_GRAPH': 0,
                'GRAPHS': 0, 'DENSE_Q8': 0, 'DENSE_W8A8': 0, 'OUTPUT_Q8_TIGHT': 0,
                'HOST_PIN_EMBD': 1, 'PIN_EXPERT_MMAP': 0, 'SSD_STORE': 0, 'SUFFIX_DRAFT': 0,
                'GPU_SAMPLE': 0, 'SKIP_WARMUP': 0, 'CPU_MISS_MAX': 0, 'ENGRAM_THREADS': 6}
    env = {f'STRATA_HY4_FLASH_{k}': str(v) for k, v in switches.items()}
    env.update(STRATA_SLOT_READ='1', STRATA_PARALLEL_SOLO='0', STRATA_COALESCE_PREFILL='1',
               STRATA_IDLE_WARMUP_S='0', STRATA_EAGER_RELOAD='0', STRATA_ENGINE_NICE='0',
               STRATA_NO_AUTO_CONVERSATION_CACHE='1', STRATA_NO_PRESET='1')
    return {'status': 'offline-only', 'revision': REV, 'profile': MODEL, 'native_args': ['--serve', *args],
            'model_pins': A.PINS, 'template_sha256': template.SHA256, 'environment_overrides': env,
            'expert_payload_mib': [3987, 18252, 18171, 18171], 'min_free_vram_mib': 4096,
            'min_start_ram_mib': 112 * 1024, 'min_available_ram_mib': 24576, 'temperature_exclusive_c': 79,
            'disk_reserve_gib': 128, 'contexts': [CTX, CTX], 'image_limit': 4096}


def tokenizer(tree, header, out):
    """Read only the pinned directory. Never write an engine weight pack or distribute model content."""
    offline()
    sys.path[:0] = [str(ROOT), str(tree / 'terminal'), str(tree / 'terminal/tools')]
    from localllm.models.hy41 import assets as A, template
    from serve.frontend import ChatTemplate
    import strata_tokenizer as st
    require(Path(st.__file__).resolve() == (tree / 'terminal/tools/strata_tokenizer.py').resolve(), 'wrong tokenizer')
    with header.open('rb') as f:
        data = f.read(5491328)
    require(hashlib.sha256(data).hexdigest() == HEADER, 'not the GCSA F16 GGUF directory')
    out.mkdir(mode=0o700)
    with tempfile.TemporaryDirectory() as tmp:
        # Some GGUF readers validate offsets against st_size. The private sparse
        # fixture lives only for this extraction and contains no tensor payload.
        fixture = Path(tmp) / 'directory-only.gguf'
        with fixture.open('xb') as f:
            f.write(data)
            f.truncate(A.PINS[A.FIRST][0])
        cfg = st.extract_dir(fixture, out)
        direct = st.Tokenizer.from_gguf(fixture)
    require(cfg['pre'] == 'hy_v4' and cfg['vocab_size'] == 120832 and cfg['n_merges'] == 119744 and
            cfg['special_ids']['bos'] == 120000 and cfg['special_ids']['eos'] == 120025, 'unexpected tokenizer')
    path = out / 'chat_template.jinja'
    require(sha(path) == template.SOURCE_SHA256, 'unexpected publisher template')
    path.write_bytes(template.derive(data))
    vocab = json.loads((out / 'vocab.json').read_text())
    tokens = [t for t, i in sorted(vocab.items(), key=lambda pair: pair[1])]
    merges = (out / 'merges.txt').read_text().split('\n')
    types = json.loads((out / 'token_type.json').read_text())
    tk = st.Tokenizer(tokens, merges, types, cfg['pre'], cfg['special_ids'])
    require(tk.tokens == direct.tokens and tk.ids == direct.ids and tk.token_types == direct.token_types and
            tk.ranks == direct.ranks and tk.encode(tk.tokens[120120], parse_special=True) == [120120], 'tokenizer roundtrip')
    tpl = ChatTemplate(path)
    require(set(tpl.hy4_efforts) == {'high', 'no_think'}, 'incorrect effort options')
    for prompt in ('What is 17 times 13? Give only the integer.', 'Blåbær. 北京 007 🙂\nprint(3*7)'):
        msg = [{'role': 'user', 'content': prompt}]
        high = tpl.render(msg, reasoning_effort='high')
        off = tpl.render(msg, reasoning_effort='no_think')
        require(high == tpl.render(msg) and 'reasoning_effort:high' in high and 'reasoning_effort:no_think' in off and
                off == tpl.render(msg, enable_thinking=False) == tpl.render(msg, reasoning_effort='none') ==
                tpl.render(msg, reasoning_effort='off'), 'effort render')
        for text in (off, high):
            require(tk.encode(text, parse_special=True) == direct.encode(text, parse_special=True), 'prompt token mismatch')
    return tk, tpl
