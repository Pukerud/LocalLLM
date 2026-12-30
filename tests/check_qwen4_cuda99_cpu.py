"""GPU-hidden review of .99 Control with the real .74 assets. No model load or grant."""
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

from localllm.qwen4 import qwen4_heretic_profile as P
from localllm.qwen4.qwen4_heretic_prepare import vision_check
from qwen4_heretic_client import Client, msgs, retrieval_fixture, ROW


def check(release):
    release.prior.cpu_only()
    if not __debug__ or os.environ.get('STRATA_EXTERNAL_LIFECYCLE') != '1':
        sys.exit('Require assertions and external ownership')
    os.umask(0o077)
    P.case_ready(P.C74.OVERLAP)
    release.checked_payload(full=True)
    release.cpu_probe(P.cpu_environment())
    print('PASS99 signed .99 bytes, version and q4_lite geometry', flush=True)
    sys.path[:0] = [str(release.FRONTEND), str(release.FRONTEND/'tools')]
    from serve import server as s
    from serve.frontend import ChatTemplate
    from strata_control import offline
    from strata_tokenizer import Tokenizer
    root = P.PACK / 'tokenizer'
    vocab = json.loads((root / 'vocab.json').read_bytes())
    tokens = [None] * len(vocab)
    for token, i in vocab.items():
        tokens[i] = token
    meta = json.loads((root / 'tokenizer.json').read_bytes())
    tok = Tokenizer(tokens, (root / 'merges.txt').read_text().splitlines(), json.loads((root / 'token_type.json').read_bytes()),
                    meta['pre'], meta.get('special_ids') or None, normalizer=meta.get('normalizer'))
    template = ChatTemplate(root / 'chat_template.jinja')
    base = P.configuration(P.C74.OVERLAP, trial=True)
    cfg = release.configure(base)
    assert not offline.ensure_strictly_offline(cfg)
    with patch.object(s.drafting, 'hardware_of_config', return_value=('cuda', ['sm_86']*4)), \
            patch.object(s, 'drafting_vram_mib', return_value=24576), \
            patch.object(s.socket, 'create_connection', side_effect=AssertionError('Unexpected network')):
        actual = s.vision_policy(s.apply_vision_defaults(s.with_component_engine(s.qwen4_kind.amd_main_cpu_reader(cfg))))
        args = s.engine_args(actual, cfg['exe'], announce=False)
        env = s.child_env(actual, offline=True)
        assert actual['vision'] == base['vision'] and actual['exe'] == str(release.ENGINE)
        assert env['CUDA_VISIBLE_DEVICES'] == '0,1,3,2' and env['STRATA_OFFLINE'] == '1'
        assert all(env[k] == v for k, v in cfg['env'].items())
        assert env['LD_LIBRARY_PATH'].split(':')[0] == str(release.PAYLOAD)
        expected = base['args'] + ['--vision', '--layer-split', '8,20,32', '--batch', '4', '--conversation-cache-min-tokens', '1024']
        if args != expected:
            print('PASS99 diagnostic extra flags:', [x for x in args if x.startswith('--') and x not in expected])
        assert args == expected
    print('PASS99 exact .74 inputs, flags, 4 slots, 2 groups, CPU vision, 1M', flush=True)
    engine = s.MockEngine(tok, '63', max_context=P.CONTEXT)
    engine.info = {'version': release.VERSION}
    engine.batch = 4
    service = s.Service(engine, tok, template, model_name=P.PROFILE)
    h = s.serve(service, host='127.0.0.1', port=0)
    client = Client('127.0.0.1', h.server_address[1], 4, version=release.VERSION, timeout=15)
    try:
        st = client.api('/v1/status')
        assert st['engine'] == release.VERSION and st['concurrency']['serving'] == 4
        assert client.api('/props')['default_generation_settings']['params']['n_predict'] == -1
        assert client.api('/health')['api_key'] is False
        r = client.stream(msgs('Reply with 63.'), 32)
        assert r['content'] == '63' and r['finish'] == 'stop'
        for n, target in ((180, 3508), (1500, 28588)):
            query = ROW*n+'\nWrite an enumerated list of 80 practical tips for organizing a personal bookshelf. Start with number 1.'
            count = client.count(msgs(query, '3'*24))
            print('PASS99 offline token count', count, 'reference', target, flush=True)
            assert count == target
        _, _, needle = retrieval_fixture(client, 49152, 'cpu-99-needle')
        assert abs(needle-49152) <= 64
        for headers in ({'Host': 'foreign.invalid'}, {'Origin': 'https://foreign.invalid'}):
            client.api('/v1/chat/completions', {'model': P.PROFILE, 'messages': msgs('Reply only 63.')}, headers=headers, status=403)
        for path in ('/load', '/unload', '/v1/load', '/v1/unload', '/v1/vram', '/config'):
            client.api(path, {}, status=409)
    finally:
        h.shutdown()
        h.server_close()
    with tempfile.TemporaryDirectory() as tmp:
        assert vision_check(Path(tmp))['red_blue_distinct_finite']
    print('PASS99 offline mock, host/origin, reload refusal and actual BF16 CPU reader', flush=True)


if __name__ == '__main__':
    from localllm.qwen4 import qwen4_cuda99
    check(qwen4_cuda99)
