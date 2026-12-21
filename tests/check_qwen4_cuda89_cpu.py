#!/usr/bin/env python3
"""Exercise the real .89 Control, auth, fixed model tokenizer and CPU reader. No GPU or lifecycle."""
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

from qwen4_heretic_client import Client, P, ROW, msgs, retrieval_fixture
from localllm.qwen4.qwen4_heretic_prepare import vision_check


def main():
    V=P.C89
    V.cpu_only()
    if not __debug__:
        sys.exit('Assertions required')
    os.umask(0o077)
    if sys.argv[1:] not in ([],['--engine-only']):sys.exit('expected optional --engine-only')
    retained=bool(sys.argv[1:]);case=V.NATIVE if retained else V.OVERLAP
    frontend=P.C74.FRONTEND if retained else V.FRONTEND
    P.case_ready(case)
    V.cpu_probe(P.cpu_environment(),case=case)
    sys.path[:0]=[str(frontend),str(frontend/'tools')]
    os.environ['STRATA_EXTERNAL_LIFECYCLE']='1'
    from serve import server as s
    from serve.frontend import ChatTemplate
    from strata_control import offline
    from strata_tokenizer import Tokenizer
    root=P.PACK/'tokenizer'
    vocab=json.loads((root/'vocab.json').read_bytes())
    tokens=[None]*len(vocab)
    for token,i in vocab.items(): tokens[i]=token
    meta=json.loads((root/'tokenizer.json').read_bytes())
    tok=Tokenizer(tokens,(root/'merges.txt').read_text().splitlines(),json.loads((root/'token_type.json').read_bytes()),
                  meta['pre'],meta.get('special_ids') or None,normalizer=meta.get('normalizer'))
    template=ChatTemplate(root/'chat_template.jinja')
    profiles=V.ENGINE_ONLY if retained else (case,)
    for profile,trial in ((p,t) for p in profiles for t in (False,True)):
        cfg=P.configuration(profile,trial=trial)
        assert not offline.ensure_strictly_offline(cfg)
        policy='hardware_for' if retained else 'hardware_of_config'
        cards={i:'sm_86' for i in range(4)} if retained else ['sm_86']*4
        with patch.object(s.drafting,policy,return_value=('cuda',cards)), \
             patch.object(s,'drafting_vram_mib',return_value=24576), \
             patch.object(s.socket,'create_connection',side_effect=AssertionError('Unexpected network')):
            if retained:
                actual=s.apply_vision_defaults(s.with_component_engine(cfg))
            else:
                actual=s.vision_policy(s.apply_vision_defaults(s.with_component_engine(s.qwen4_kind.amd_main_cpu_reader(cfg))))
            args=s.engine_args(actual,cfg['exe'],announce=False)
            env=s.child_env(actual,offline=True)
            assert actual['vision']==P.configuration(P.C74.OVERLAP)['vision'] and actual['exe']==str(V.ENGINE)
            assert env['CUDA_VISIBLE_DEVICES']=='0,1,3,2' and env['STRATA_OFFLINE']=='1'
            assert all(env[k]==v for k,v in cfg['env'].items())
            assert env['LD_LIBRARY_PATH'].split(':')[0]==str(P.TOOLKIT/'lib64' if retained else V.PAYLOAD)
            assert args==cfg['args']+['--vision','--layer-split',P.case_recipe(profile)[4],
                                      '--batch','4','--conversation-cache-min-tokens','1024'],args
    engine=s.MockEngine(tok,'63',max_context=P.CONTEXT);engine.info={'version':V.VERSION};engine.batch=4
    service=s.Service(engine,tok,template,model_name=P.PROFILE)
    h=s.serve(service,host='127.0.0.1',port=0)
    c=Client('127.0.0.1',h.server_address[1],4,version=V.VERSION,timeout=15)
    try:
        st=c.api('/v1/status');assert st['engine']==V.VERSION and st['concurrency']['serving']==4
        assert c.api('/props')['default_generation_settings']['params']['n_predict']==-1
        assert c.api('/health')['api_key'] is False
        r=c.stream(msgs('Reply with 63.'),32)
        assert r['content']=='63' and r['finish']=='stop'
        for n,target in ((180,3508),(1500,28588)):
            query=ROW*n+'\nWrite an enumerated list of 80 practical tips for organizing a personal bookshelf. Start with number 1.'
            count=c.count(msgs(query,'3'*24));assert count==target,(count,target)
        _,_,needle=retrieval_fixture(c,49152,'cpu-89-needle');assert abs(needle-49152)<=64
        for headers in ({'Host':'foreign.invalid'},{'Origin':'https://foreign.invalid'}):
            c.api('/v1/chat/completions',{'model':P.PROFILE,'messages':msgs('Reply only 63.')},headers=headers,status=403)
        for path in ('/load','/unload','/v1/load','/v1/unload','/v1/vram','/config'):
            c.api(path,{},status=409)
    finally:
        h.shutdown();h.server_close()
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps({'case':case,'checked_profiles':profiles,'native_metadata':V.VERSION,'gpu':False,'real_inference':False,'scripted_sse':r['content'],
                          'cpu_count':needle,'vision':vision_check(Path(tmp))}))


if __name__=='__main__':main()
