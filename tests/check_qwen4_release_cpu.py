#!/usr/bin/env python3
"""Candidate config, tokenizer/HTTP/auth and actual same BF16 CPU reader, not GPU inference."""
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

from qwen4_heretic_client import Client, P, ROW, msgs, retrieval_fixture
from qwen4_release_client import JOIN_LINES, WRITER_CAP, READER_CAP
from localllm.qwen4.qwen4_heretic_prepare import vision_check


def main(output):
    if os.geteuid()!=1000 or os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise SystemExit('Only actual UID1000 with CUDA hidden')
    if not output.is_dir() or output.is_symlink():raise SystemExit('Private scratch directory required')
    os.umask(0o077)
    sys.path[:0]=[str(P.SOURCE),str(P.SOURCE/'tools')]
    from serve import server as s
    from serve.test_qwen4_template import _ScriptedEngine
    from serve.frontend import ChatTemplate
    from strata_tokenizer import Tokenizer

    V=P.C74
    P.case_ready(V.PLAIN)
    P.C74.cpu_probe({**P.cpu_environment(),'LD_LIBRARY_PATH':str(P.TOOLKIT/'lib64')})
    toktree=P.PACK/'tokenizer'
    vocab=json.loads((toktree/'vocab.json').read_text())
    tokens=[None]*len(vocab)
    for token,i in vocab.items():tokens[i]=token
    tokcfg=json.loads((toktree/'tokenizer.json').read_text())
    t=Tokenizer(tokens,(toktree/'merges.txt').read_text().split('\n'),json.loads((toktree/'token_type.json').read_text()),
                tokcfg['pre'],tokcfg.get('special_ids') or None,normalizer=tokcfg.get('normalizer'))
    template=ChatTemplate(toktree/'chat_template.jinja')
    cfgs={c:P.configuration(c,trial=True) for c in (V.BASE,*V.CASES)}
    baked={}
    with patch.object(s.drafting,'hardware_for',return_value=('cuda',{0:'sm_86',1:'sm_86',2:'sm_86',3:'sm_86'})), \
         patch.object(s,'drafting_vram_mib',return_value=24576), \
         patch.object(s.socket,'create_connection',side_effect=AssertionError('no network on argv resolution')):
        for name,cfg in cfgs.items():
            a=s.engine_args(cfg,cfg['exe'],announce=False)
            e=s.child_env(cfg,offline=True)
            assert e['CUDA_VISIBLE_DEVICES']=='0,1,3,2'
            assert e['LD_LIBRARY_PATH'].split(':')[0]==str(P.TOOLKIT/'lib64')
            assert e['STRATA_OFFLINE']=='1'
            assert all(a.count(k)==1 and a[a.index(k)+1]==v for k,v in (
                   ('--layer-split','8,20,32'),('--batch','4'),('--batch-groups','2'),
                   ('--max-context',str(P.CONTEXT)),('--kv','int8'),('--kv-resident','32768'),('--prefill','2048')))
            assert '--vision' in a and '--no-prefill-borrow' in a and '--rope-scale' not in a
            assert (('--mtp'in a) == ('--batch-mtp'in a) == (name==V.MTP))
            baked[name]=a
    # Ignore only engine-signed draft-cost receipt path differences, not any math/slot flag.
    assert baked[V.BASE]==baked[V.PLAIN]==baked[V.OVERLAP]
    script=_ScriptedEngine(t,['63']);script.max_context=P.CONTEXT
    script.info={'version':V.VERSION};script.batch=4
    serve=s.Service(script,t,template,model_name=P.PROFILE)
    h=s.serve(serve,host='127.0.0.1',port=0)
    c=Client('127.0.0.1',h.server_address[1],4,version=V.VERSION,timeout=15)
    try:
        st=c.api('/v1/status');assert st['engine']==V.VERSION and st['concurrency']['serving']==4
        assert c.api('/props')['default_generation_settings']['params']['n_predict']==-1
        assert c.api('/health')['api_key'] is False
        epoch=[];r=c.stream(msgs('Reply with 63.'),32,on_emit=epoch.append)
        assert r['content']=='63' and r['finish']=='stop' and epoch and r['max_emit_gap_s']>=0.
        samples=[]
        for n in (180,1500):
            for tag in ('012345678901234567890123','222222222233333333334444','999988887777666655554444'):
                p=ROW*n+'\nWrite an enumerated list of 80 practical tips for organizing a personal bookshelf. Start with number 1.'
                got=c.count(msgs(p,tag));assert got=={180:3508,1500:28588}[n],got
                samples.append(got)
        writer=c.count(msgs(ROW*180+'\nWrite at least 100 numbered bookshelf organization tips, with detail. Start with 1.'))
        reader=c.count(msgs(ROW*JOIN_LINES+'\nWhat is 7 times 9? Output only the number.'))
        assert 3400<=writer<=3600 and 28000<=reader<=29000
        _,_,needle=retrieval_fixture(c,49152,'cpu-release-74-needle')
        assert abs(needle-49152)<=64
        body={'model':P.PROFILE,'messages':msgs('Reply only 63.'),'max_tokens':4}
        for guard in ({'Host':'invalid.example'}, {'Origin':'https://invalid.example'}):
            c.api('/v1/chat/completions',body,headers=guard,status=403)
        for url in ('/load','/v1/unload'):
            c.api(url,{},status=409)
    finally:
        h.shutdown();h.server_close()
    print(json.dumps({'gpu_used':False,'real_model_generation':False,'frontend':'retained .73, scripted .74 INFO only',
                      'engine_argv_equal_for_engine_only_pair':True,'cold_fixture_cpu_counts':samples,
                      'join_counts':{'writer':writer,'reader':reader},'needle_cpu_count':needle,'cpu_vision':vision_check(output)},
                     sort_keys=True))


if __name__=='__main__':main(Path(sys.argv[1]))
