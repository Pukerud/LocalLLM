#!/usr/bin/env python3
"""Prepare exact Qwen4 pack and evidence as UID1000 without GPU access."""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

from localllm.qwen4 import fetch_qwen4_heretic_q8 as F
from localllm.qwen4 import qwen4_heretic_profile as P
from localllm.qwen4 import qwen4_heretic_overlay as O


def invoke(*args, timeout=1200):
    subprocess.run([str(a) for a in args], check=True, timeout=timeout, cwd=P.SOURCE)


def tool(name,*args,timeout=1200):
    invoke(P.PYTHON,'-B',P.SOURCE/'tools'/name,*args,timeout=timeout)


def write_json(path,value):
    with path.open('x') as out:
        json.dump(value,out,indent=2,sort_keys=True);out.write('\n');out.flush();os.fsync(out.fileno())


def vision_check(destination):
    from PIL import Image
    import numpy as np
    with tempfile.TemporaryDirectory(prefix='vision-',dir=destination) as tmp:
        work=Path(tmp)
        commands=[]
        for color in ('red','blue'):
            img=work/(color+'.png')
            Image.new('RGB',(64,64),color).save(img)
            commands.append(f'ENC {img} {work/(color+".bin")}\n')
        res=subprocess.run([str(P.VISION),'--mmproj',str(F.FOLDER/F.VISION),'--max-tokens','24','--threads','2'],
                           input=''.join(commands)+'QUIT\n',text=True,capture_output=True,timeout=90,check=True)
        lines=res.stdout.strip().splitlines()
        if len(lines)!=3 or lines[0]!='READY 2048 own' or not all(x.startswith('OK ') for x in lines[1:]):
            raise ValueError('Actual BF16 CPU vision protocol differs')
        values=[]
        for color in ('red','blue'):
            p=work/(color+'.bin')
            with p.open('rb') as f:
                magic,n,nx,ny,width=struct.unpack('<5i',f.read(20))
                v=np.fromfile(f,dtype='<f4')
                if (magic!=0x31455653 or n!=nx*ny or width!=2048 or n<1 or
                        v.size!=n*width or not np.isfinite(v).all()):
                    raise ValueError('CPU vision embedding header/shape/finiteness check failed')
                values.append(v)
        if np.array_equal(*values):
            raise ValueError('CPU vision red and blue were identical')
    return {'reader':'own','width':2048,'tokens':int(values[0].size//2048),'red_blue_distinct_finite':True,
            'multimodal_inference_tested':False}


def validate_trunk(original,trunk):
    from gguf_reader import GGUFFile
    from qwen4_split_gguf import merged_splits
    a,b=(GGUFFile(x) for x in (original,trunk))
    names={t.name:t for t in b.tensors}
    expected={}
    m=a.metadata
    q='qwen4exp.'
    want={'general.architecture':'qwen4exp','general.file_type':7,q+'block_count':40,q+'embedding_length':2048,
          q+'context_length':P.CONTEXT,q+'expert_count':256,q+'expert_used_count':8,'tokenizer.ggml.pre':'qwen4'}
    if any(m.get(k)!=v or b.metadata.get(k)!=v for k,v in want.items()) or m.get(q+'nextn_predict_layers',0)!=0:
        raise ValueError('Pinned Heretic geometry/quant/tokenization changed')
    splits=merged_splits(m)
    totals=Counter()
    for t in a.tensors:
        n=t.expected_bytes()
        if not n or t.offset+n>a.path.stat().st_size-a.data_start:
            raise ValueError('Original tensor range invalid')
        if t.name=='per_layer_token_embd.weight':
            if t.shape != [128,160003584] or t.type_name!='Q8_0' or t.name in names:
                raise ValueError('Q8 Engram must remain in the exact publisher file')
            totals['q8_engram_bytes']=n
            continue
        if '_exps.weight' in t.name:
            if t.type_name!='Q8_0' or t.shape[-1]!=256:
                raise ValueError('Not all routed expert tensors are original Q8_0')
            totals['q8_expert_tensors']+=1
        if t.name in splits:
            rows=t.shape[1];stride=n//rows
            pieces=splits[t.name]
            if n!=stride*rows or pieces[0][1]!=0 or pieces[0][2]!=pieces[1][1] or pieces[1][2]!=rows:
                raise ValueError('Fused row ranges do not partition the source tensor')
            for name,lo,hi in pieces:
                expected[name]=(t.type_id,[t.shape[0],hi-lo],t.offset+lo*stride,(hi-lo)*stride)
            totals['fused_tensors_split']+=1
        else:
            expected[t.name]=(t.type_id,t.shape,t.offset,n)
    if set(names)!=set(expected) or totals['q8_expert_tensors']!=120 or totals['fused_tensors_split']!=140 or not totals['q8_engram_bytes']:
        raise ValueError('Unexpected or missing trunk tensors or Engram')
    with original.open('rb') as src,trunk.open('rb') as dst:
        for name,x in sorted(expected.items(),key=lambda item:item[1][2]):
            kind,shape,offset,count=x;t=names[name]
            if t.type_id!=kind or t.shape!=shape or t.expected_bytes()!=count:
                raise ValueError('Split view changed tensor type/shape: '+name)
            src.seek(a.data_start+offset);dst.seek(b.data_start+t.offset)
            while count:
                n=min(count,4*1024**2)
                first=src.read(n)
                if len(first)!=n or first!=dst.read(n):
                    raise ValueError('Fused split is not byte-exact: '+name)
                count-=n;totals['trunk_bytes_verified']+=n
    return dict(totals, trunk_tensors=len(expected), shape='40×2048, 256 experts top 8')


def prepare_state_roots():
    # Create only empty, separate private namespaces. Never clear or seed a live history.
    for path in (P.STATE_HOME, P.TRIAL_HOME):
        if any(p.is_symlink() for p in path.parents):
            raise ValueError('Symlinked Qwen4 state parent')
        path.mkdir(mode=0o700, exist_ok=True)
        P.state_check(path)


def prepare(attachments_only):
    if os.geteuid()!=1000 or os.environ.get('CUDA_VISIBLE_DEVICES')!='' or Path(sys.prefix)!=P.RUNTIME/'venv':
        raise ValueError('Use the separate UID1000 Qwen4 virtual environment with GPUs hidden')
    os.umask(0o077)
    sys.path.insert(0,str(P.SOURCE/'tools'))
    lock=os.open(P.DATA/'prepare.lock',os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600)
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    O.verify(P.RUNTIME/'source')
    F.verify(F.FOLDER/F.VISION,F.VISION)
    F.verify(F.FOLDER/F.DRAFT,F.DRAFT)
    receipt=P.DATA/'cpu-vision.json'
    if not receipt.exists():write_json(receipt,vision_check(P.DATA))
    print('Publisher BF16 CPU vision: verified 2048D/finite/distinct images',flush=True)
    if not P.MTP.exists():
        stage=Path(tempfile.mkdtemp(prefix='mtp-stage-',dir=P.DATA))
        tool('mtp_qwen4_rt.py','--gguf',F.FOLDER/F.DRAFT,'--out',stage)
        if set(x.name for x in stage.iterdir())!={'experts.bin','experts.txt','dense.bin','dense.txt'}:
            raise ValueError('Unexpected Qwen4 Q8 MTP runtime files')
        os.rename(stage,P.MTP)
    if attachments_only:
        return
    if P.MANIFEST.exists():
        P.ready(full=True)
        prepare_state_roots()
        return
    F.verify(F.FOLDER/F.MODEL,F.MODEL)
    if shutil.disk_usage(P.DATA).free < 155*1024**3:
        raise ValueError('Insufficient free disk for derived trunk and reserve')
    if P.DERIVED.exists():raise ValueError('Prior derived phase exists but no manifest; inspect without overwrite')
    stage=Path(tempfile.mkdtemp(prefix='trunk-stage-',dir=P.DATA))
    trunk=stage/P.TRUNK.name;pack=stage/P.PACK.name
    tool('qwen4_split_gguf.py','--gguf',F.FOLDER/F.MODEL,'--out',trunk)
    inventory=validate_trunk(F.FOLDER/F.MODEL,trunk)
    print('Verified all retained trunk bytes and all routed experts:',inventory,flush=True)
    tool('iq_pack.py','--gguf',trunk,'--out',pack,'--compat-bf16')
    tool('make_profile.py','--no-base','--n-layer','40','--n-expert','256','--out',stage/P.SEED.name)
    tokens=json.loads((pack/'tokenizer/tokenizer.json').read_text())
    if tokens.get('pre')!='qwen4' or tokens.get('ignore_merges') is not True:
        raise ValueError('Wrong Qwen4 tokenizer rule')
    if (pack/'experts.bin').exists():raise ValueError('Require byte-exact original Q8 experts, not intermediate blobs')
    os.rename(stage,P.DERIVED)
    deps=[]
    venv=P.RUNTIME/'venv'
    for path in sorted((venv/'lib/python3.10/site-packages').rglob('*')):
        if path.is_file() and '__pycache__' not in path.parts:
            if path.is_symlink():raise ValueError('Unexpected Python dependency symlink')
            deps.append([str(path.relative_to(venv)),path.stat().st_size,F.digest(path)])
    m={'source':O.SOURCE_PIN,'serve':O.SERVE_PIN,'model_revision':F.REVISION,'arch':'qwen4exp/q4_lite',
       'context':P.CONTEXT,'activation_allowed':False,'gpu_inference_tested':False,'inventory':inventory,
       'vision':json.loads(receipt.read_text()),'files':[P.record(p) for p in P.expected_paths()],
       'python_packages':deps}
    tmp=P.MANIFEST.with_suffix('.stage')
    write_json(tmp,m)
    P.ready(manifest=tmp)
    prepare_state_roots()
    os.rename(tmp,P.MANIFEST)
    print('Offline provenance/data ready; no GPU work or activation permitted by this record.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attachments-only',action='store_true')
    prepare(parser.parse_args().attachments_only)
