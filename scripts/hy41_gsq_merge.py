#!/usr/bin/env python3
"""Exact GSQ Q3_K_S + GCSA rank-64 derivative. Never patches or removes a publisher file."""
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import time

from hy41_gsq_intake import BASE, DERIVED_BYTES, PINS, ROOT, gate, require, trusted

OUTPUT = 'Hy4.1-flash-GSQ-RCO-Q3_K_S-GCSA-F16.gguf'
ADAPTER = 'adapter_model.safetensors'
HEADER = 5491328
IN_SHA = 'd468724ee2f06f0d2ee09f2a0d084afb913d5a296d6b56263389613cbb633815'
OUT_SHA = '0616b481d47ac9739a93f25182d88b98dc10b7549a5b4149c4aaf79853d70fd7'
SAMPLE_SHA = '1eb0f0ae8fea57b1614192687fbf03b141824fd99c3d2a290a76fc383740f9cf'
MODULES = {'self_attn.o_proj': 'attn_output', 'mlp.shared_experts.down_proj': 'ffn_down_shexp',
           'mlp.routed_expert_up_proj': 'ffn_routed_up'}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def identity(path):
    s = trusted(path)
    return s.st_dev, s.st_ino, s.st_size, s.st_ctime_ns, s.st_mtime_ns


def file_hash(path):
    before = identity(path)
    h = hashlib.sha256()
    with path.open('rb') as f:
        while block := f.read(8 << 20):
            h.update(block)
            if f.tell() % (1 << 30) == 0:
                gate()
    require(before == identity(path), 'File changed during digest')
    return h.hexdigest()


def lora(data):
    require(len(data) == PINS[ADAPTER][1] and digest(data) == PINS[ADAPTER][2], 'Unknown adapter')
    end = 8+int.from_bytes(data[:8], 'little')
    require(end == 27464, 'Adapter metadata size')
    entries = json.loads(data[8:end])
    require(len(entries) == 192, 'Incomplete adapter')
    cursor = 0
    for item in sorted(entries.values(), key=lambda i: i['data_offsets'][0]):
        size = 2*math.prod(item['shape'])
        require(item['dtype'] == 'BF16' and item['data_offsets'] == [cursor, cursor+size], 'Adapter storage')
        cursor += size
    require(end+cursor == len(data), 'Adapter trailing bytes')
    targets = {}
    for layer in range(8,40):
        for source,role in MODULES.items():
            prefix = f'base_model.model.model.layers.{layer}.{source}.lora_'
            a,b = [entries[prefix+k+'.weight'] for k in 'AB']
            width = a['shape'][1]
            require(a['shape'] == [64,width] and b['shape'] == [3072,64], 'LoRA geometry')
            require(width in ((8192,16384) if role=='attn_output' else (1536,)), 'LoRA projection width')
            def values(item):
                lo,hi = item['data_offsets']
                return data[end+lo:end+hi]
            targets[f'blk.{layer}.{role}.weight'] = (width,values(a)+values(b))
    return targets


def layout(header, targets):
    # Pinned GGUF v3 only. Preserve metadata verbatim, including tokenizer and PLE hash geometry.
    require(len(header)==HEADER and digest(header)==IN_SHA, 'GSQ header not pinned')
    require(struct.unpack_from('<4sIQQ',header)==(b'GGUF',3,1379,79), 'Unexpected GGUF version')
    offset = header.index(struct.pack('<Q',13)+b'output.weight')
    out = bytearray(header)
    rows = []
    for _ in range(1379):
        length, = struct.unpack_from('<Q',header,offset)
        name = header[offset+8:offset+8+length].decode('ascii')
        offset += length+8
        rank, = struct.unpack_from('<I',header,offset)
        shape = struct.unpack_from('<'+'Q'*rank,header,offset+4)
        offset += 4+rank*8
        kind,pos = struct.unpack_from('<IQ',header,offset)
        rows.append((pos,name,kind,shape,offset))
        offset += 12
    rows.sort()
    require(0<=HEADER-offset<32 and rows[0][0]==0 and len({r[1] for r in rows})==1379, 'Tensor directory')
    dest = 0
    plan = []
    for (pos,name,kind,shape,off),end in zip(rows,[r[0] for r in rows[1:]]+[PINS[BASE][1]-HEADER]):
        require(pos%32==0 and end>pos and end%32==0, 'Invalid source offset')
        change = name in targets
        if change:
            require(shape==(targets[name][0],3072) and kind in (8,12,13,23,30), 'Unrecognized LoRA base')
        struct.pack_into('<IQ',out,off,1 if change else kind,dest)
        size = 2*math.prod(shape) if change else end-pos
        plan.append((name,kind,HEADER+pos,end-pos,HEADER+dest,size))
        dest += size
    require(HEADER+dest==DERIVED_BYTES and sum(row[0] in targets for row in plan)==96 and digest(out)==OUT_SHA,
            'Derived layout differs from independent header fixture')
    return bytes(out),plan


def main():
    require(os.getuid()==os.geteuid()==1000 and os.getenv('CUDA_VISIBLE_DEVICES')=='', 'GPU-hidden UID1000 only')
    os.umask(0o077)
    gate()
    require(ROOT.resolve()==ROOT and ROOT.stat().st_uid==1000 and not ROOT.stat().st_mode&0o077, 'Unsafe workspace')
    source,final,part = ROOT/BASE,ROOT/OUTPUT,ROOT/(OUTPUT+'.part')
    require(not any(os.path.lexists(p) for p in (final,part,ROOT/'merge.json')), 'No adoption or overwrite')
    initial = {n:identity(ROOT/n) for n in PINS}
    for n,(_,size,sha) in PINS.items():
        require(initial[n][2]==size and file_hash(ROOT/n)==sha, 'Independent disk verification failed: '+n)
        print('Disk verified',n,flush=True)
    targets = lora((ROOT/ADAPTER).read_bytes())
    helper = Path(__file__).resolve().with_name('hy41_gsq_rows')
    require(helper.is_file() and not helper.is_symlink() and helper.stat().st_uid==1000 and not helper.stat().st_mode&0o022, 'Untrusted helper')
    samples = {}
    changed = values = 0
    energy = error = 0.0
    original = hashlib.sha256()
    result = hashlib.sha256()
    with source.open('rb') as src, part.open('xb') as out:
        def read(n):
            data = src.read(n)
            require(len(data)==n, 'Short model read')
            original.update(data)
            return data
        def write(data):
            require(out.write(data)==len(data), 'Short model write')
            result.update(data)
        header,plan = layout(read(HEADER),targets)
        write(header)
        check = 0.0
        for name,kind,old,length,new,size in plan:
            require(src.tell()==old and out.tell()==new, 'Streaming offset changed')
            if name in targets:
                gate()
                width,matrix = targets[name]
                proc = subprocess.run([str(helper),str(kind),str(width)],input=matrix+read(length),
                                      capture_output=True,check=True,timeout=55)
                require(len(proc.stdout)==size, 'Merge row count')
                count,e,r = proc.stderr.split()
                changed += int(count)
                values += size//2
                energy += float(e)
                error += float(r)
                group = int(digest(name.encode())[:10],16) % (3072//16)
                samples[name] = proc.stdout[group*32*width:(group+1)*32*width]
                write(proc.stdout)
                if len(samples)%16==0:
                    print('Finite projections',len(samples),'of 96',flush=True)
            else:
                while length:
                    if time.monotonic()-check>2:
                        gate()
                        check = time.monotonic()
                    n = min(8 << 20,length)
                    write(read(n))
                    length -= n
        require(not src.read(1) and original.hexdigest()==PINS[BASE][2], 'Backbone changed')
        require(out.tell()==DERIVED_BYTES and values==1711276032 and len(samples)==96, 'Incomplete derivative')
        require(digest(b''.join(samples[k] for k in sorted(samples)))==SAMPLE_SHA, 'Independent F16 rows differ')
        require(math.isfinite(energy) and energy>0 and 0<=error<0.001*energy, 'LoRA update lost to rounding')
        out.flush()
        os.fsync(out.fileno())
    gate()
    require(file_hash(part)==result.hexdigest() and trusted(part).st_blocks*512>=DERIVED_BYTES, 'Derivative readback')
    require(initial=={n:identity(ROOT/n) for n in PINS}, 'Source files changed during merge')
    report = {'sources': PINS,'name': OUTPUT,'size': DERIVED_BYTES,'sha256': result.hexdigest(),
              'tensors':len(plan),'projections':len(samples),'merged_values':values,'changed_vs_rounded_base':changed,
              'rounding_l2_vs_update':math.sqrt(error/energy),'sample_sha256':SAMPLE_SHA,'header_sha256':OUT_SHA}
    gate()
    with (ROOT/'merge.json').open('x') as rec:
        json.dump(report,rec,sort_keys=True)
        rec.flush()
        os.fsync(rec.fileno())
    os.link(part,final,follow_symlinks=False)
    part.unlink()
    trusted(final)
    fd = os.open(ROOT,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    print('GSQ_MERGE_OK',json.dumps({k:v for k,v in report.items() if k!='sources'}),flush=True)


if __name__ == '__main__':
    main()
