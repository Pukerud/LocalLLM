"""Build-only SM86 mode-8 audit and CPU launch tests; no CUDA or engine execution.

python3 -ISB tests/check_qwen4_mode8.py SOURCE STOCK_BUILD NEW_SCRATCH
Same trusted offline environment as check_qwen4_startup.py. No private direct
build required. The only executables made are two driver-free CPU recorders.
"""
from collections import Counter
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_qwen4_startup as startup
from check_qwen4_startup import base
import mode8
import qwen4_mode8_trace as symbolic

OBJ = 'iq_kernels.cu.o'
ARCH = '--generate-code=arch=compute_86,code=[sm_86]'
SOURCE = '443cd23d9e203e7a73a42ae3c3333ef95e9003bd79da63d0463bb2b7d007da22'
# Static SM86 instruction words (both halves, including scheduling), NOT times.
CODE = {
    'native_gu_fused_kernel': ('e23935ef3bc6cb3d4c64e5669ef8fefa694538ebb6a6d6489be4944d0c4694a7', 2992, 64),
    'native_down_lds_kernel': ('cc20f39e6db095d9507692f7b37120b4762ab21ce2fba6eb21081d49e4637271', 4192, 80),
    'q4_eight_gu': ('a80ece079fc3f9d90adee4b7679cad5e3452f5f153db2284da445accfb6e142e', 1712, 63),
    'q4_eight_down': ('6848edab5629b6b920eedb1ce0da71d753b98ffe4a67458581a0a34ada01b193', 1464, 40),
}
# Inserting entries renumbers the compiler's branch labels. Pin the source
# build separately; no instructions, targets or arguments may change.
NATURAL_PTX = {
    'native_gu_fused_kernel': ('7e97d12eff46fac98242f62d700dd8c479f833e6e81809b30fa3841bda46e4a1', 0, 1, 106),
    'native_down_lds_kernel': ('923b87ef0f94c43efb446a610e1a98e958d959666b91e36bbf31a8b3ff2e4120', 54, 56, 163),
}
ORIGINAL_PTX = {
    'native_gu_fused_kernel': '7bfe14eabe79a8bd835b6caf1991bd89c42543d81da291e06c4c1b1eb77d6852',
    'native_down_lds_kernel': '0186185a910b0743cf8cfe4877b18c7017cac54de7d98537faf9730a6403b902',
}
PTX = {'q4_eight_gu': '971bfc7b4d41621ce5f9b6cfc8c49a5727bbc07c11cad88741578a220531b929',
       'q4_eight_down': 'f578422c49040830cc0a908329bda45bbfdeb32126502f780c8f9827a5aa2d1b'}


def instructions(obj, out):
    # CUDACC gives internal-linkage symbols a file-dependent suffix. Normalize
    # only that spelling, never an instruction word or part of a template ID.
    anon = re.compile(r'_GLOBAL__N__[0-9a-f]+_\d+_iq_kernels_cu_[0-9a-f]{8}')
    words = re.compile(r'/\* (0x[0-9a-f]{16}) \*/')
    address = re.compile(r'/\*([0-9a-f]+)\*/')
    result, arches = {}, []
    def save():
        if name:
            assert n and len(data) == 2*n and name not in result
            result[name] = (base.sha(''.join(data).encode('ascii')), n)
    with tempfile.TemporaryFile(mode='w+t', dir=out) as dump:
        subprocess.run(['cuobjdump', '-sass', obj], cwd=out, stdout=dump, stdin=subprocess.DEVNULL,
                       check=True, timeout=240)
        dump.seek(0)
        name = None
        for line in dump:
            if line.startswith('arch = '):
                arches.append(line.split()[-1])
            if 'Function : ' in line:
                save()
                name = anon.sub('_anon_iq_kernels_', line.split('Function : ')[1].strip())
                n, data = 0, []
            elif name:
                pc = address.search(line)
                if pc:
                    assert int(pc[1],16) == 16*n and len(data) == 2*n, name
                    n += 1
                data.extend(words.findall(line))
        save()
    assert arches == ['sm_86']
    return result


def device(stock, candidate, out):
    before, after = (instructions(p, out) for p in (stock, candidate))
    assert len(before) == 730 and len(after) == 732
    assert all(after.get(k) == v for k,v in before.items())
    info = base.run('cuobjdump', '-res-usage', candidate, cwd=out).decode()
    new = set(after)-set(before)
    for key, (digest, size, registers) in CODE.items():
        name, = [k for k in after if key+'ILi8E' in k]
        assert (name in new) == (key in PTX) and after[name] == (digest,size), key
        res, = re.findall(r'Function '+re.escape(name)+r':\s*([^\n]+)', info)
        shared = 0 if 'down' in key else 1024
        assert res.startswith(f'REG:{registers} STACK:0 SHARED:{shared} LOCAL:0 CONSTANT[0]:488 '), res
        print(key, 'slots', size, 'regs', registers, 'shared (static)', shared)
    assert base.run('nm', '-u', candidate, cwd=out) == base.run('nm', '-u', stock, cwd=out)
    print('730 existing instruction streams unchanged; exactly two new SM86 kernels')


def arithmetic(body, down):
    # Compiler-specific companion PTX. Check the signed two-DP4A chain,
    # independent half scales, one rounded FMA per term and full warp masks.
    assert not re.search(r'\.ftz|\.local\b|\.approx\.div|\.fast\b', body)
    assert re.findall(r'bar\.sync\s+(\d+);',body) == ['0']*(2 if down else 3)
    def immediate(reg):
        value, = re.findall(r'^\s*(\S+)\s+'+reg+r', (.*?);',body,re.M)
        assert value[0] == 'mov.u32'
        return int(value[1])
    shuffles = re.findall(r'shfl\.sync\.bfly\.b32\s+.*?, .*?, (%r\d+), (%r\d+), (%r\d+);',body)
    assert len(shuffles) == body.count('shfl.') == (100 if down else 110)
    steps = Counter()
    for offset, limit, mask in shuffles:
        assert immediate(limit) == 31 and immediate(mask) == -1
        steps[immediate(offset)] += 1
    assert steps == Counter({i:20 if down else 22 for i in (16,8,4,2,1)})
    dots = re.findall(r'dp4a\.s32\.s32\s+(%r\d+), %r\d+, %r\d+, (%r\d+);',body)
    assert len(dict(dots)) == len(dots) == body.count('dp4a.') == 80
    heads, tails = set(), set()
    for dst, previous in dots:
        if previous in heads:
            heads.remove(previous)
            tails.add(dst)
        else:
            assert immediate(previous) == 0
            heads.add(dst)
    assert not heads and len(tails) == 40
    converted = dict(re.findall(r'cvt\.rn\.f32\.s32\s+(%f\d+), (%r\d+);',body))
    assert len(converted) == 40 and set(converted.values()) == tails
    half = set(re.findall(r'cvt\.f32\.f16\s+(%f\d+),',body))
    products = {p for p,a,b in re.findall(r'\bmul\.f32\s+(%f\d+), (%f\d+), (%f\d+);',body)
                if a != b and a in half and b in half}
    fma = re.findall(r'fma\.rn\.f32\s+(%f\d+), (%f\d+), (%f\d+), (\S+);',body)
    assert len(fma) == body.count('fma.') == 40 and {c for _,_,c,_ in fma} == set(converted)
    assert {p for _,p,_,_ in fma} == products and len(products) == 40
    acc = {d:a for d,_,_,a in fma}
    assert len(acc) == 40
    if down:
        first = {d for d,a in acc.items() if a == '0f00000000'}
        assert len(first) == 20 and {a for d,a in acc.items() if d not in first} == first
        assert body.count('st.global.') == body.count('st.global.f32') == 20
    else:
        # GU iterates over four pairs of terms. The second FMA of each
        # pair writes the accumulator read by the first on the next trip.
        assert all(a != d and acc.get(a) == d for d,a in acc.items())
        assert body.count('div.rn.f32') == 3 and body.count('ex2.approx.f32') == 1
        assert body.count('st.global.') == 2 and 'st.global.u8' in body and 'st.global.v2.u16' in body


def companion(natural, text):
    def entry(unit, key, pin):
        body, = re.findall(r'^(?:\.visible )?\.entry \w*'+key+r'ILi8E[\s\S]*?^}',unit,re.M)
        assert base.sha(body.encode()) == pin
        return body
    assert 'q4_eight_' not in natural
    entries = {}
    for key, (digest, old, new, count) in NATURAL_PTX.items():
        body = entry(natural, key, digest)
        label = f'$L__BB{old}_'
        retained = entry(text, key, ORIGINAL_PTX[key])
        assert body.count(label) == count and body.replace(label, f'$L__BB{new}_') == retained
        entries[key] = body
    for key, digest in PTX.items():
        entries[key] = body = entry(text, key, digest)
        down = 'down' in key
        arithmetic(body, down)
        for old,new in [('bar.sync','bar.arrive'), ('dp4a.s32.s32','dp4a.u32.s32'),
                        ('fma.rn.f32','fma.rz.f32'), ('mul.f32','mul.ftz.f32'),
                        ('shfl.sync.bfly','shfl.sync.down'), ('st.global.', 'st.shared.')]:
            assert old in body
            try:
                arithmetic(body.replace(old,new,1),down)
            except (AssertionError,ValueError):
                continue
            raise AssertionError('Mutation survived: '+old)
    print('PTX chains, barriers, full warp masks and output sites; rejected 12 mutations')
    for old,new,_ in mode8.PAIRS:
        down = 'down' in new
        cases, refused = symbolic.compare(entries[old], entries[new], down)
        assert (cases, refused) == ((8,24) if down else (9,29))
        print(new, cases, 'symbolic block cases matched; rejected', refused, 'trace mutations')


def reassemble(obj, ptx, folder):
    # Tie the actual traced inputs to both compiled objects. Compare the
    # entire extracted SM86 ELF, not just its text sections. Local names in
    # the candidate depend on the new source directory, so compare each
    # object's cubin with its own reassembly in the same build, byte for byte.
    folder.mkdir(mode=0o700)
    tools = Path(os.environ['CUDACXX']).parent
    before = base.digest(obj), base.digest(ptx)
    result = base.run(tools/'cuobjdump', '-xelf', 'all', obj, cwd=folder)
    extracted, = folder.iterdir()
    assert extracted.name == 'iq_kernels.cu.1.sm_86.cubin'
    assert result.split() == [b'Extracting', b'ELF', b'file', b'1:', extracted.name.encode()]
    rebuilt = folder/'reassembled.cubin'
    with (folder/'ptxas.log').open('xb') as log:
        subprocess.run([tools/'ptxas','-arch=sm_86','-m64','-v',ptx,'-o',rebuilt], cwd=folder,
                       stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=360)
    for p in (extracted, rebuilt):
        st = p.lstat()
        assert st.st_mode == stat.S_IFREG | 0o600 and st.st_uid == 1000 and st.st_nlink == 1
    assert extracted.read_bytes() == rebuilt.read_bytes()
    assert before == (base.digest(obj), base.digest(ptx))
    print(folder.name, 'PTX reassembly matches full embedded SM86 cubin:', st.st_size, base.digest(extracted))
    return before


def dependencies(args, source, build, out, name):
    cmd = args.copy()
    cmd[cmd.index('-c')] = '-M'
    file = out/(name+'.d')
    cmd[cmd.index('-o')+1] = str(file)
    base.run(*cmd, cwd=build)
    target, paths = file.read_text().replace('\\\n',' ').split(':')
    assert target.strip() == 'iq_kernels.o'
    unit, *headers = [Path(p).resolve(strict=True) for p in paths.split()]
    assert unit == source and len(headers) == len(set(headers)) == 379
    # The command vector already pins the paths of this specific private
    # toolchain. Include all transitively included kit and engine headers.
    digest = base.sha(json.dumps({str(p):base.digest(p) for p in headers},sort_keys=True).encode())
    assert digest == 'd6481c0ca29c1797eb4d29a58ecf9a7a8cfa68e6875a7c21607e19ad52091f2b'


def switches(args, modified, build, out):
    # Preprocess both the original and the generated unit. This compares
    # tokens with whitespace folded, separately from disabled object identity.
    def tokens(cmd):
        assert cmd[-2] == '-o'
        cmd = cmd[:-2]
        cmd[cmd.index('-c')] = '-E'
        text = base.run(*cmd,cwd=build).decode()
        lines = [s for s in text.splitlines() if not re.match(r'^#\s*\d+',s)]
        return ' '.join(' '.join(lines).split())
    def flag(cmd, value):
        return cmd[:-2]+['-D'+mode8.FLAG+'='+value]+cmd[-2:]
    baseline = tokens(args)
    assert 'q4_eight' not in baseline and tokens(modified) == baseline
    for value in ('0','2'):
        assert tokens(flag(modified,value)) == baseline
    assert tokens(flag(modified,'1')).count('q4_eight_') == 4
    for q4 in ([],['-DSTRATA_Q4_OPT=0']):
        def set_q4(cmd):
            pos = cmd.index('-DSTRATA_Q4_OPT=1')
            return cmd[:pos]+q4+cmd[pos+1:]
        assert tokens(set_q4(args)) == tokens(set_q4(flag(modified,'1')))
    # Isolated preprocessor checks, NOT builds or tests of other backends.
    source = (mode8.ENABLE+mode8.CHECK+'enabled\n#endif\n').encode()
    options = [mode8.FLAG+'=1','STRATA_Q4_OPT=1','__linux__','__x86_64__','__CUDACC__']
    def check(flags, on=False, refuse=False):
        cmd = [os.environ['CXX'],'-undef','-E','-P','-x','c++',*('-D'+x for x in flags),'-']
        result = subprocess.run(cmd,input=source,capture_output=True,cwd=out,timeout=15)
        if refuse:
            assert result.returncode and b'The local mode-8 test requires SM86 only' in result.stderr
        else:
            assert result.returncode == 0 and not result.stderr and (b'enabled' in result.stdout) == on
    check(options,True)
    check(options+['__CUDA_ARCH__=860'],True)
    for missing in options:
        check([v for v in options if v != missing])
    for extra in ('__HIPCC__','STRATA_USE_HIP','STRATA_USE_SYCL','STRATA_GPU_METAL'):
        check(options+[extra])
    for arch in ('800','890'):
        check(options+['__CUDA_ARCH__='+arch],refuse=True)
    print('Disabled CUDA preprocessing, Q4 gates and isolated backend/SM guards passed')


def normalized(obj):
    # The FILE symbol embeds nvcc's per-process temporary name. Permit only
    # its eight hex digits, once, in .strtab. Compare every other object byte,
    # including all host code, relocations, constants and the entire fatbin.
    data = obj.read_bytes()
    marker, = re.finditer(rb'tmpxft_([0-9a-f]{8})_00000000-6_iq_kernels\.cudafe1\.cpp\0',data)
    sections = base.run('readelf','-SW',obj,cwd=obj.parent)
    (start,size), = re.findall(rb'\] \.strtab\s+STRTAB\s+0+\s+([0-9a-f]+)\s+([0-9a-f]+)\s',sections)
    assert int(start,16) <= marker.start() < marker.end() <= int(start,16)+int(size,16)
    symbols = base.run('readelf','-sW',obj,cwd=obj.parent)
    assert len(re.findall(rb'FILE\s+LOCAL\s+DEFAULT\s+ABS '+re.escape(marker[0][:-1])+rb'$',symbols,re.M)) == 1
    return data[:marker.start(1)]+b'00000000'+data[marker.end(1):]


def warnings(log, raw, unit):
    before, after = (p.read_text().splitlines() for p in (raw,unit))
    observed = Counter()
    for line in log.read_text().splitlines():
        if not re.search(r'\bwarning\b',line,re.I):
            continue
        if line.startswith('Remark: The warnings can be suppressed'):
            continue
        found = re.fullmatch(r'.*iq_kernels.cu\((\d+)\): warning (#\d+-D: .*)',line)
        assert found, line
        n = int(found[1])
        original = n if n <= 6336 else n-len(after)+len(before)
        assert before[original-1] == after[n-1]
        observed[original,found[2]] += 1
    assert sum(observed.values()) == 12
    return observed


def build_only(source, build, out, stock):
    assert not any(k in os.environ for k in ('NVCC_PREPEND_FLAGS','NVCC_APPEND_FLAGS','CPATH','CPLUS_INCLUDE_PATH',
                   'C_INCLUDE_PATH','GCC_EXEC_PREFIX','COMPILER_PATH','LD_PRELOAD','LD_AUDIT'))
    tools = Path(os.environ['CUDACXX']).parent
    for name,sha in [('ptxas','983b0e9283855979f42cebfd80d43f9b6e786eb84f03f7570bf941c4d3a3c461'),
                     ('cudafe++','d9a634eec8f41435491a85db6c2d217103b130643ad536603ac664da4a7c002b'),
                     ('fatbinary','d51fc4470cbaccbcbf3754b0fe13535be75dc74ca44d8e5c0377f86e86a3f852'),
                     ('../nvvm/bin/cicc','3580897800493d133b192f3873ea85e0e3e616b2da3a2e163752f8c3491bd9ef')]:
        assert base.digest(tools/name) == sha, name
    for name, sha in [('nvcc','df9974db233a0b7a6c6d59c0e5d74e011566104098bcb3553495ff1b95bdeaf6'),
                      ('cuobjdump','5a26d5abd391fb60e1d95f8d3d15d3467bd9515c496e187f1b1cbec225f67d9c'),
                      ('nvdisasm','544018f6d03bbe9ed1c0fba206c37815bd53494678c1cfef7f3827eef10bfab4')]:
        assert base.digest(Path(shutil.which(name))) == sha
    assert shutil.which('nvcc') == os.environ['CUDACXX']
    assert base.digest(Path(os.environ['CXX'])) == 'b5e3d8e5fe2eb4552b39c1f2e5266b1ec0d71697e4eba4f639fd0a177ce8865a'
    for dest, path in [('LICENSE',HERE.parent/'scripts/hy41-strata/LICENSE.strata'),
                       ('LICENSE.ggml',source/'engine/third_party/ggml/LICENSE')]:
        data = path.read_bytes()
        assert base.sha(data) == base.NOTICES[dest]
        with (out/dest).open('xb') as f:
            f.write(data)
    original = source/mode8.UNIT
    raw = original.read_bytes()
    assert mode8.render(raw) == raw
    unit = out/original.name
    with unit.open('xb') as f:
        f.write(mode8.render(raw,enabled=True))
    assert base.digest(unit) == SOURCE
    row, = [r for r in json.loads((build/'compile_commands.json').read_bytes()) if r['file'] == str(original)]
    args = shlex.split(row['command'])
    assert base.sha('\0'.join(args).encode()) == startup.VECTORS[OBJ] and stock == build/row['output']
    assert ARCH in args and '-DSTRATA_Q4_OPT=1' in args and not any('fast_math' in a for a in args)
    natural = args.copy()
    args[args.index(str(original))] = str(unit)
    args.insert(args.index('-o'), '-I'+str(original.parent))
    switches(natural,args,build,out)
    args.append('-D'+mode8.FLAG+'=1')
    dependencies(natural,original,build,out,'original')
    dependencies(args,unit,build,out,'candidate')
    print('379 pinned dependencies matched on both units')
    off, obj, ptx = out/'original.o', out/OBJ, out/'eight.ptx'
    original_ptx = out/'original.ptx'
    for dest in (off,original_ptx,obj,ptx):
        original_build = dest in (off,original_ptx)
        cmd = (natural if original_build else args).copy()
        cmd[cmd.index('-o')+1] = str(dest)
        if dest.suffix == '.ptx':
            cmd[cmd.index('-c')] = '--ptx'
            cmd[cmd.index(ARCH)] = '-arch=compute_86'
        elif dest == obj:
            cmd.append('--ptxas-options=-v')
        with (out/(dest.name+'.log')).open('xb') as f:
            subprocess.run(cmd, cwd=build, check=True, stdin=subprocess.DEVNULL, stdout=f,
                           stderr=subprocess.STDOUT, timeout=360)
        st = dest.lstat()
        assert st.st_uid == 1000 and st.st_nlink == 1 and st.st_mode == stat.S_IFREG | 0o600
        if dest == off:
            assert normalized(stock) == normalized(off)
            print('Original-source rebuild identical except nvcc temporary FILE name')
            reference = warnings(out/(dest.name+'.log'),original,original)
        else:
            assert warnings(out/(dest.name+'.log'),original,original if original_build else unit) == reference
    logs = (out/(obj.name+'.log')).read_text().split('Compiling entry function')
    details = [block for block in logs if 'q4_eight_' in block]
    assert len(details) == 2 and all('0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads' in b for b in details)
    inputs = (stock, original_ptx, obj, ptx)
    pins = reassemble(stock, original_ptx, out/'stock') + reassemble(obj, ptx, out/'specialized')
    assert pins[0] == startup.STUBS[OBJ]
    companion(original_ptx.read_text(), ptx.read_text())
    device(stock,obj,out)
    assert tuple(map(base.digest, inputs)) == pins
    assert base.digest(unit) == SOURCE and base.digest(original) == mode8.PIN
    dependencies(args,unit,build,out,'recheck')
    return obj


def check(source, build, out):
    startup.prepare(out, source, build)
    objects = startup.verify(source,build,None)
    profile = startup.recipe()
    startup.excerpts(source,out)
    new = build_only(source,build,out,objects[OBJ])
    digest = base.digest(new)
    cases = list(startup.cases(profile))
    keys = {'eight-expdec':'EXPDEC', 'old-iq':'OLD_IQ_MMVQ', 'no-sub':'NO_SUB16_GU', 'split':'KQ_SPLIT'}
    for label,key in keys.items():
        for val in ('1','2','1extra','0','0extra',''):
            name = label if val == '1' else label+'-'+(val or 'empty')
            cases.append((name,4,'full',profile | {key:val}))
    for label,delta in [('split-old',dict(KQ_SPLIT='1',OLD_IQ_MMVQ='1')),
                        ('split-no-sub',dict(KQ_SPLIT='1',NO_SUB16_GU='1')),
                        ('zeroes',dict.fromkeys(keys.values(),'0')), ('empty',dict.fromkeys(keys.values(),''))]:
        cases.append((label,4,'full',profile | delta))
    assert len(cases) == len({row[0] for row in cases}) == 51
    for candidate in (False,True):
        units = objects | {OBJ:new} if candidate else objects
        exe = startup.recorder(source,build,units,out,False,mode8=candidate)
        for args in cases:
            startup.run_case(exe,False,*args,mode8=candidate)
    assert startup.verify(source,build,None) == objects and startup.recipe() == profile and base.digest(new) == digest
    print('PASS',2*len(cases),'fresh CPU processes, mode-8 object',digest,'no GPU execution or inference')


if __name__ == '__main__':
    source, build, out = map(Path,sys.argv[1:])
    check(source.resolve(strict=True),build.resolve(strict=True),out)
