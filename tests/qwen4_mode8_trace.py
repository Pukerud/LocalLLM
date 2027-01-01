"""Differential symbolic trace of the four pinned .74 companion PTX entries.

Not a PTX runtime. Resolve integer address/control operations for synthetic
blocks. Intern ordered floating-point and packed operations, never evaluate
floats. Each memory input is labelled by its byte address and load width.
Only the specified compiler subset is supported. No CUDA dependencies.
"""
from collections import Counter
import operator
import re

# Separate symbolic base addresses, including an expert blob crossing 4 GiB.
GROUP, START, USED, MAP, X, OUT = (i << 40 for i in range(1, 7))
BLOB = (8 << 40) - 16384
RES = 16384
PARAM = {0: GROUP, 1: START, 2: USED, 3: MAP, 4: X, 6: OUT}
LAYOUT = {8: 2048, 16: 512, 24: 2176, 32: 544, 40: 1114112, 48: 2228224}
CMP = dict(ge=operator.ge, gt=operator.gt, lt=operator.lt, eq=operator.eq, ne=operator.ne)
SYMBOLIC = set('''cvt.f32.f16 cvt.rn.f32.s32 cvt.rn.f16.f32 cvt.rzi.f32.f32 cvt.rzi.s32.f32 cvt.u16.u32
    mul.f32 mul.rn.f32 add.f32 add.rn.f32 add.rz.f32 max.f32 abs.f32 copysign.f32 selp.f32
    div.rn.f32 ex2.approx.f32 setp.gt.f32 setp.lt.f32 setp.eq.f32 dp4a.s32.s32 fma.rn.f32'''.split())
STORES = {'st.global.u8', 'st.global.v2.u16', 'st.global.f32'}
MASK = (1 << 32)-1
ARITY = [set(s.split()) for s in (
    'ret',
    'bar.sync bra bra.uni halves',
    '''abs.f32 cvt.f32.f16 cvt.rn.f16.f32 cvt.rn.f32.s32 cvt.rzi.f32.f32 cvt.rzi.s32.f32
       cvt.s64.s32 cvt.u16.u32 cvt.u32.u64 cvt.u64.u32 cvta.to.global.u64 ex2.approx.f32
       ld.global.nc.u32 ld.global.nc.u64 ld.param.u64 ld.shared.f32 ld.shared.u32 ld.u16
       mov.b32 mov.f32 mov.u16 mov.u32 not.b32 st.global.f32 st.global.u8 st.shared.f32 st.shared.u32''',
    '''add.f32 add.rn.f32 add.rz.f32 add.s32 add.s64 and.b32 copysign.f32 div.rn.f32 max.f32
       max.s32 min.s32 mov.b32 mul.f32 mul.lo.s32 mul.lo.s64 mul.rn.f32 mul.wide.s32 mul.wide.u32
       or.b32 setp.eq.f32 setp.eq.s32 setp.ge.s32 setp.gt.f32 setp.gt.s32 setp.gt.u32 setp.lt.f32
       setp.lt.s32 setp.lt.u32 setp.ne.s32 shl.b32 shl.b64 shr.s32 shr.s64 shr.u32 shr.u64
       st.global.v2.u16 sub.s32 sub.s64''',
    'dp4a.s32.s32 fma.rn.f32 mad.lo.s32 selp.b32 selp.b64 selp.f32',
    'bfi.b32 shfl.sync.bfly.b32',
)]


def parse(text):
    header, body = text.split('\n{\n')
    name, = re.findall(r'^\.visible \.entry (\w+)\(',header)
    params = [('.align 8 .b8 '+name+'_param_5[88]' if i == 5 else f'.u64 {name}_param_{i}') for i in range(7)]
    expected = '.visible .entry '+name+'( .param '+', .param '.join(params)+' ) .maxntid 256, 1, 1'
    assert ' '.join(header.split()) == expected
    labels, code = {}, []
    for raw in body.splitlines():
        line = raw.strip().lstrip('{ ').rstrip('}')
        if not line or line.startswith(('//','.reg ','.shared ','.pragma ')):
            continue
        if line.endswith(':'):
            assert line[:-1] not in labels
            labels[line[:-1]] = len(code)
            continue
        assert line.endswith(';') and line.count(';') == 1
        op, *fields = line[:-1].replace(',', ' ').replace('{','').replace('}','').split()
        guard = None
        if op.startswith('@'):
            guard, op = op[1:], fields.pop(0)
            assert op == 'bra' and guard.startswith('%p')
        if fields and '|' in fields[0]:
            assert op == 'shfl.sync.bfly.b32'
            fields[0] = fields[0].split('|')[0]  # unused in-bounds predicate
        if fields[:2] == ['low','high']:
            assert op == 'mov.b32'
            op, fields = 'halves', fields[2:]
        assert len(fields) < len(ARITY) and op in ARITY[len(fields)], (op,fields)
        if op == 'ld.param.u64':
            assert re.fullmatch(r'\['+name+r'_param_(?:[012346]|5\+(?:8|16|24|32|40|48))\]',fields[1])
        code.append((op, fields, guard))
    assert all(a[0] in labels for op,a,_ in code if op in ('bra','bra.uni'))
    return code, labels


def integer(op, a):
    x = a[0]
    if op == 'cvta.to.global.u64': return x
    if op in ('cvt.u64.u32','cvt.u32.u64'): return x & MASK
    if op == 'cvt.s64.s32': return ((x + (1<<31)) & MASK) - (1<<31)
    if op.startswith('setp.'):
        x,y = a
        if op.endswith('u32'):
            x,y = x & MASK, y & MASK
        return CMP[op.split('.')[1]](x,y)
    if op == 'not.b32':
        return ~x
    y = a[1]
    if op in ('selp.b64','selp.b32'):
        assert type(a[2]) is bool
        return x if a[2] else y
    if op == 'bfi.b32':
        _,_,shift,n = a
        mask = ((1 << n)-1) << shift
        return (y & ~mask) | ((x << shift) & mask)
    if op == 'and.b32': return x & y
    if op == 'or.b32': return x | y
    if op == 'min.s32': return min(x,y)
    if op == 'max.s32': return max(x,y)
    if op == 'shr.u32': return (x & MASK) >> y
    if op == 'shr.u64': return (x & ((1<<64)-1)) >> y
    if op in ('shr.s32','shr.s64'): return x >> y
    if op in ('shl.b32','shl.b64'): return x << y
    if op in ('add.s32','add.s64'): return x+y
    if op in ('sub.s32','sub.s64'): return x-y
    if op == 'mul.wide.u32': return (x & MASK)*(y & MASK)
    if op in ('mul.wide.s32','mul.lo.s32','mul.lo.s64'): return x*y
    if op == 'mad.lo.s32': return x*y+a[2]
    raise AssertionError(op)


def projection(node, weight, activation, blocks):
    # Independent expression for lane zero. One Q8_0 block is 34 bytes;
    # the matching Q8_1 block has four bytes of metadata instead of two.
    # Look up *existing* nodes from the trace, not a new reference table.
    lanes = ['0f00000000']*32
    for b in range(blocks):
        w, x = weight+34*b, activation+36*b
        dx = node('cvt.f32.f16',node('low',node('ld.global.nc.u32',x)))
        dw = node('cvt.f32.f16',node('ld.u16',w))
        scale = node('mul.f32',dx,dw)
        for part in range(4):
            lane = 4*(b%8)+part
            dot = 0
            for offset in (8*part,8*part+4):
                word = node('mov.b32',node('ld.u16',w+2+offset),node('ld.u16',w+4+offset))
                dot = node('dp4a.s32.s32',word,node('ld.global.nc.u32',x+4+offset),dot)
            lanes[lane] = node('fma.rn.f32',scale,node('cvt.rn.f32.s32',dot),lanes[lane])
    for half in (16,8,4,2,1):
        lanes = [node('add.f32',lanes[i],lanes[i+half]) for i in range(half)]
    return lanes[0]


def quantized(node, rows, zero):
    # Symbolic shape of the compiler's finite Q8_1 conversion. Keep the
    # two clamps on d distinct and use snapshots for simultaneous XORs.
    limit, pos, neg = '0f477FE000', '0f42FE0000', '0fC2FE0000'
    def finite(v):
        test = node('setp.gt.f32',node('abs.f32',v),limit)
        return node('selp.f32',node('copysign.f32',v,limit),v,test)
    def reduce(op, values):
        for delta in (16,8,4,2,1):
            values = [node(op,v,values[i^delta]) for i,v in enumerate(values)]
        return values
    x = []
    for gate,up in zip(rows[:32],rows[32:]):
        exp = node('ex2.approx.f32',node('mul.f32',gate,'0fBFB8AA3B'))
        silu = node('div.rn.f32',gate,node('add.f32',exp,'0f3F800000'))
        x.append(node('mul.rn.f32',silu,up))
    peaks = reduce('max.f32',[node('abs.f32',v) for v in x])
    sums = reduce('add.f32',x)
    scales = [finite(node('div.rn.f32',v,pos)) for v in peaks]
    pair = tuple(node('cvt.rn.f16.f32',finite(v)) for v in (scales[0],sums[0]))
    tests = [node('setp.eq.f32',v,'0f00000000') for v in peaks]
    if zero:
        return tests,pair,[0]*32
    qs = []
    for v,d in zip(x,scales):
        q = node('div.rn.f32',v,d)
        half = node('or.b32',node('and.b32',q,-2147483648),1056964608)
        z = node('cvt.rzi.f32.f32',node('add.rz.f32',q,half))
        lo = node('selp.f32',neg,z,node('setp.lt.f32',z,neg))
        clamp = node('selp.f32',pos,lo,node('setp.gt.f32',z,pos))
        qs.append(node('cvt.u16.u32',node('cvt.rzi.s32.f32',clamp)))
    return tests,pair,qs


def trace(program, intern, down, block, group, used, begin, count, zero=False, *, lookup=None, seen=None):
    code, labels = program
    active = group < used and count > 0
    inputs = {USED:used}
    if group < used:
        inputs.update({START+4*group:begin, START+4*(group+1):begin+count})
    if active:
        inputs[GROUP+8*group] = BLOB
    # Include repeated tokens, gapped scatter and large (virtual) offsets.
    entries = range(begin,begin+count) if active else ()
    mapping = {i: (3+(1<<21)*(i%2)+17*i if down else (0,1,1<<22,1)[i%4]) for i in entries}
    inputs.update({MAP+4*i:v for i,v in mapping.items()})
    stride = 576 if down else 2304
    images = set(entries if down else mapping.values())
    shared, pending, outputs, decisions = {}, {}, {}, []
    counts = Counter()

    def thread(tid):
        r = {'%tid.x':tid, '%ctaid.x':block, '%ctaid.y':group}
        def value(s):
            if s in r: return r[s]
            if s.startswith('0f'): return s
            if s.endswith('E3res'): return RES
            if s.endswith(('6sh_rawE','6sx_rawE')): return 0
            assert s.removeprefix('-').isdecimal(), ('unsupported operand',s)
            return int(s)
        def addr(s):
            reg, _, offset = s[1:-1].partition('+')
            assert s.startswith('[') and s.endswith(']')
            return r[reg] + int(offset or 0)
        pc = 0
        for _ in range(100000):
            op, fields, guard = code[pc]
            if seen is not None:
                seen.add(pc)
            pc += 1
            if op == 'ret':
                yield 'end', pc, None
                return
            if op in ('bra', 'bra.uni'):
                take = True if guard is None else r[guard]
                if type(take) is tuple:
                    # The only data-dependent branch is the GU amax == 0
                    # shortcut. Compare the test itself and trace both arms.
                    assert not down and guard is not None
                    decisions.append((tid,take))
                    take = zero
                assert type(take) is bool
                if take: pc = labels[fields[0]]
                continue
            if op == 'bar.sync':
                assert fields == ['0']
                yield 'bar', pc, None
                continue
            dst, *src = fields
            if op == 'ld.param.u64':
                index, _, off = src[0].split('_param_')[1][:-1].partition('+')
                r[dst] = LAYOUT[int(off)] if index == '5' else PARAM[int(index)]
            elif op in ('ld.global.nc.u32','ld.global.nc.u64','ld.u16'):
                at = addr(src[0])
                if op == 'ld.u16':
                    low, high = (2228224,3342336) if down else (0,2228224)
                    assert BLOB+low <= at < BLOB+high and at%2 == 0
                    r[dst] = intern(op,at)
                elif at in inputs:
                    assert (op == 'ld.global.nc.u64') == (at == GROUP+8*group)
                    r[dst] = inputs[at]
                else:
                    assert op == 'ld.global.nc.u32' and (at-X)//stride in images and at%4 == 0
                    r[dst] = intern(op,at)
            elif op in ('ld.shared.u32','ld.shared.f32'):
                at = addr(src[0])
                assert (at >= RES) == (op == 'ld.shared.f32')
                r[dst] = shared[at]  # only visible after a CTA barrier
            elif op in ('st.shared.u32','st.shared.f32') or op in STORES:
                at = addr(dst)
                store = outputs if op in STORES else pending
                assert at not in store
                store[at] = (op,tid,*(value(s) for s in src))
            elif op == 'halves':
                r['low'],r['high'] = intern('low',value(dst)),intern('high',value(dst))
            elif op == 'shfl.sync.bfly.b32':
                v,shift,limit,mask = map(value,src)
                assert (limit, mask) == (31,-1) and shift in (16,8,4,2,1)
                r[dst] = yield 'xor', (pc,shift), v
            else:
                args = [value(s) for s in src]
                if op in ('mov.b32','mov.f32','mov.u32','mov.u16'):
                    r[dst] = args[0] if len(args)==1 else intern(op,*args)
                elif op in SYMBOLIC or (op in ('and.b32','or.b32') and type(args[0]) is tuple):
                    r[dst] = intern(op,*args)
                    if op in ('fma.rn.f32','dp4a.s32.s32'): counts[op] += 1
                else:
                    v = integer(op,args)
                    # Reject unmodelled wraparound instead of treating the
                    # address calculation as arbitrary-precision arithmetic.
                    if type(v) is not bool:
                        width = 64 if dst.startswith('%rd') else 32
                        assert -(1 << (width-1)) <= v < (1 << (width-1))
                    r[dst] = v
        raise AssertionError('PTX trace budget exceeded')

    def warp(w):
        lanes = [thread(w*32+i) for i in range(32)]
        incoming = [None]*32
        while True:
            reached = [lane.send(x) for lane,x in zip(lanes,incoming)]
            kind, site, _ = reached[0]
            assert all(row[:2] == (kind,site) for row in reached)
            if kind == 'xor':
                incoming = [reached[i ^ site[1]][2] for i in range(32)]
                counts['xor'] += 1
            else:
                yield kind, site
                if kind == 'end': return
                incoming = [None]*32

    warps = [warp(w) for w in range(8)]
    frames = []
    for start in range(begin,begin+count,4) if active else ():
        n = min(4,begin+count-start)
        for phase in range(2 if down else 3):
            sites = {next(w) for w in warps}
            assert len(sites) == 1 and sites.pop()[0] == 'bar'
            if phase == 0:
                assert not pending
            elif phase == 1:
                expected = {}
                for j in range(n):
                    x = start+j if down else mapping[start+j]
                    for k in range(0,stride,4):
                        offset = j*stride+k
                        owner = ((offset if down else k)//4)%256
                        expected[offset] = ('st.shared.u32',owner,intern('ld.global.nc.u32',X+x*stride+k))
                assert pending == expected
            else:
                assert set(pending) == set(range(RES,RES+n*256,4))
                assert all(op == 'st.shared.f32' and tid%32 == 0 for op,tid,_ in pending.values())
                frames.append(pending.copy())
            shared.clear()
            shared.update({k:v[2] for k,v in pending.items()})
            pending.clear()
    sites = {next(w) for w in warps}
    assert len(sites) == 1 and sites.pop()[0] == 'end' and not pending
    n = len(entries)
    terms = n*64*(64 if down else 256)
    assert counts['fma.rn.f32'] == terms and counts['dp4a.s32.s32'] == 2*terms
    assert counts['xor'] == n*(320 if down else 330)
    assert len(decisions) == (0 if down else n*32)
    expected = {}
    for i in entries:
        if down:
            for row in range(block*64,block*64+64):
                dest = OUT+4*(mapping[i]*2048+row)
                expected[dest] = ('st.global.f32',32*(row%8))
                if lookup:
                    v = projection(lookup,BLOB+2228224+544*row,X+i*576,16)
                    assert outputs[dest][2] == v
        else:
            at, tid = OUT+36*(16*i+block), 32*((i-begin)%4)
            if lookup:
                frame = frames[(i-begin)//4]
                rows = []
                for r in range(64):
                    row = 512*(r//32)+32*block+r%32
                    v = projection(lookup,BLOB+2176*row,X+mapping[i]*2304,64)
                    assert frame[RES+256*((i-begin)%4)+4*r][1:] == (32*(r%8),v)
                    rows.append(v)
                tests,pair,quants = quantized(lookup,rows,zero)
                assert outputs[at][2:] == pair
                for j in range(32):
                    assert decisions[32*(i-begin)+j] == (tid+j,tests[j])
                    assert outputs[at+4+j][2:] == (quants[j],)
            expected[at] = ('st.global.v2.u16',tid)
            for j in range(32):
                expected[at+4+j] = ('st.global.u8',tid+j)
    assert {at:v[:2] for at,v in outputs.items()} == expected
    # Compare the per-thread store order, not an ordering between warps.
    by_thread = {}
    for address, (op,tid,*data) in outputs.items():
        by_thread.setdefault(tid,[]).append((address,op,*data))
    return frames, decisions, by_thread


def operands(program, seen, repeated):
    # Single edits to executed instructions; preserve every opcode, branch
    # and instruction count. Each input list is copied before modification.
    code,labels = program
    def change(pc, index, value):
        op, fields, guard = code[pc]
        args = fields.copy()
        assert args[index] != value
        args[index] = value
        altered = code.copy()
        altered[pc] = op,args,guard
        return (altered,labels)
    def first(name, condition=lambda a: True):
        return next(i for i in sorted(seen) if code[i][0] == name and condition(code[i][1]))
    if repeated:
        pc = first('add.s32',lambda a:a[0] == a[1] and a[2] == '4')
        yield 'skip remainder of group',change(pc,2,'8')
        return
    pc = first('dp4a.s32.s32')
    yield 'wrong packed source',change(pc,2,code[pc][1][1])
    pc = first('mul.f32')
    yield 'same scale twice',change(pc,1,code[pc][1][2])
    pc = first('fma.rn.f32',lambda a:a[-1].startswith('%f'))
    yield 'wrong addend',change(pc,3,code[pc][1][2])
    pc = first('add.f32')
    yield 'wrong shuffle source',change(pc,2,code[pc][1][1])
    pc = first('mov.u32',lambda a:a[1]=='-1')
    yield 'incomplete warp mask',change(pc,1,'-2')
    pc = first('setp.lt.u32',lambda a:a[-1]=='4')
    yield 'miss final row pair',change(pc,2,'3')
    pc = first('add.s32',lambda a:a[-1]=='8')
    yield 'wrong second row',change(pc,2,'7')


def compare(stock, new, down):
    # For each block use one interning table for both traces. Equality of
    # node IDs requires identical ordered operand IDs and operation names.
    old, candidate = parse(stock), parse(new)
    last = 31 if down else 15
    cases = [(0,0,0,0,0), (last,15,15,0,0), (0,2,3,4,0), (0,0,1,0,1),
             (last,7,8,6,2), (last//2,2,3,5,3), (last,1,2,9,7), (1,0,1,0,16)]
    if not down:
        cases.append((last,1,2,3,5,True))
    mutations = 0
    for args in cases:
        memo = {}
        def intern(*node):
            return memo.setdefault(node,(len(memo),))
        expected = trace(old,intern,down,*args)
        seen = set() if args[4] in (1,7) else None
        got = trace(candidate,intern,down,*args,lookup=lambda *node:memo[node],seen=seen)
        assert got == expected, ('down' if down else 'gu',args,[a == b for a,b in zip(expected,got)])
        if seen:
            for label,mutant in operands(candidate,seen,args[4] == 7):
                try:
                    result = trace(mutant,intern,down,*args)
                except (AssertionError,KeyError):
                    pass
                else:
                    assert result != expected, ('operand mutation survived',down,label)
                mutations += 1
        if args == (0,0,1,0,1):
            # No digest checks here. Corrupt the ABI, then individual
            # opcodes and operands (including opcode-count-preserving edits).
            changes = [('_param_5[88]', '_param_5[80]'), ('ld.u16','ld.u32'), ('bar.sync','bar.arrive'),
                       ('+2];','+4];'), ('0f00000000','0f80000000'), ('_param_3];','_param_2];'),
                       ('dp4a.s32.s32','dp4a.u32.s32'), ('fma.rn.f32','fma.rz.f32'), (', 34;',', 36;'),
                       (', 31;',', 15;'), (', 16;',', 8;'), (', low;}', ', high;}'),
                       (', 544;' if down else ', 2176;',', 548;' if down else ', 2180;')]
            changes += ([(', 2228224;',', 2228226;'), ('+32],','+28],'), (', 2048;',', 2047;')] if down else
                        [('0fBFB8AA3B','0fBFB8AA3C'), ('mul.rn.f32','mul.f32'), ('add.rz.f32','add.f32'),
                         ('+128];','+132];'), ('+4],','+5],'), ('0f42FE0000','0f42FC0000'),
                         (', 1114112,',', 1114114,'), (', 64;',', 32;')])
            for needle, replacement in changes:
                assert needle in new, needle
                try:
                    result = trace(parse(new.replace(needle,replacement)),intern,down,*args)
                except (AssertionError,KeyError):
                    pass
                else:
                    assert result != expected, ('mutation survived',down,needle)
                mutations += 1
    return len(cases), mutations
