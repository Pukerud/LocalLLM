"""Offline SM86 experiment: specialize only the pinned .74 mode-8 Q8 pair.

Generate from the operator's Strata source, not a second dot, activation or
quantizer implementation. MIT: ../hy41-strata/LICENSE.strata. Keep the original
Strata and ggml notices with generated sources. No installer or tuning switch.
"""
import hashlib

UNIT = 'engine/src/kernels/cuda/iq_kernels.cu'
PIN = '1adb3dff13fd454c410c08b79f6949caca6ce9c3dfc43ddc617178efa278882c'
FLAG = 'LOCAL_Q4_CUDA86_MODE8'
ENABLE = f'''#if defined({FLAG}) && {FLAG} == 1 && defined(STRATA_Q4_OPT) && STRATA_Q4_OPT == 1 && \\
    defined(__linux__) && defined(__x86_64__) && defined(__CUDACC__) && !defined(__HIPCC__) && \\
    !defined(STRATA_USE_HIP) && !defined(STRATA_USE_SYCL) && !defined(STRATA_GPU_METAL)
'''
CHECK = '''#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 860
#error The local mode-8 test requires SM86 only
#endif
static_assert(sizeof(block_q8_0) == 34 && sizeof(block_q8_1) == 36 && LDS_NT == 4 && LDS_RB == 64);
static_assert(kSplit<8> && Fmt<8>::qk == 32 && Fmt<8>::ipb == 4 && Fmt<8>::step == 2);
'''
# cap_groups is a grid bound, NOT the number of populated groups nor an
# upper bound of two entries per group. Keep the device's entire chunk loop.
GATE = '''    const bool q4_eight = fused_gu && em0 == 8 && !v1 && !g_exp_phase && !g_old_kernels &&
        !g_no_sub16_gu && split_off<8>() && !expdec_mode() && grid_groups == 0 && cap_groups == cap_entries &&
        (cap_groups == 8 || cap_groups == 16) && L.gu_type == 8 && L.d_type == 8 &&
        L.n_embd == 2048 && L.n_ff == 512 && L.gu_row == 2176 && L.d_row == 544 &&
        L.up_off == 1114112 && L.down_off == 2228224 && L.bytes == 3342336 && !L.tail_off &&
        !L.gu_nib && !L.had_block && !L.d_signs && grp_ptr && grp_start && n_groups && ent_tok && ent_dst &&
        X && scratch && out && strata::core::q4_opt_enabled();
'''
PAIRS = (('native_gu_fused_kernel', 'q4_eight_gu', 'TG'), ('native_down_lds_kernel', 'q4_eight_down', 'TD'))


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError('Unexpected .74 mode-8 anchor')
    return text.replace(old, new)


def specialize(text, name, target, param):
    head = f'template<int {param}>\n__global__ void __launch_bounds__(256) {name}('
    if text.count(head) != 1:
        raise ValueError('Unexpected .74 kernel')
    start = text.index(head)
    body = text[start:text.index('\n}\n', start)+3]
    # Only dimensions and strides become constants. Keep the source's wide
    # pointer expressions, including entry/token scatter beyond the capacity.
    body = once(body, name+'(', target+'(')
    for field, literal in [('n_embd','2048LL'), ('n_ff','512LL'), ('gu_row','2176ULL'), ('d_row','544ULL'),
                           ('up_off','1114112ULL'), ('down_off','2228224ULL')]:
        body = body.replace('L.'+field, literal)
    # At 256 and 64 dot items per row respectively, both use the full warp
    # branch. Limit code growth across the four row pairs; only unroll k by 2.
    down = param == 'TD'
    outer = 'for (int p = 0; p < '+('LDS_RB / 16' if down else '4')+'; ++p) {'
    inner = 'for (int k = lane; k < '+('n_items' if down else 'nb * F::ipb')+'; k += 32) {'
    i = body.index(outer)
    for loop, count in [(inner, 2), (outer, 1)]:
        pos = body.index(loop, i)
        start = body.rindex('\n', 0, pos)+1
        if body[start:pos].strip() or body.count(loop, i) != 1:
            raise ValueError('Unexpected .74 row loop')
        body = body[:start]+f'#pragma unroll {count}\n'+body[start:]
    return body


def render(raw, *, enabled=False):
    if type(enabled) is not bool or hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError('Expected pinned .74 CUDA expert unit and explicit boolean')
    if not enabled:
        return raw
    src = raw.decode('utf8')
    copies = '\n'.join(specialize(src, *pair) for pair in PAIRS)
    # Insert under the original STRATA_EXP_LAYOUTS scope. The normal kernels
    # remain intact. Never force EXP_MODE, move a launch or bypass its checks.
    anchor = '// dflash2-kern: Strix Halo (gfx1151) & discrete RDNA3'
    src = once(src, anchor, ENABLE+CHECK+copies+'#endif\n'+anchor)
    anchor = '    if (fused_gu && g_exp_phase != 2) {'
    src = once(src, anchor, ENABLE+GATE+'#endif\n'+anchor)
    for name, target, _ in PAIRS:
        prefix = '            case 8:  '+name+'<8><<<gl, 256, sh, s>>>'
        pos = src.index(prefix)
        line = src[pos:src.index('\n', pos)]
        call = line.split('case 8:  ')[1].replace(name, target)
        src = once(src, line, '            case 8:\n'+ENABLE+'                if (q4_eight) { '+call+' }\n'+
                   '#endif\n                '+call.replace(target, name))
    return src.encode('utf8')
