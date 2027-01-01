"""Request-local bookkeeping for the isolated .73 frontend / .74 engine study.

No engine, queue or global state. Do not raise on bad draft metadata while a
control line or slot is still held. Unknown counts stay unknown, never zero.
"""
import re


def counters(parts):
    offered = accepted = 0
    for part in parts:
        n, k = part.get('drafts_offered'), part.get('drafts_accepted')
        if type(n) is not int or type(k) is not int or not 0 <= k <= n <= (1 << 63) - 1 - offered:
            return {'drafts_offered': None, 'drafts_accepted': None}
        offered += n
        accepted += k
    if not parts:
        return {}
    return {'drafts_offered': offered, 'drafts_accepted': accepted}


# The pinned engine prints nonnegative %lld in decimal. Python int() alone
# also accepts signs, underscores and Unicode digits, and can raise on long
# fields. Reject those before conversion, including in a STOP drain.
_DECIMAL = r'(?:0|[1-9][0-9]{0,18})'
_COUNT = re.compile(_DECIMAL)
_MILLIS = re.compile(_DECIMAL + r'(?:\.[0-9])?')
_FINISH = {'cancel', 'length', 'stop', 'hold', 'nonfinite'}
_SLOT = re.compile(rf'drafts=({_DECIMAL}):({_DECIMAL})')


def _count(text):
    return type(text) is str and bool(_COUNT.fullmatch(text)) and int(text) < 1 << 63


def done_header(fields):
    # Only the pinned engine's batch protocol. Validate before int/float:
    # close() can be holding the only control queue while parsing this line.
    return (len(fields) >= 6 and fields[0] == 'DONE' and fields[5] in _FINISH and
            all(map(_count, fields[1:3])) and all(map(_MILLIS.fullmatch, fields[3:5])))


def same_header(last, fields):
    # A second DONE before BADM cannot supersede contradictory mandatory
    # figures. Compare decoded values, not formatting of 0 vs 0.0.
    return (done_header(fields) and
            (last.get('generated'), last.get('prompt_tokens'), last.get('prompt_ms'),
             last.get('decode_ms'), last.get('finish')) ==
            (int(fields[1]), int(fields[2]), float(fields[3]), float(fields[4]), fields[5]))


def done_metadata(fields, *, expected=None):
    # A shifted field (e.g. a second draft declaration in place of reuse)
    # can otherwise throw during STOP and strand the next BADM. Do not try
    # to guess where the remaining positional statistics should have gone.
    for i in range(8, min(16, len(fields))):
        if not (_MILLIS.fullmatch(fields[i]) if i == 13 else _count(fields[i])):
            return fields[:6]
    # .74 reports fresh = prompt - resume and clamps a cancelled read
    # to [0, fresh]. A continuation may have a *longer* local prompt.
    if len(fields) >= 9:
        read = int(fields[14]) if len(fields) >= 15 else 0
        if not _count(fields[2]):
            return fields[:6]
        size, seen = int(fields[2]), int(fields[8]) + read
        if expected is not None and size != expected:
            return fields[:6]
        if seen > size or (len(fields) >= 15 and fields[5] in ('length', 'stop', 'hold') and seen != size):
            return fields[:6]
    if len(fields) <= 16:
        return fields if len(fields) in (6, 9, 11, 14, 15, 16) else fields[:6]
    # .74 appends either zero or five lookup-chain numbers, followed by
    # exactly these two keys. No duplicate keys, guessed offsets or aliases.
    tail = fields[16:]
    if len(tail) == 7:
        if (not all(map(_count, tail[:5])) or int(tail[0]) > int(tail[1]) or
                int(tail[2]) > int(tail[3])):
            return fields[:6]
        tail = tail[5:]
    if (len(tail) != 2 or not tail[0].startswith('chunk=') or not tail[1].startswith('experts_streamed=') or
            not all(_count(x.partition('=')[2]) for x in tail)):
        return fields[:6]
    return fields


def done_counts(fields):
    # DONE carries ACCEPTED before OFFERED; require the reuse field too.
    if (len(fields) < 9 or not done_header(fields) or done_metadata(fields) is not fields or
            not all(map(_count, fields[6:9]))):
        return counters([{}])
    return counters([{'drafts_accepted': int(fields[6]), 'drafts_offered': int(fields[7])}])


def slot_counts(admission, fields):
    # BDONE already includes the admission token in generated, but any
    # drafts=offered:accepted field is ADDITIONAL to the admission's DONE.
    # No such field is normal without a batch drafter on the pinned engine.
    if not valid_read(fields):
        return counters([{}])
    extra = fields[1:] if fields and fields[0].startswith('read=') else fields
    if not extra:
        return counters([admission])
    match = _SLOT.fullmatch(extra[0])
    if not match or len(extra) != 1:
        return counters([{}])
    n, k = map(int, match.groups())
    return counters([admission, {'drafts_offered': n, 'drafts_accepted': k}])


def slot_header(fields, slot):
    return (len(fields) >= 5 and fields[:2] == ['BDONE', str(slot)] and
            _count(fields[2]) and fields[3] in _FINISH and bool(_MILLIS.fullmatch(fields[4])))


def valid_read(fields):
    for i, field in enumerate(fields):
        key, _, value = field.partition('=')
        if key == 'read' and (i != 0 or not _MILLIS.fullmatch(value)):
            return False
    return True


def confirmed_slot(fields, slot):
    # A background drain cannot use a malformed terminal as evidence for
    # clearing a live view. The native reader still owns release decisions.
    if not slot_header(fields, slot):
        return False
    tail = fields[5:]
    if fields[3] == 'nonfinite' and tail:
        return False
    zero = {'drafts_offered': 0, 'drafts_accepted': 0}
    return slot_counts(zero, tail)['drafts_offered'] is not None


class YieldMarker:
    """Evidence for one command, shared only with its foreground STOP drain.

    The native YIELDED names the end of a cached prefix, not a fresh count.
    Check the requested slot and the following DONE before using the read.
    The existing control reader still decides whether and where to resume.
    """
    def __init__(self):
        self.requested = None
        self.fields = None
        self.terminal = None

    def observe_line(self, line):
        # The pump forwards raw lines. A bare or misdelimited marker is
        # evidence of a broken exchange, not a declined BYIELD. Ignore
        # unrelated commands whose names merely start with YIELDED.
        fields = line.split()
        if fields[:1] == ['YIELDED']:
            wire = line.removesuffix('\n').removesuffix('\r')
            self.observe(fields if len(fields) == 3 and wire == ' '.join(fields) else ())

    def observe(self, fields):
        # Repeated or late markers cannot corroborate a read. The only
        # record we can invalidate is our own newly parsed native DONE.
        if self.terminal is not None:
            self.terminal['prompt_read'] = None
        if self.requested is None or self.fields is not None or self.terminal is not None:
            self.fields = ()
        else:
            self.fields = fields

    def done(self, leg):
        self.terminal = leg
        f = self.fields
        if f is None:
            return  # BYIELD can be declined without a marker
        start, read, size = (leg.get(k) for k in ('reused', 'prompt_read', 'prompt_tokens'))
        if not (type(self.requested) is int and self.requested >= 0 and len(f) == 3 and
                f[:2] == ['YIELDED', str(self.requested)] and _count(f[2]) and
                leg.get('finish') == 'cancel' and type(leg.get('generated')) is int and leg['generated'] == 0 and
                type(start) is type(read) is type(size) is int and start >= 0 and read >= 0 and
                start + read == int(f[2]) < size):
            leg['prompt_read'] = None


def yielded_read(legs, size):
    # A resumed leg names an offset into the SAME original input. A gap,
    # overlap or unknown piece does not prove a contiguous fresh count.
    # Never infer extra pre-request cache hits from a shorter sum.
    if not legs or type(size) is not int or size < 0:
        return None
    start = end = legs[0].get('reused')
    for leg in legs:
        read = leg.get('prompt_read')
        if (type(leg.get('reused')) is not int or leg['reused'] != end or not 0 <= end <= size or
                type(read) is not int or not 0 <= read <= size - end):
            return None
        end += read
    return end - start


def known_read(last, seen=None):
    # An absent field on a completed legacy record can be inferred from
    # reuse. Explicit None means a broken chain, not a legacy record.
    reuse = last.get('reused')
    if type(reuse) is not int or reuse < 0 or (seen is not None and reuse > seen):
        return False
    if 'prompt_read' in last:
        read = last['prompt_read']
        return type(read) is int and read >= 0 and (seen is None or reuse + read == seen)
    return last.get('finish') in ('stop', 'length', 'hold') or bool(last.get('generated'))


def finish(carry, last, add_carry):
    # The original leg object can still be current when a wait for the next
    # control line was cancelled. Test identity before updating reused/pending.
    if carry['_last_leg'] is last:
        out = dict(last, generated=carry['generated'], decode_ms=carry['decode_ms'],
                   prompt_ms=max(carry['prompt_ms'], float(last.get('prompt_ms') or 0.0)))
        counts = counters([carry])
    else:
        out = add_carry(carry, last)
        counts = counters([carry, last])
    # Neither field can come from the continuation: its prompt also
    # contains the reply so far. Preserve missing values as well as zeros.
    for key in ('reused', 'prompt_read'):
        if key in carry:
            out[key] = carry[key]
        else:
            out.pop(key, None)
    if carry.get('_missing_clock') or ('prompt_ms' in last and last['prompt_ms'] is None):
        out['prompt_ms'] = None
    out.update(counts)
    return out


def partial(last):
    # Neither the admission token nor work completed before a background
    # drain represents a complete request. Never fabricate an idle zero.
    return dict(last, generated=None, decode_ms=None, drafts_offered=None, drafts_accepted=None)
