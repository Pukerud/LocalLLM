"""Opt-in, in-memory experiments on the retained Strata frontend (MIT).
See scripts/hy41-strata/LICENSE.strata. No engine or runtime files emitted.

This is NOT an installer. Supply the .73 server after the pinned HostLLM
lifecycle edits, plus its exact server_parts/core.py and base.py. The test
binds the helper and CPython extension explicitly. No settings change, file
replacement, controller modification, engine import or network access.
"""
import hashlib

PINS = ('ec3be3ad4343a2ca34f1cdbd49d01d3b1398b9f23f9289966384c9ecffbb67d5',
        '02a6a76446608b29f2dd0afbc97af4cb071712abd164c37676dadf353c999d5b',
        'cbed7f84234c6f167d036af1f00afbcf2ab6ed483136762712f064c7034ab839')


def replace(text, old, new, count=1):
    if text.count(old) != count:
        raise ValueError('Unexpected Strata frontend anchor')
    return text.replace(old, new)


def bookkeeping(server, core):
    # Merge complete native work at BOTH boundaries. A single API call can
    # contain several reasoning segments, each of which may change lanes.
    start = 'def carry_leg(carry: dict, leg: dict) -> None:'
    core = replace(core, start, '''from serve.server_parts import q4_work


def carry_leg(carry: dict, leg: dict, *, yields=0) -> None:''')
    server = replace(server, 'carry_leg(carry, self.last)', 'carry_leg(carry, self.last, yields=len(yielded_legs))', 2)
    old = '    for key in ("decode_ms", "generated"):\n        previous, value = carry.get(key, 0), leg.get(key)'
    core = replace(core, old, '''    carry.update(q4_work.counters([carry, leg] if "_last_leg" in carry else [leg]))
    if "_last_leg" not in carry:
        carry["_initial_yields"] = yields
        for key in ("prompt_read", "reused"):
            if key in leg:
                carry[key] = leg[key]
    if leg.get("prompt_ms") is None:
        carry["_missing_clock"] = True
    carry["_last_leg"] = leg
'''+old)
    # Read metadata belongs to the original prompt. The first leg can
    # legitimately lack either field. Do not fill it from a continuation.
    core = replace(core, '''    if leg.get("prompt_read") is not None:
        carry.setdefault("prompt_read", int(leg["prompt_read"]))''', '')
    server = replace(server, '''        reused0 = None      # the first read's reused tokens: a continued leg's count includes this request's own output
''', '')
    for spaces in (24, 28):
        indent = ' '*spaces
        server = replace(server, indent+'if reused0 is None:\n'+indent+'    reused0 = (self.last or {}).get("reused")\n', '')
    # BYIELD also applies to a promoted BGEN. Include its work and clocks
    # but not its reply-prefix reuse in the original input count.
    server = replace(server, 'prefill_leg_stats(earlier_reads, self.last, len(ids))',
                     'prefill_leg_stats(earlier_reads, self.last, len(ids), initial=carry.get("_initial_yields"))')
    core = replace(core, 'def prefill_leg_stats(earlier: list[dict], last: dict, prompt_tokens: int)',
                   'def prefill_leg_stats(earlier: list[dict], last: dict, prompt_tokens: int, *, initial=None)')
    core = replace(core, '''    if all(leg.get("prompt_read") is not None for leg in legs):
        fresh = max(0, prompt_tokens - int(total.get("reused") or 0))
        total["prompt_read"] = min(fresh, sum(int(leg["prompt_read"]) for leg in legs))''', '''    original = earlier[:initial]
    if original:
        total["prompt_read"] = q4_work.yielded_read([*original, last], prompt_tokens)
    else:
        for key in ("reused", "prompt_read"):
            if key in last:
                total[key] = last[key]
            else:
                total.pop(key, None)''')
    core = replace(core, 'if read is None or last.get("finish") != "cancel":',
                   'if read is None or last.get("finish") not in ("cancel", "nonfinite"):')
    core = replace(core, '    result = dict(segments[-1])\n',
                   '    result = dict(segments[-1])\n    result.update(q4_work.counters(segments))\n')
    core = replace(core, '"generated", "drafts_offered", "drafts_accepted",\n                "hits",',
                   '"generated",\n                "hits",')
    # A broken read clock cannot be repaired by adding the other segments.
    # Do not replace explicitly unknown native work with a wall-time rate.
    anchor = '        if key in ("decode_ms", "generated") and any(segment.get(key) is None for segment in segments):'
    core = replace(core, anchor, '''        if key == "prompt_ms" and any(segment.get(key) is None for segment in segments):
            if any(key in segment for segment in segments):
                result[key] = None
            continue
'''+anchor)
    anchor = '    produced, decode_ms = last.get("generated"), last.get("decode_ms")\n'
    core = replace(core, anchor, anchor+'''    if any(k in last and last[k] is None for k in ("generated", "decode_ms")):
        return None
''')
    # Keep independent decode figures when a native read count is
    # unknown. Preserve the separate raw HY4 route's timing contract.
    anchor = 'def request_timings(prompt_tokens: int, generated: int, last: dict)'
    core = replace(core, anchor, anchor[:-1]+', *, native=True)')
    server = replace(server, 'timings = request_timings(len(ids), len(tokens), last)',
                     'timings = request_timings(len(ids), len(tokens), last, native=False)')
    anchor = '    return {"cache_n": cache_n, "prompt_n": prompt_n,'
    core = replace(core, anchor, anchor.replace('return ', 'timings = '))
    anchor = '               if last.get("drafts_offered") is not None else {})}\n'
    core = replace(core, anchor, anchor+'''    if native and "reused" in last and not q4_work.known_read(last, prompt_tokens):
        for key in ("prompt_n", "prompt_per_token_ms", "prompt_per_second"):
            timings.pop(key)
        if type(last["reused"]) is int and 0 <= last["reused"] <= prompt_tokens:
            timings["cache_n"] = last["reused"]
        else:
            timings.pop("cache_n")
    return timings
''')
    # The public API keeps its integer fallback, but a broken clock must
    # not erase a verified cache hit. Never consult engine.last here: by
    # the time the event is yielded another request can own that field.
    server = replace(server, '(timings or {}).get("cache_n", 0)',
                     '(timings or {}).get("cache_n", (segments[0].get("reused") or 0) if segments else 0)')
    # Preserve the cumulative counters. A scrape that mixes timed and
    # untimed work must not divide ALL tokens by just the known durations.
    # Both updates are within the original status_lock critical sections.
    anchor = '        self.scrape_bucket = (0, 0.0, 0, 0.0)\n'
    server = replace(server, anchor, anchor+'        self._q4_missing = set()\n')
    anchor = '                                t["requests"] += 1\n'
    server = replace(server, anchor, anchor+'''                                if seen and (last.get("prompt_ms") is None or not q4_work.known_read(last, seen)):
                                    self._q4_missing.add("llamacpp:prompt_tokens_seconds")
                                if n and (last.get("decode_ms") is None or last.get("generated") is None):
                                    self._q4_missing.add("llamacpp:predicted_tokens_seconds")
''')
    anchor = '            self.scrape_bucket = (prompt_n, prompt_s, t["output_tokens"], decode_s)\n'
    server = replace(server, anchor, anchor+'            missing, self._q4_missing = self._q4_missing, set()\n')
    anchor = '        refused = "strata:conversation_cache_refused_total"'
    server = replace(server, anchor, '        rows = [row for row in rows if row[0] not in missing]\n'+anchor)
    # Read the raw wire fields before Python int() accepts a different
    # spelling or raises mid-drain. A second DONE on this admission cannot
    # establish which counters are authoritative. Keep the finish decision.
    # The pinned Qwen4 GENI takes already expanded image-pad IDs. Other
    # engines can expand placeholders themselves; leave their parser alone.
    # Bind each DONE to that leg, not to the original API prompt length.
    anchor = 'stop_when=None, on_quiet=None, want_lp=False, lines_q=None):'
    server = replace(server, anchor, anchor[:-2]+', *, expected=None, marker=None):')
    server = replace(server, 'want_lp=want_lp, lines_q=lines_q):',
                     'want_lp=want_lp, lines_q=lines_q, expected=len(prompt), marker=marker):', 2)
    for terminal in ('DONE','BADM'):
        call = f'self._drain_control("{terminal}", born=born, lines_q=lines_q)'
        server = replace(server, call, call[:-1]+', expected=len(prompt), marker=marker)')
    # Each GEN/BGEN and its foreground drain share a fresh witness. A
    # quarantine reader cannot mutate the departing request's record.
    anchor = '                    self._last_done = None                  # (#879:'
    server = replace(server, anchor, '                    marker = q4_work.YieldMarker()\n'+anchor, 2)
    for slot, spaces in [('reserved',32),('slot',28)]:
        call = ' '*spaces + 'self._send_for(born, f"BYIELD {'+slot+'}")'
        server = replace(server, call, ' '*spaces+'marker.requested = '+slot+'\n'+call)
    # Account for truncated lines too. Keep the original ASCII-space
    # prefix test for the control reader's decision to resume.
    server = replace(server, '            elif line.startswith("YIELDED "):',
                     '            elif line.lstrip().startswith("YIELDED"):')
    anchor = '''                if len(f) >= 3 and f[1].lstrip("-").isdigit() and f[2].isdigit():
                    self._yielded = (int(f[1]), int(f[2]))'''
    server = replace(server, anchor, '''                if marker is not None:
                    marker.observe_line(line)
                if line.startswith("YIELDED ") and len(f) >= 3 and f[1].lstrip("-").isdigit() and f[2].isdigit():
                    if max(len(f[1]), len(f[2])) > 19 or not f[1].removeprefix("-").isdecimal() or not f[2].isdecimal():
                        bad_header = "YIELDED"
                    else:
                        self._yielded = (int(f[1]), int(f[2]))''')
    server = replace(server, 'def _parse_done(self, line):\n        f = line.split()',
                     '''def _parse_done(self, line, *, duplicate=False, expected=None, marker=None):
        f = line.split()
        native = not any(getattr(self, flag, False) for flag in ("hy4_engine", "inkling_engine", "ling32_engine", "split_engine"))
        if native:
            if not q4_work.done_header(f):
                self.last = q4_work.partial({"finish": f[5] if len(f) > 5 else None, "prompt_ms": None})
                return False
            if duplicate and not q4_work.same_header(self.last, f):
                self.last = q4_work.partial({"finish": f[5], "prompt_ms": None, "reused": None})
                return
            f = f[:6] if duplicate else q4_work.done_metadata(f, expected=expected)''')
    anchor = '        if len(f) >= 9:                                   # the conversation cache\'s fields'
    server = replace(server, anchor, '''        if native:
            self.last["reused"] = int(f[8]) if len(f) >= 9 else None
            self.last.update(q4_work.done_counts(f))
        el'''+anchor.lstrip())
    anchor = '        if len(f) >= 16:                                  # #588'
    server = replace(server, anchor, '''        if native and marker is not None:
            marker.done(self.last)
'''+anchor)
    server = replace(server, '                self._parse_done(line)\n                self._last_done = line',
                     '''                if self._parse_done(line, duplicate=self._last_done is not None, expected=expected, marker=marker) is False:
                    bad_header = "DONE"
                self._last_done = line''')
    # Preserve the native continuation/finish decision. Report a malformed
    # mandatory header only after consuming the terminal and releasing the
    # request's resources. Drains never raise for malformed accounting.
    anchor = '        held = NO_LINE                               # a line read while looking'
    server = replace(server, anchor, '        bad_header = False\n'+anchor)
    server = replace(server, 'self._ctl_result = ("done", None)',
                     'self._ctl_result = ("done", None, None, bad_header)')
    server = replace(server, 'self._ctl_result = ("badm", len(f) >= 3 and f[2] == "1")',
                     'self._ctl_result = ("badm", len(f) >= 3 and f[2] == "1", f, bad_header)')
    anchor = '        admission_pending, admission_before = False, None'
    server = replace(server, anchor, '        malformed = None\n'+anchor)
    for anchor in ('                    if self._yielded is not None and reserved is not None and self._yielded[0] == reserved:',
                   '                    if not cont and self._yielded is not None and self._yielded[0] == slot and not cancel.is_set():'):
        server = replace(server, anchor, '''                    if self._ctl_result[3]:
                        if self._ctl_mode == "solo":
                            self._raise_if_closed_under(self._done_finish(), cancel)
                        malformed = self._ctl_result[3]
                        return
'''+anchor)
    anchor = '\n    slot_groups = 1         # --batch-groups'
    server = replace(server, anchor, '''            if malformed:
                raise ValueError(f"Malformed native {malformed} header")
'''+anchor)
    # With no batch the FIFO still belongs to this request. Mark DONE
    # consumed before reporting a parse failure: never drain a second DONE.
    anchor = '        line = f"{head} {\',\'.join(str(int(t)) for t in ids)}\\n"'
    server = replace(server, anchor, '        sent_length = len(ids) if type(ids) in (list, tuple) else None\n'+anchor)
    fifo = 'self._parse_done(line, expected=sent_length)'
    server = replace(server, '                    self._parse_done(line)\n                    done = True',
                     '                    done = True\n                    parsed = '+fifo)
    server = replace(server, '                        self._parse_done(line)\n                        break',
                     '                        '+fifo+'\n                        break')
    anchor = '                    self._raise_if_closed_under(self.last.get("finish"), cancel)\n'
    server = replace(server, anchor, anchor+'''                    if parsed is False:
                        raise ValueError("Malformed native DONE header")
''')
    anchor = '        wait_s = self.DRAIN_TIMEOUT_S if timeout is None else timeout\n'
    server = replace(server, anchor, anchor+'        seen_done = self._last_done is not None\n')
    server = replace(server, '                self._parse_done(line)\n            if line.startswith(until)',
                     '''                self._parse_done(line, duplicate=seen_done, expected=expected, marker=marker)
                seen_done = True
            elif marker is not None and line.lstrip().startswith("YIELDED"):
                marker.observe_line(line)
            if line.startswith(until)''')
    server = replace(server, 'def _apply_bdone(self, f: list[str])',
                     'def _apply_bdone(self, f: list[str], slot: int)')
    server = replace(server, '                        self._apply_bdone(f)',
                     '                        parsed = self._apply_bdone(f, slot)')
    anchor = '                        if (going_solo and f[3:4] == ["cancel"]'
    server = replace(server, anchor, '''                        if parsed is False:
                            malformed = "BDONE"
                            return
'''+anchor)
    server = replace(server, 'self._apply_bdone(bd.split())', 'self._apply_bdone(bd.split(), slot)')
    server = replace(server, '        if len(f) >= 5 and isinstance(self.last, dict):\n            admission_ms',
                     '''        if not q4_work.slot_header(f, slot):
            self.last = q4_work.partial(self.last or {})
            if not q4_work.valid_read(f[5:]):
                self.last["prompt_ms"] = None
            return False
        if isinstance(self.last, dict):
            if (self.last.get("generated") is None or int(f[2]) < self.last["generated"] or
                    not q4_work.valid_read(f[5:]) or (f[3] == "nonfinite" and len(f) != 5)):
                self.last = q4_work.partial(self.last)
                if not q4_work.valid_read(f[5:]):
                    self.last["prompt_ms"] = None
                return
            admission_ms''')
    # The remaining loop still handles read=<ms>. Replace only the draft
    # branch. Preserve BDONE generation and clock semantics.
    begin = '                elif eq and key == "drafts":'
    end = '\n\n    def _raise_if_fatal_gpu('
    block = server[server.index(begin):server.index(end)]
    if len(block.splitlines()) != 5:
        raise ValueError('Unexpected BDONE fields')
    server = replace(server, block, '            self.last.update(q4_work.slot_counts(self.last, f[5:]))')
    # A malformed exchange lacking the admission DONE must not use a
    # previous request's counters, prompt figures or clock as its base.
    for line, fields in [('                    admission_pending = cont\n', 'self._ctl_result[2]'),
                         ('                        admission_pending = line.split()[2:3] == ["1"]\n', 'line.split()')]:
        indent = line[:line.index('admission_pending')]
        server = replace(server, line, line + indent +
                         f'if self.last is admission_before or {fields} != ["BADM", str(slot), str(int(admission_pending))]:\n'+
                         indent+'    self.last = q4_work.partial({})\n')
    # A cancelled wait before sending GEN is different from a sent GEN
    # whose DONE is still owed. A quarantine thread owns its *own* last;
    # it cannot repair the departing request's segment on another thread.
    anchor = '            undrained = None                            # the line this request'
    server = replace(server, anchor, '''            before_drain = self.last
            awaiting_done = phase in ("solo", "admit") and not self._ctl_erred and self._last_done is None
'''+anchor)
    anchor = '            ended_on_yield = bool(yielded_legs and self.last is yielded_legs[-1])'
    server = replace(server, anchor, '''            if awaiting_done and self.last is before_drain:
                self.last = q4_work.partial({})
'''+anchor)
    server = replace(server, '''            if reused0 is not None and isinstance(self.last, dict):
                self.last = {**self.last, "reused": reused0}
            if carry and isinstance(self.last, dict):
                self.last = add_carry(carry, self.last)
''', '')
    anchor = '            if admission_pending and isinstance(self.last, dict) and (self.last is not admission_before or carry):'
    server = replace(server, anchor, '''            if carry and isinstance(self.last, dict):
                self.last = q4_work.finish(carry, self.last, add_carry)
'''+anchor)
    server = replace(server, 'self.last = {**self.last, "generated": None, "decode_ms": None}',
                     'self.last = q4_work.partial(self.last)')
    return server, core


def drained_view(server):
    # Quarantine takes ownership before generate_batched's finally can clear
    # slot_live. Clear just that record on the terminal response under slot_cv,
    # NOT on timeout, STOP, or BADM 1. Do not decide when to release the slot.
    anchor = '            busy, releasing, claims = self.slot_busy, self.slot_releasing, self.slot_claims\n'
    server = replace(server, anchor, anchor + '''            views, held, queues, cv = self.slot_live, self.slot_held, self.slot_q, self.slot_cv
''')
    anchor = '                    releasing.add(slot)                 # busy stays: no request may take the slot\n'
    server = replace(server, anchor, '''                    record = views[slot] if 0 <= slot < len(views) else None
                    queue0 = queues[slot] if 0 <= slot < len(queues) else None
'''+anchor)
    # No other thread can use the quarantine worker's private last. Keep
    # consuming the response, but don't parse it there (also in view-only).
    anchor = '            if line.startswith("DONE"):\n                self._parse_done(line'
    server = replace(server, anchor, anchor.replace('if line.', 'if not background and line.'))
    server = replace(server, 'self._drain_control(until, timeout=self.QUARANTINE_S, born=born, lines_q=lines_q)',
                     'self._drain_control(until, timeout=self.QUARANTINE_S, born=born, lines_q=lines_q, background=True)')
    anchor = '        def run():\n            try:\n                line = self._drain_control(until,'
    server = replace(server, anchor, '''        def clear_view():
            if (record is not None and queue0 is not None and self.gen == born and self.slot_cv is cv and self.lines is lines_q and
                    self.slot_live is views and self.slot_held is held and self.slot_q is queues and
                    self.slot_busy is busy and self.slot_claims is claims and self.slot_releasing is releasing and
                    slot < min(len(views), len(queues), len(busy)) and views[slot] is record and queues[slot] is queue0 and
                    busy[slot] and slot in releasing and slot not in claims):
                views[slot] = None

'''+anchor)
    anchor = '                            busy[slot] = False\n                            releasing.discard(slot)'
    server = replace(server, anchor, '''                            if line and line.split() == ["BADM", str(slot), "0"]:
                                clear_view()
'''+anchor)
    server = replace(server, 'self._release_slot_when_done(slot, None, born)',
                     '''self._release_slot_when_done(slot, None, born,
                            clear_view=clear_view if line.split() == ["BADM", str(slot), "1"] else None)''')
    anchor = 'def _release_slot_when_done(self, slot: int, stream: list[int] | None = None, born: int | None = None):'
    server = replace(server, anchor, anchor[:-2]+', *, clear_view=None):')
    anchor = '                busy[slot] = False\n                releasing.discard(slot)'
    return replace(server, anchor, '''                if confirmed and clear_view is not None:
                    fields = line.split()
                    if q4_work.confirmed_slot(fields, slot):
                        clear_view()
'''+anchor)


def serialization(server):
    start = 'class StrataEngine:\n'
    server = replace(server, start, '''from serve.server_parts import prompt_csv


def _q4_line(head, prompt, embeddings):
    line = None if embeddings else prompt_csv.encode_line(head, prompt)
    if line is None:
        return f"{head} {','.join(str(int(t)) for t in prompt)}"
    return line


'''+start)
    return replace(server, '''self._send(f"{head} {','.join(str(int(t)) for t in prompt)}")''',
                   'self._send(_q4_line(head, prompt, embeddings))', 2)


def render(server, core, base, *, accounting=False, view=False, csv=False):
    if any(type(opt) is not bool for opt in (accounting, view, csv)):
        raise ValueError('Use explicit boolean switches')
    if tuple(hashlib.sha256(x).hexdigest() for x in (server, core, base)) != PINS:
        raise ValueError('Not the approved frontend sources')
    s, c = server.decode('utf8'), core.decode('utf8')
    if accounting or view:
        s = replace(s, 'class StrataEngine:\n', 'from serve.server_parts import q4_work\n\n\nclass StrataEngine:\n')
        anchor = 'timeout: float | None = None, born: int | None = None, lines_q=None):'
        options = (['expected=None', 'marker=None'] if accounting else []) + (['background=False'] if view else [])
        s = replace(s, anchor, anchor[:-2]+', *, '+', '.join(options)+'):')
    if accounting:
        s, c = bookkeeping(s, c)
    if view:
        s = drained_view(s)
    if csv:
        s = serialization(s)
    return s.encode('utf8'), c.encode('utf8'), base
