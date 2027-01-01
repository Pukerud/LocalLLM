"""Source-independent checks for the offline Qwen4 host experiments."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'tests'), str(ROOT/'scripts/qwen4')]
import check_qwen4_legs as legs
import front74
import q4_work


class LegTrace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = [legs.PARITY]
        # The two passes in each group are intentionally unequal. A report
        # pairing the two middle passes, or pairing groups, gives a wrong win count.
        for cache in (0,1):
            for group in (0,1):
                for turn, (arm, cost) in enumerate(zip((0,1,1,0), (9,2,8,7))):
                    rows.extend(f'leg {cache} {group} {turn} {arm} {i} {cost*1000000} 1000000'
                                for i in range(65))
        cls.rows = [*rows, 'complete 1']
        cls.text = '\n'.join(cls.rows)+'\n'

    def test_shape_counts_and_direction(self):
        table = legs.summarize(legs.parse(self.text, True))
        self.assertEqual(len(table),10)
        for cache in (0,1):
            for name,n in zip(('all','short','long','four','mixed'),(65,5,5,25,30)):
                row = table[cache,name]
                self.assertEqual(row['reference_ms'], (8*n,n,9*n))
                self.assertEqual(row['candidate_ms'], (5*n,n,6*n))
                self.assertEqual(row['paired_ms'], (-n,3*n,7*n))
                self.assertEqual(row['wins'],2)

    def test_disabled_proof_is_not_timing(self):
        text = legs.PARITY+'\ncomplete 0\n'
        self.assertEqual(legs.parse(text, False), {})
        for raw,enabled in [(text,True), (self.text,False), (text,0), (self.text,1), (None,True)]:
            with self.assertRaises(ValueError):
                legs.parse(raw,enabled)

    def test_missing_duplicated_misordered(self):
        r = self.rows
        for rows in [r[:-1], r[1:], r[:66]+r[67:], r[:4]+r[3:], r[:65]+[r[64]]+r[66:],
                     r[:65]+[r[66],r[65]]+r[67:], r[:1]+r[521:1041]+r[1:521]+r[-1:]]:
            with self.assertRaises(ValueError):
                legs.parse('\n'.join(rows)+'\n',True)

    def test_bad_fields(self):
        for old,new in [('105240','105241'), ('complete 1','complete 0'), ('leg 0 0 0 0','leg 0 0 0 1'),
                        ('leg 0 0 1 1','leg 0 0 2 1'), ('leg 0 0 0 0 0','leg 0 0 0 0 1'),
                        (' 64 ', ' 65 '), ('\n','\r\n'), ('parity','paríty')]:
            self.assertIn(old,self.text)
            with self.assertRaises(ValueError):
                legs.parse(self.text.replace(old,new,1),True)
        for value in ['0', '-1', '+3', '01', '1.0', '1000000000000', '1e3', 'NaN', 'inf', '', '0 2']:
            for cost in ['9000000', '1000000']:
                with self.assertRaises(ValueError):
                    legs.parse(self.text.replace(cost,value,1), True)
        with self.assertRaises(ValueError):
            legs.parse(self.text[:-1],True)


class DraftWork(unittest.TestCase):
    @staticmethod
    def work(n,k):
        return dict(drafts_offered=n,drafts_accepted=k)

    def test_unknown_propagates_across_segments(self):
        real, unknown = self.work(3,1), self.work(None,None)
        self.assertEqual(q4_work.counters([self.work(0,0),real]),real)
        self.assertEqual(q4_work.counters([real,real]),self.work(6,2))
        self.assertEqual(q4_work.counters([]),{})
        for bad in ({}, unknown, self.work(None,0), self.work(-1,0), self.work(3,True), self.work(3,4),
                    self.work('4',0), self.work(3.0,2), self.work((1<<63)-1,0)):
            self.assertEqual(q4_work.counters([real,bad]),unknown)
            self.assertEqual(q4_work.counters([bad,real]),unknown)

    def test_positional_order_and_encoding(self):
        base = 'DONE 2 8 1.0 3.0 length'.split()
        unknown = self.work(None,None)
        self.assertEqual(q4_work.done_counts(base+['2','3','0']),self.work(3,2))
        self.assertEqual(q4_work.done_counts(base+['0','0','0']),self.work(0,0))
        self.assertEqual(q4_work.done_counts(base+['0',str((1<<63)-1),'0']),self.work((1<<63)-1,0))
        for extra in [[], ['0'], ['0','0'], ['2','1','0'], ['0','2','0','drafts=2:0']]:
            self.assertEqual(q4_work.done_counts(base+extra),unknown)
        for bad in ['00','+1','-0','1_0','3.0','３','9'*5000,str(1<<63),'True','NaN']:
            for k,n in [(bad,'2'),('0',bad)]:
                self.assertEqual(q4_work.done_counts(base+[k,n,'0']),unknown)
                self.assertEqual(q4_work.slot_counts(self.work(0,0),[f'drafts={n}:{k}']),unknown)

    def test_header_before_conversion(self):
        done = 'DONE 0 8 0.1 0.0 length 0 0 2 0 0 0 0 0.0 6 0 chunk=0 experts_streamed=0'.split()
        for reason in ('stop', 'hold', 'length', 'cancel', 'nonfinite'):
            self.assertTrue(q4_work.done_header(done[:5]+[reason]))
            self.assertTrue(q4_work.confirmed_slot(['BDONE','2','1',reason,'0.0'],2))
        self.assertFalse(q4_work.done_header(done[:5]))
        self.assertFalse(q4_work.done_header(done[:5]+['ok']))
        for invalid in ('', '-1', 'NaN', '+1.0', '1e500', '9'*5000, '1.00', '00', '４'):
            for i in (1,2,3,4):
                bad = done.copy()
                bad[i] = invalid
                self.assertFalse(q4_work.done_header(bad))
                self.assertEqual(q4_work.done_counts(bad), self.work(None,None))
            for i in range(8,18):
                bad = done.copy()
                bad[i] = ('chunk=' if i == 16 else 'experts_streamed=' if i == 17 else '')+invalid
                self.assertEqual(q4_work.done_metadata(bad), done[:6])
                self.assertEqual(q4_work.done_counts(bad), self.work(None,None))

    def test_read_cannot_exceed_local_prompt(self):
        base = 'DONE 0 8 1.1 0.0 cancel 0 0 2 0 0 0 0 0.0 6 0 chunk=0 experts_streamed=0'.split()
        for reused,read in ((0,8),(2,0),(2,6),(8,0),(9,0),(2,7),(8,1),(0,1<<63)):
            row = base.copy()
            row[8], row[14] = str(reused), str(read)
            self.assertEqual(q4_work.done_metadata(row),row if reused+read <= 8 else row[:6])
            self.assertEqual(q4_work.done_metadata(row[:9]),row[:9] if reused <= 8 else row[:6])
            self.assertEqual(q4_work.done_counts(row),self.work(0,0) if reused+read <= 8 else self.work(None,None))
        self.assertEqual(q4_work.done_metadata(base[:6]),base[:6])

    def test_prompt_provenance(self):
        row = 'DONE 1 10 0.1 0.2 stop 1 2 9 0 0 0 0 0.0 1 0 chunk=0 experts_streamed=0'.split()
        self.assertIs(q4_work.done_metadata(row,expected=10),row)
        for length in (0,8,9,11):
            self.assertEqual(q4_work.done_metadata(row,expected=length),row[:6])
        for reason in ('stop','hold','length','cancel','nonfinite'):
            bad = row.copy()
            bad[5], bad[14] = reason, '0'
            self.assertEqual(q4_work.done_metadata(bad),bad if reason in ('cancel','nonfinite') else bad[:6])
        self.assertFalse(q4_work.known_read({}))
        self.assertFalse(q4_work.known_read(dict(reused=None,prompt_read=1,generated=2)))
        self.assertTrue(q4_work.known_read(dict(reused=0,prompt_read=0)))
        for reason in ('cancel','nonfinite'):
            self.assertFalse(q4_work.known_read(dict(reused=2,finish=reason,generated=0)))
            self.assertTrue(q4_work.known_read(dict(reused=2,finish=reason,generated=1)))
            self.assertTrue(q4_work.known_read(dict(reused=2,finish=reason,generated=0,prompt_read=0)))

    def test_contiguous_reads_only(self):
        first = dict(reused=2,prompt_read=2)
        for off in range(9):
            last = dict(reused=off,prompt_read=8-off)
            self.assertEqual(q4_work.yielded_read([first,last],8),6 if off == 4 else None)
        for read in (None, True, 2.0, -1, 5):
            self.assertIsNone(q4_work.yielded_read([first,dict(reused=4,prompt_read=read)],8))
        for off in (True,1.0,None):
            self.assertIsNone(q4_work.yielded_read([dict(reused=0,prompt_read=1),dict(reused=off,prompt_read=7)],8))
        self.assertIsNone(q4_work.yielded_read([],8))
        self.assertIsNone(q4_work.yielded_read([first],8.0))
        self.assertEqual(q4_work.yielded_read([first,dict(reused=4,prompt_read=0)],8),2)
        self.assertTrue(q4_work.known_read(first,4))
        self.assertFalse(q4_work.known_read(first,8))
        legacy = dict(finish='stop',reused=2,generated=1)
        self.assertTrue(q4_work.known_read(legacy,8))
        self.assertFalse(q4_work.known_read(dict(legacy,prompt_read=None),8))
        self.assertFalse(q4_work.known_read(dict(legacy,reused=9),8))

    def test_yield_requires_matching_request_and_end_offset(self):
        leg = dict(reused=2,prompt_read=2,prompt_tokens=8,generated=0,finish='cancel')
        for slot in (None,True,0,2):
            for fields in ('YIELDED 2 4','YIELDED 0 4','YIELDED 2 04','YIELDED 2 ４','YIELDED 2 4 extra',
                           'YIELDED 2','YIELDED 2 3','YIELDED 2 9','YIELDED 2 '+('9'*5000)):
                m = q4_work.YieldMarker()
                m.requested = slot
                m.observe(fields.split())
                out = dict(leg)
                m.done(out)
                expected = 2 if fields == f'YIELDED {slot} 4' else None
                self.assertEqual(out,dict(leg,prompt_read=expected))
        for changes in (dict(prompt_tokens=4),dict(generated=1),dict(generated=False),dict(finish='stop'),
                        dict(prompt_read=None),dict(reused=2.0),dict(prompt_tokens=None)):
            m = q4_work.YieldMarker()
            m.requested = 2
            m.observe(['YIELDED','2','4'])
            out = dict(leg,**changes)
            m.done(out)
            self.assertIsNone(out['prompt_read'])

    def test_yield_declined_repeated_early_or_late(self):
        row = ['YIELDED','0','4']
        for mode in ('declined','repeat','early','late'):
            m = q4_work.YieldMarker()
            if mode == 'early':
                m.observe(row)
            m.requested = 0
            if mode == 'repeat':
                m.observe(row)
                m.observe(row)
            leg = dict(reused=2,prompt_read=2,prompt_tokens=8,generated=0,finish='cancel')
            m.done(leg)
            if mode == 'late':
                m.observe(row)
            self.assertEqual(leg['prompt_read'],2 if mode == 'declined' else None)
            self.assertEqual(leg['reused'],2)

    def test_yield_wire_delimiters_and_truncation(self):
        original = dict(reused=2,prompt_read=2,prompt_tokens=8,generated=0,finish='cancel')
        valid = 'YIELDED 0 4'
        for raw in (valid, valid+'\n', valid+'\r\n', 'YIELDED', 'YIELDED\n', 'YIELDED\t0 4',
                    ' YIELDED 0 4', 'YIELDED  0 4', 'YIELDED 0\u00a04', valid+' ', valid+'\n\n'):
            m = q4_work.YieldMarker()
            m.requested = 0
            m.observe_line('YIELDED_OTHER 0 0')
            m.observe_line(raw)
            leg = original.copy()
            m.done(leg)
            self.assertEqual(leg['prompt_read'],2 if raw in (valid,valid+'\n',valid+'\r\n') else None,raw)
            m.observe_line('YIELDED\n')
            self.assertIsNone(leg['prompt_read'])

    def test_duplicate_header_requires_agreement(self):
        first = dict(generated=2,prompt_tokens=8,prompt_ms=4.0,decode_ms=3.0,finish='stop')
        fields = 'DONE 2 8 4 3.0 stop'.split()
        self.assertTrue(q4_work.same_header(first,fields))
        for i,token in enumerate(('DONE1','3','7','1.0','9','hold')):
            self.assertFalse(q4_work.same_header(first,fields[:i]+[token]+fields[i+1:]))
        self.assertFalse(q4_work.same_header(q4_work.partial(first),fields))
        self.assertFalse(q4_work.same_header(first,['DONE','9'*5000,*fields[2:]]))

    def test_done_tail_order_and_chain(self):
        base = 'DONE 4 8 1.1 2.3 cancel 1 5 3 2 8 1 0 0.0 5 0'.split()
        keys = ['chunk=5','experts_streamed=1']
        for tail in [keys,['0','1','1','4','2',*keys]]:
            self.assertEqual(q4_work.done_counts(base+tail),self.work(5,1))
        for tail in [keys[::-1],keys*2,['1','0','0','0','2',*keys],['0','0','1','0','2',*keys],
                     ['0']*4+keys, ['0']*6+keys, ['0']*5+['chunk=1','drafts=2:1']]:
            self.assertEqual(q4_work.done_counts(base+tail),self.work(None,None))

    def test_slot_confirmation_and_malformed_tails(self):
        slot = 'BDONE 2 3 cancel 2.0'.split()
        tail = ['read=0.5','drafts=3:1']
        self.assertTrue(q4_work.confirmed_slot(slot+tail,2))
        self.assertFalse(q4_work.confirmed_slot(slot+tail,0))
        self.assertFalse(q4_work.confirmed_slot('BDONE 2 3 nonfinite 2.0 drafts=3:1'.split(),2))
        for bad in [tail[::-1],tail*2, ['read=1','read=2'], ['read=inf'], ['read=NaN'], ['read=1e500'],
                    ['drafts=1:2'],['drafts=01:0'],['drafts=1:0','x'], ['draft=1:0'],['extra=1']]:
            self.assertFalse(q4_work.confirmed_slot(slot+bad,2))
            self.assertEqual(q4_work.slot_counts(self.work(2,0),bad), self.work(None,None))

    def test_slot_increment_once(self):
        first = self.work(2,0)
        self.assertEqual(q4_work.slot_counts(first,['read=1.5']),first)
        self.assertEqual(q4_work.slot_counts(first,['read=1.5','drafts=3:1']),self.work(5,1))
        self.assertEqual(q4_work.slot_counts(first,['drafts=3:1','drafts=3:1']),self.work(None,None))
        self.assertEqual(q4_work.slot_counts({},['drafts=3:1']),self.work(None,None))
        self.assertEqual(q4_work.slot_counts(first,['draft_n=2']),self.work(None,None))
        self.assertEqual(q4_work.slot_counts(first,[f'drafts={(1<<63)-2}:0']),self.work(None,None))
        self.assertEqual(first,self.work(2,0))

    def test_partial_does_not_publish_or_mutate(self):
        last = dict(self.work(3,1),reused=17,prompt_ms=2.5,decode_ms=11,generated=3)
        out = q4_work.partial(last)
        self.assertEqual(out,dict(self.work(None,None),reused=17,prompt_ms=2.5,decode_ms=None,generated=None))
        self.assertEqual(last['drafts_offered'],3)

    def test_only_the_same_leg_skips_readdition(self):
        leg = dict(self.work(5,1),prompt_ms=2,decode_ms=9,generated=2)
        carry = dict(leg,_last_leg=leg,prompt_read=7)
        calls = []
        def add(c,l):
            calls.append((c,l))
            return dict(l)
        self.assertEqual(q4_work.finish(carry,leg,add),dict(leg,prompt_read=7))
        self.assertEqual(calls,[])
        self.assertEqual(q4_work.finish(carry,leg.copy(),add)['drafts_offered'],10)
        self.assertEqual(len(calls),1)

    def test_first_read_and_clock_follow_identity(self):
        leg = dict(self.work(1,0),generated=1,decode_ms=2,prompt_ms=1,reused=9,prompt_read=1)
        for same in (False,True):
            for missing in (False,True):
                for reuse,read in ((0,8),(2,6),(None,None),(2,None)):
                    carry = dict(leg,_last_leg=leg,reused=reuse,prompt_read=read,prompt_ms=4,_missing_clock=missing)
                    last = leg if same else leg.copy()
                    out = q4_work.finish(carry,last,lambda c,l:dict(l,prompt_ms=c['prompt_ms']))
                    self.assertEqual((out['reused'],out['prompt_read']),(reuse,read))
                    self.assertEqual(out['prompt_ms'],None if missing else 4)
                    self.assertEqual(out['drafts_offered'],1 if same else 2)
                    self.assertNotIn('_last_leg',out)
                    self.assertNotIn('_missing_clock',out)
        carry = dict(leg,_last_leg=leg)
        out = q4_work.finish(carry,dict(leg,prompt_ms=None),lambda c,l:dict(l,prompt_ms=4))
        self.assertIsNone(out['prompt_ms'])
        self.assertEqual((leg['prompt_ms'],leg['reused'],leg['prompt_read']),(1,9,1))

    def test_slot_headers_are_not_prefix_matches(self):
        good = 'BDONE 2 0 stop 0.0'.split()
        self.assertTrue(q4_work.confirmed_slot(good,2))
        for n in range(len(good)):
            self.assertFalse(q4_work.confirmed_slot(good[:n],2))
        for i,value in ((0,'BDONE2'),(1,'02'),(1,'２'),(2,'+1'),(2,str(1<<63)),(3,'ok'),(4,'nan'),(4,'1e4')):
            row = good.copy()
            row[i] = value
            self.assertFalse(q4_work.confirmed_slot(row,2))

    def test_reject_wrong_preimage_or_flag(self):
        for setting in ('accounting','view','csv'):
            with self.assertRaisesRegex(ValueError, 'explicit boolean'):
                front74.render(b'',b'',b'',**{setting:1})
        with self.assertRaisesRegex(ValueError,'approved frontend'):
            front74.render(b'',b'',b'')
        with self.assertRaisesRegex(ValueError,'anchor'):
            front74.replace('twice twice','twice','once')
