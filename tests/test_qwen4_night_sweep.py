"""GPU-free scope and winner checks for the exact Qwen4 night sweep."""
import copy
import unittest

from localllm.qwen4 import qwen4_night_sweep as N

P, V = N.P, N.V


def row(seconds, gap=2.8):
    return {'features':True,'holdout':[1]*6,'cached_followup':{'reused':3500},
            'decode':[{'wall_s':seconds},{'wall_s':seconds+.05}],
            'four':[{'wall_s':5.2},{'wall_s':5.15}],
            'mixed':{'wall_s':7.4,'last_ttft_s':5.2},
            'solo':[{'lines':n,'seconds':4.0} for n in (180,1500)],
            'join':{'max_writer_gap_during_read_s':gap,'reader_ttft_s':3.,'emissions_during_prefill':[2,2,2]}}


class Sweep(unittest.TestCase):
    def test_only_explicit_deltas_change(self):
        cfg=P.configuration(V.PLAIN,trial=True)
        self.assertEqual(len(V.TUNING),len(set(V.TUNING)))
        def args(c):
            a=c['args']
            return tuple(a[a.index(k)+1] for k in ('--native','--native-dense-gguf','--max-context','--kv','--kv-resident',
                   '--ple-gguf','--ple-io','--conversation-cache-mib','--conversation-cache-slots','--vram-reserve-mib'))
        for case in V.TUNING:
            arm=P.configuration(case,trial=True)
            self.assertEqual(args(arm),args(cfg));self.assertEqual(arm['vision'],cfg['vision'])
            for k in ('engine_silence_s','lib_dirs','port','host','gpu','parallel','sampling','cwd','exe'):
                self.assertEqual(arm[k],cfg[k])
            self.assertEqual(arm['args'][arm['args'].index('--batch-groups')+1],str(P.case_recipe(case)[1]))
            self.assertEqual('--mmap-experts' in arm['args'],case in V.MAPPED)
            if case in V.DRAFTS:
                self.assertEqual(arm['env']['STRATA_BATCH_SELF_COMMIT'],'0')
                self.assertEqual(arm['env']['STRATA_PIPED_MTP'],str(V.DRAFTS[case]))
        self.assertNotIn('--mmap-experts',cfg['args'])

    def test_winner_has_sustained_decode_gain_and_parity(self):
        baseline=row(15.)
        faster=row(13.)
        self.assertEqual(N.pick({V.PLAIN:baseline,V.PIPE4:faster}),V.PIPE4)
        for change in ({'holdout':[0,1,1,1,1,1]},{'cached_followup':{'reused':0}},
                       {'join':row(13.,4.0)['join']},{'decode':row(15.)['decode']}):
            z=copy.deepcopy(faster);z.update(change)
            self.assertEqual(N.pick({V.PLAIN:baseline,V.PIPE4:z}),V.PLAIN)
        self.assertEqual(N.pick({V.PLAIN:baseline,V.MAPPED_MTP:faster}),V.PLAIN)
        self.assertEqual(N.pick({V.PLAIN:baseline,V.MAPPED_MTP:{**faster,'observed_verify_counters':[(100,60)]*8}}),V.MAPPED_MTP)
        self.assertEqual(N.pick({V.PLAIN:baseline,V.OVERLAP:{**row(15.,1.),'observed_concurrent_native_rows':90}}),V.OVERLAP)
