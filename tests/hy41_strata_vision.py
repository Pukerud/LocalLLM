"""Offline-only A/B regression. No worker, GPU, real projector, TCP or live inference.

Use the original reviewed05 tree and a fresh pinned candidate tree. Both
use the same new packaged HTTP code (including its CPU pixel check). Delay ONLY the mock
projector; the packaged handler, HTTP client and scheduler guard are real.
"""
import argparse
import os
from pathlib import Path
import shlex
from types import SimpleNamespace
import subprocess as sp
import tempfile
from unittest.mock import patch

import hy41_strata_http as http
from hy41_strata_dual import compile_fixture, compile_mock, pipe, protocol, require
import hy41_strata_quality as quality


def original(native, dest):
    require(http.kit.sha(native / 'gsq_dual.inc') == 'c58d24c8d9e32b4de43b03223365122714c9aad6836478eb8ebea3f39b8d1efb'
            and http.kit.sha(native / 'serve.cpp') == 'f78e4c0bed0098ff5053ad843edcfaa1c34c14e1e5f650ce8f627baa26fec6a9',
            'wrong synchronous baseline')
    return compile_fixture(native, dest)


def slow(baseline, resources):
    api = quality.TrialAPI()
    samples = []
    def guard(idle):
        health, status, slots = [api.obj(p) for p in ('/health', '/v1/status', '/slots')]
        s = health['gsq']
        samples.append((s['busy'], s['waiting'], s['admitting'], status['activity']['in_flight']))
        quality.handoff.check_api(health, status, slots, idle=idle)
        return resources(idle)
    with patch.object(quality, 'secrets', SimpleNamespace(randbelow=lambda _: 123)):
        try:
            result = quality.exercise('vision', guard)
        except quality.handoff.SchedulerError as exc:
            import hive_trial
            tag, report = hive_trial.refusal(exc)
            require(baseline and tag == 'hold' and report['idle'] is False and
                    tuple(report['scheduler']) == samples[-1] == (1, 1, 0, 2), 'not the expected slow control-path refusal')
            api.idle()
            print('REPRODUCED_MOCK_HOLD: busy, waiting, admitting, in_flight', samples[-1])
            return
        require(not baseline and result['peak'] == 2 and all(row['overlap_steps'] > 0 for row in result['rows']) and
                any(row[0] == 2 for row in samples) and all(row[1:3] == (0, 0) for row in samples),
                'did not prove two native slots with overlapping synthetic replies and no queue')
        api.idle()
        print('MOCK_VISION_ADMISSION_OK: two distinct slots, no waiting, overlap and cleanup')


def protocol_checks(exe):
    protocol(exe)
    for fault in ('MOCK_PROJECTION_ERROR', 'MOCK_UPLOAD_ERROR'):
        with patch.dict(os.environ, {fault: '1'}):
            # Keep stdin open: an EOF is a separate explicit exit path.
            with sp.Popen([exe], stdin=sp.PIPE, stdout=sp.PIPE) as p:
                p.stdin.write(b'BGENI 0 2 left.bin 43,5\n')
                p.stdin.flush()
                require(p.wait(timeout=5) == 3 and b'BT ' not in p.stdout.read(), 'image failure fell back to text')
    with patch.dict(os.environ, MOCK_SLOW_VISION='1'), pipe(exe) as (send, read):
        send('BGENI 0 3 left.bin 43,5')
        require(read()[0] == 'DONE' and read() == ['BADM', '0', '1'], 'first admission')
        send('BSTOP 0\nBGEN 1 1 37')
        require(read()[0] == 'DONE' and read() == ['BADM', '1', '1'], 'control blocked by vision')
        require(read() == ['BT', '1', '37'] and read()[:4] == ['BDONE', '1', '1', 'length'], 'peer blocked')
        require(read()[:4] == ['BDONE', '0', '0', 'cancel'], 'lost targeted image cancellation')
        send('BGEN 0 1 41')
        require(read()[0] == 'DONE' and read() == ['BADM', '0', '1'] and read() == ['BT', '0', '41'] and
                read()[:4] == ['BDONE', '0', '1', 'length'], 'stale image on slot reuse')
    with patch.dict(os.environ, MOCK_UNTIL_CANCEL='1'):
        with pipe(exe) as (send, read):
            send('BGENI 1 1 right.bin 43,5')
            require(read()[0] == 'DONE' and read() == ['BADM', '1', '1'], 'missing slow task')
            send('BSTOP 1')
            require(read()[:4] == ['BDONE', '1', '0', 'cancel'], 'cancellation did not reach the encoder')
            send('BGENI 0 1 left.bin 43,5\nBGENI 1 1 right.bin 43,5')
            for b in ('0', '1'):
                require(read()[0] == 'DONE' and read() == ['BADM', b, '1'], 'missing admission before QUIT')
            # pipe() requires QUIT and exit within four seconds, before either synthetic timeout.
    print('MOCK_VISION_CANCEL_OK: peer progress, targeted stop, active QUIT, safe reuse, fail closed')


def projector(args):
    """Run the real CPU encoders with synthetic tensors; no model data or CUDA."""
    metadata = args.projector_metadata
    require(metadata.stat().st_size == 784523840 and metadata.stat().st_blocks <= 64 and
            http.kit.sha(metadata) == 'aca41af3e6641f61809b91862c70ef015df95a117a4bb229fe95335f52ae2974',
            'requires the pinned sparse directory fixture, not the serving projector')
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        with (work / 'synthetic.gguf').open('xb') as f, metadata.open('rb') as src:
            f.write(src.read(32768))
            f.truncate(784523840)
        rows = []
        for tree, pin, flags in (
            (args.original, '5e19f9255b683b321b971430ba86f9e6e067e2751e71864de4bb6839dd0a49c2', []),
            (args.candidate, 'a7aed8490c4d5943e13e00f5c3e31c896a3359d8e094797c4ffcfc7fdd847a5e', ['-DASYNC_GSQ']),
        ):
            src = tree / 'engine/src/hy4flash_gguf/vision_cpu.cpp'
            require(http.kit.sha(src) == pin, 'unexpected CPU encoder')
            exe = work / ('vision-' + pin[:8])
            sp.run([*shlex.split(os.environ.get('CXX', 'c++')), '-std=c++20', '-O3', '-mavx2', '-mfma', '-mf16c',
                    '-pthread', *flags, '-I', tree / 'engine/include', src, Path(__file__).with_name(
                        'hy41_strata_projector.cpp').resolve(), '-o', exe], cwd=work, check=True, timeout=150)
            rows.append(sp.check_output([exe], cwd=work, timeout=120))
        require(rows[0] == rows[1] and len(rows[0]) == 14 * 3072 * 4, 'different CPU image projections')
    print('CPU_PROJECTOR_OK: 14 x 3072 synthetic values, sequential vs paired byte equality, early cancellation')


def main():
    http.kit.offline()
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('original', 'candidate', 'package', 'header', 'projector_metadata'):
        parser.add_argument(name, type=lambda s: Path(s).resolve(strict=True))
    args = parser.parse_args()
    require(args.original != args.candidate, 'never alter the original tree')
    projector(args)
    with tempfile.TemporaryDirectory() as tmp:
        exe = compile_mock(args.candidate / 'engine/src/hy4flash_gguf', Path(tmp))
        protocol_checks(exe)
    for baseline in (True, False):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, MOCK_SLOW_VISION='1'):
            http.run(args.original if baseline else args.candidate, args.header, Path(tmp), args.package,
                     compiler=original if baseline else compile_mock, vision_probe=lambda r: slow(baseline, r))
    with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, MOCK_SLOW_VISION='1'):
        http.run(args.candidate, args.header, Path(tmp), args.package)
    print('OFFLINE_VISION_AB_OK: no live OCR, GPU or throughput inference')


if __name__ == '__main__':
    main()
