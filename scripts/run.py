#!/usr/bin/env python3
"""Run a named checkout command without depending on the caller's working directory."""
from pathlib import Path
from runpy import run_module
import sys

COMMANDS = {
    'menu': 'localllm.hive.hostllm_menu',
    'publish-retained': 'localllm.hive.install_retained_profiles',
    'prepare': 'localllm.strata.prepare_strata',
    'prepare-runtime': 'localllm.strata.prepare_strata_runtime',
    'prepare-orca': 'localllm.models.orca.prepare_orca',
    'prepare-orca-q4ks': 'localllm.models.orca.prepare_orca_q4ks',
    'prepare-orca-q4ks-141': 'localllm.models.orca.prepare_orca_q4ks_v0141',
    'orca-q4ks-native-validation': 'localllm.models.orca.orca_q4ks_v0141_native_validation',
    'prepare-ple-q8': 'localllm.models.sc117.prepare_ple_q8',
    'prepare-deepseek41': 'localllm.models.deepseek.prepare_deepseek41',
    'qwen4-fetch': 'localllm.qwen4.fetch_qwen4_heretic_q8',
    'qwen4-prepare': 'localllm.qwen4.qwen4_heretic_prepare',
}

if __name__ == '__main__':
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        sys.exit('Usage: scripts/run.py {' + ','.join(COMMANDS) + '} [args...]')
    target = COMMANDS[sys.argv.pop(1)]
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    run_module(target, run_name='__main__', alter_sys=True)
