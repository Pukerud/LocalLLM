"""Read historic controllers with their original import names in CPU fixtures only."""
from contextlib import contextmanager
from importlib import import_module
import sys
from unittest.mock import patch

MODULES = {
    'commission_qwen4_hive': 'localllm.qwen4',
    'qualify_qwen4_heretic': 'localllm.qwen4',
    'strata_night_controller': 'localllm.qualification',
    'strata_night_safety': 'localllm.qualification',
    'strata_night_trial': 'localllm.qualification',
    'prepare_orca': 'localllm.models.orca',
    'strata_runtime': 'localllm.strata',
    'heretic_assets': 'localllm.models.swift',
    'heretic_profile': 'localllm.models.swift',
}


@contextmanager
def legacy_imports(*names):
    modules = {name: import_module(f'{MODULES[name]}.{name}') for name in names}
    with patch.dict(sys.modules, modules):
        yield
