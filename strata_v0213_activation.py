"""Compatibility path for installed Hive bundles; implementation is in localllm/."""
import sys

from localllm.strata import strata_v0213_activation as _implementation

sys.modules[__name__] = _implementation
