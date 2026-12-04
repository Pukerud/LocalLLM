"""Compatibility path for installed Hive bundles; implementation is in localllm/."""
import sys

from localllm.models.unsloth import unsloth_v31_v0159_tuned_profile as _implementation

sys.modules[__name__] = _implementation
