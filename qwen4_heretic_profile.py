"""Compatibility path for installed Hive bundles; implementation is in localllm/."""
import sys

from localllm.qwen4 import qwen4_heretic_profile as _implementation

sys.modules[__name__] = _implementation
