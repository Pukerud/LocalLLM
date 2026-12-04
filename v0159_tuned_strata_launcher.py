#!/usr/bin/env python3
"""Compatibility path for installed Hive bundles; implementation is in localllm/."""
if __name__ == "__main__":
    from runpy import run_module

    run_module("localllm.models.unsloth.v0159_tuned_strata_launcher", run_name="__main__")
else:
    import sys

    from localllm.models.unsloth import v0159_tuned_strata_launcher as _implementation

    sys.modules[__name__] = _implementation
