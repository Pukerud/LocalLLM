#!/usr/bin/env python3
"""Compatibility path for installed Hive bundles; implementation is in localllm/."""
if __name__ == "__main__":
    from runpy import run_module

    run_module("localllm.hive.hive_profile_switch", run_name="__main__")
else:
    import sys

    from localllm.hive import hive_profile_switch as _implementation

    sys.modules[__name__] = _implementation
