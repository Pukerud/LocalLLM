#!/usr/bin/env python3
"""Compatibility path for installed Hive bundles; implementation is in localllm/."""
if __name__ == "__main__":
    from runpy import run_module

    run_module("localllm.qwen4.qwen4_hive_supervisor", run_name="__main__")
else:
    import sys

    from localllm.qwen4 import qwen4_hive_supervisor as _implementation

    sys.modules[__name__] = _implementation
