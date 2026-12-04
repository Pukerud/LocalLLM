#!/usr/bin/env python3
"""Compatibility path for installed Hive bundles; implementation is in localllm/."""
if __name__ == "__main__":
    from runpy import run_module

    run_module("localllm.core.hosting_lifecycle", run_name="__main__")
else:
    import sys

    from localllm.core import hosting_lifecycle as _implementation

    sys.modules[__name__] = _implementation
