# Repository layout

| Path | Purpose |
|---|---|
| [`HostLLM.sh`](../HostLLM.sh) and root runtime modules | Operator menu, preparation, identity-bound lifecycle and profile validation. Start here for live changes. |
| [`hive-llm-miner/`](../hive-llm-miner/) | Retained package sources and the HiveOS guide. Four selectable profiles plus three compatibility bundles for prior Unsloth selections. |
| [`docs/`](./) | Operating references, current profile notes, and the menu image. |
| [`tests/`](../tests/) | CPU regression coverage, historical wrapper fixtures, and explicitly scoped validation clients. |
| [`results/`](../results/) and [`benchmarks/`](../benchmarks/) | Sanitized measurements. Stable paths, including exact-digest receipts used by retained profiles. |
| [`archive/`](../archive/) | Completed reports, retired installers/wrappers, and one-off test or publishing scripts. Not used for normal hosting. |

## Why some older Python files remain at the root

An old profile name is not enough to establish that a module is dead. The shared Strata launcher imports some legacy modules, the SC117 recipe consumes pinned older preset metadata, and retained permissions bind exact file paths and bytes. A file such as `publish_v0166_defaults.py` is still hashed by [24]'s approval, even though the publication already happened. Moving it would break readiness. The three retired Unsloth menu IDs [21]–[23] are likewise not selectable, but their owned-stop logic and package source paths are retained.

Before moving more code, check Python imports, shell entrypoints, absolute paths, package allowlists, tests, and policy/receipt hashes. Keep signs of old deployments available for exact old-process recognition, but never turn the archive into a fallback execution path. Keep the overview, maintenance rules and explicitly linked featured guides at their stable paths. Use relative links to moved material; old external bookmarks can be recovered from the [pre-move snapshot](https://github.com/Pukerud/LocalLLM/tree/78a0e3b).

## Verification for a layout change

Run the Python and shell fixture suites as the unprivileged operator with GPUs hidden. Validate links, imports, retained profile paths and receipt hashes, plus read-only status on a running worker. No installer, package publisher, test controller or service restart is needed to verify a repository move.
