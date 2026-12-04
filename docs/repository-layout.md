# Repository layout

| Path | Purpose |
|---|---|
| [`HostLLM.sh`](../HostLLM.sh), install and launch commands at the root | Stable operator and Hive command paths. |
| [`localllm/core/`](../localllm/core/) and [`localllm/hive/`](../localllm/hive/) | Shared lifecycle, ownership checks, menu and packaging. |
| [`localllm/qwen4/`](../localllm/qwen4/), [`localllm/strata/`](../localllm/strata/) and [`localllm/models/`](../localllm/models/) | Qwen4 runtime, shared Strata integration, model families and frozen recipes. |
| [`localllm/qualification/`](../localllm/qualification/) | Retained qualification dependencies. Dated controllers do not grant authority. |
| [`scripts/`](../scripts/) | Checkout tools and the Qwen4 CPU preparation scripts. |
| [`hive-llm-miner/`](../hive-llm-miner/) | Selectable Hive profiles, retained compatibility bundles, and the operating guide. |
| [`docs/`](README.md) and [`archive/`](../archive/) | Current profile guides, menu image, and historical reports and tools. |
| [`tests/`](../tests/), [`results/`](../results/) and [`benchmarks/`](../benchmarks/) | Regression fixtures and sanitized evidence; existing evidence paths remain stable. |

## Stable Hive paths and exact approvals

The small root Python files are forwarding entrypoints, not duplicate implementations. Installed Hive bundles and live process identity checks refer to these names. Keep them until a separately verified package migration can retire those paths. New Python code imports `localllm` directly. No global Python installation or import-path hook is needed.

Approval contracts hash the real package sources and retain hashes for the required compatibility entrypoints. Older source hashes will not unlock an updated checkout. On an already prepared worker, a checkout migration requires a reviewed refresh of only the existing policy paths and hashes, with the original recipe, runtime, model, scope and safety boundaries unchanged. Never copy approvals from an archived report or use them as permission to restart or signal anything. The existing installation and publication commands still enforce their own readiness and rental gates.

## Verification for a layout change

Run the CPU fixture suites as the unprivileged operator with GPUs hidden. Check links, the installed entrypoint paths, and exact normal approvals before and after a migration. Verify the API on any existing server without altering it. No package installation, profile switch, benchmark, or service restart is needed to verify a source-layout change.
