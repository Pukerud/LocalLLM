# LocalLLM documentation

[Quick start](../README.md#quick-start) · [HiveOS setup and operation](../hive-llm-miner/README.md) · [Repository layout](repository-layout.md) · [Refresh the menu image](menu-preview.md)

## Profiles and serving

Use [HostLLM](../README.md#profiles) to switch Hive profiles or [manage model files](../hive-llm-miner/README.md#managing-model-files). Press `s` for storage or run `./HostLLM.sh --storage` for a read-only list. The separate Hive selector only sets the next start on an idle worker. The numbers are different.

| HostLLM | Hive selector | Profile | Reference |
|---:|---:|---|---|
| 12 | 1 | Swift 1.5 Uncensored | [Two-slot Q8 profile](profiles/SWIFT15U_2SLOT_2026-09-26.md) |
| 18 | 8 | SC117 | [Two-slot Q8 PLE trial](profiles/SC117_Q8_2SLOT.md) · [PLE assets](profiles/PLE_Q8.md) |
| 24 | 12 | Unsloth V3.1 IQ4_XS | [524,288 YaRN2 and browser defaults](profiles/STRATA_V0166_524K_DEFAULTS_20261124.md) |
| 25 | 13 | Qwen4 Heretic Q8_0 | [Four-slot configuration](profiles/QWEN4_HERETIC_20261204_FOUR_SLOT_LAN.md) · [0.1.74 streaming tune](profiles/QWEN4_HERETIC_20261204_CUDA74_NIGHT.md) |
| 26 | 14 | NemoChonk Nano 95B Heretic MXFP4 | [512K per slot](profiles/NEMOCHONK_NANO95_512K_LAN_20261218.md) |
| 27 | 15 | Muse Glimmer 1.5 30B Uncensored | [Two fixed 1M slots and Q8_0 performance](profiles/MUSE_GLIMMER_15_DUAL_20261219.md) |
| 28 | 16 | Hy4.1-Flash 220B GSQ-RCO + GCSA | [Hive recovery and LAN client](profiles/HY41_STRATA_RECOVERY_20261230.md) · [Tuned restoration](profiles/HY41_STRATA_COMMISSION_20261230.md#tuned-restoration) |

**Candidate, not live:** [Ajax 9B + Odysseus Agent, HostLLM 29 / Hive 17](profiles/AJAX_ODYSSEUS_20270101.md). [All 19 model files verified](profiles/AJAX_ODYSSEUS_20270101.md#guarded-ajax-download) and [CUDA runtime staged](profiles/AJAX_ODYSSEUS_20270101.md#gpu-routing-and-runtime-staging). Ajax and Jeff must share GPU 0. [Authenticated browser rehearsal](profiles/AJAX_ODYSSEUS_20270101.md#isolated-agent-and-browser-rehearsal) passed offline with simulated inference. No Hive deployment or fit test; [25] was serving at the last worker check.

The reference worker retired profiles 26 and 27. Dated reports describe the configuration at the time of measurement, not current availability or permission to start a model.

## HY4.1 performance and development

- **Serving:** [Build and preparation](profiles/HY41_STRATA_PREP_20261229.md) · [First GPU trial](profiles/HY41_STRATA_GPU_20261229.md) · [Hive vision checks](profiles/HY41_STRATA_HIVE_20261229.md) · [Strata LAN baseline](profiles/HY41_STRATA_LAN_20261229.md)
- **Performance:** [Offline tuning](profiles/HY41_STRATA_TUNING_20261229.md) · [Matched four-GPU measurements](profiles/HY41_STRATA_MATCHED_20261230.md) · [Document latency and cache reuse](profiles/HY41_STRATA_RECOVERY_20261230.md#a-new-question-about-an-existing-document)
- **Experiments:** [Decode bandwidth](../scripts/hy41-decode/README.md) · [Long-chat checkpoints](../scripts/hy41-followup/README.md) · [Memory accounting and combined build](profiles/HY41_STRATA_COMBINED_20261230.md) · [Native and combined GPU trial results](profiles/HY41_STRATA_COMMISSION_20261230.md#native-trial)
- **Earlier engines:** [Engine selection](profiles/HY41_GSQ_ENGINE_20261229.md) · [llama.cpp LAN](profiles/HY41_GSQ_GCSA_20261229.md) · [Retired IQ2_M comparison](profiles/HY41_FLASH_UNBOUND_SPEED_20261228.md) · [Retired Q8_0 baseline](profiles/HY41_FLASH_UNBOUND_20261228.md)

## Other profile benchmarks

- **Qwen4 0.1.74:** [Four-GPU comparison](profiles/QWEN4_HERETIC_20261204_QUICK_SLOTS.md) · [Benchmark and LAN verification](profiles/QWEN4_HERETIC_20261204_CUDA74_RETRY.md) · [MTP trial](profiles/QWEN4_HERETIC_20261204_CUDA74_MTP.md)
- **Qwen4 0.1.89:** [Comparison with 0.1.74](profiles/QWEN4_HERETIC_20261221_CUDA89.md) · [First two settings](profiles/QWEN4_HERETIC_20261221_TUNING89.md) · [Five follow-up settings and return to 0.1.74](profiles/QWEN4_HERETIC_20261221_FINISH89.md)
- **Qwen4 0.1.99:** [GPU trial: four-slot overlap unconfirmed, 0.1.74 restored](profiles/QWEN4_HERETIC_20261231_CUDA99.md#31-december-gpu-trial) · [Fresh reference and trial status](../results/qwen4-heretic-cuda99-trial-20261231.json)
- **QEngine 1.7.1:** [Qwen4 asset intake, benchmark audit and dashboard preview](profiles/QWEN4_QENGINE_20261205.md)
- **NemoChonk:** [Checkpoint intake](profiles/NEMOCHONK_NANO95_HERETIC_20261218.md) · [Context, shared 1M and MTP3 comparison](profiles/NEMOCHONK_NANO95_CONTEXT_TUNING_20261218.md)
- **Glimmer:** [Conversion, vision and Q4/Q8 comparison](profiles/MUSE_GLIMMER_15_20261219.md) · [Single-slot Q8_0 and DFlash-2 tuning](profiles/MUSE_GLIMMER_15_Q8_20261219.md)

## Evidence and history

- [Machine-readable results](../results/) · [Throughput CSV](../benchmarks/)
- [Archived reports, retired Hive bundles and one-off tooling](../archive/README.md)
- [Former README journal](archive/readme-history-2026-12-04.md) · [Former operator journal](../archive/reports/operator-notes-2026-12-04.md)
