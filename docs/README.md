# LocalLLM documentation

[Project overview](../README.md) · [HiveOS setup and operation](../hive-llm-miner/README.md) · [Repository layout](repository-layout.md) · [Archive](../archive/README.md)

## Profiles and serving

| Profile | Reference |
|---|---|
| Hy4.1-Flash 220B · [28] / [16] | [Native vision hold and combined GPU trials](profiles/HY41_STRATA_COMMISSION_20261230.md) · [Memory accounting and combined candidate](profiles/HY41_STRATA_COMBINED_20261230.md) · [Hive recovery, LAN client and measured document latency](profiles/HY41_STRATA_RECOVERY_20261230.md) · [Matched four-GPU tuning](profiles/HY41_STRATA_MATCHED_20261230.md) · [Decode bandwidth and offline kernel](../scripts/hy41-decode/README.md) · [Offline long-chat checkpoint experiment](../scripts/hy41-followup/README.md) · [GSQ + GCSA: Strata LAN and GPU baseline](profiles/HY41_STRATA_LAN_20261229.md) · [Offline tuning and repeated comparisons](profiles/HY41_STRATA_TUNING_20261229.md) · [Earlier llama.cpp LAN](profiles/HY41_GSQ_GCSA_20261229.md) · [Engine selection](profiles/HY41_GSQ_ENGINE_20261229.md) · [Earlier Hive-supervised vision hold](profiles/HY41_STRATA_HIVE_20261229.md) · [First Strata GPU trial](profiles/HY41_STRATA_GPU_20261229.md) · [Strata build and preparation](profiles/HY41_STRATA_PREP_20261229.md) · [Retired IQ2_M: GPU experts, vision, two native 1M slots and speed comparison](profiles/HY41_FLASH_UNBOUND_SPEED_20261228.md) · [Retired Q8_0 baseline](profiles/HY41_FLASH_UNBOUND_20261228.md) |
| Muse Glimmer 1.5 30B Uncensored · [27] / [15] (retired on worker) | [Two fixed 1M slots: Q8_0 performance and LAN checks](profiles/MUSE_GLIMMER_15_DUAL_20261219.md) · [Single-slot Q8_0 and DFlash-2 tuning](profiles/MUSE_GLIMMER_15_Q8_20261219.md) · [Original conversion, vision and Q4/Q8 comparison](profiles/MUSE_GLIMMER_15_20261219.md) |
| Qwen4 Heretic Q8_0 · [25] | [0.1.89 tuning completed: remaining five settings and LAN handoff](profiles/QWEN4_HERETIC_20261221_FINISH89.md) · [0.1.89 tuning: fused and balanced settings](profiles/QWEN4_HERETIC_20261221_TUNING89.md) · [Strata 0.1.89 vs 0.1.74: engine-only and Control comparisons](profiles/QWEN4_HERETIC_20261221_CUDA89.md) · [0.1.74 streaming tune](profiles/QWEN4_HERETIC_20261204_CUDA74_NIGHT.md) · [Four-slot configuration and LAN validation](profiles/QWEN4_HERETIC_20261204_FOUR_SLOT_LAN.md) · [Four-GPU comparison](profiles/QWEN4_HERETIC_20261204_QUICK_SLOTS.md) · [0.1.74 benchmark and LAN handoff](profiles/QWEN4_HERETIC_20261204_CUDA74_RETRY.md) · [MTP trial](profiles/QWEN4_HERETIC_20261204_CUDA74_MTP.md) |
| NemoChonk Nano 95B Heretic MXFP4 · [26] / [14] (retired on worker) | [512K-per-slot LAN serving](profiles/NEMOCHONK_NANO95_512K_LAN_20261218.md) · [Checkpoint intake](profiles/NEMOCHONK_NANO95_HERETIC_20261218.md) · [Context, shared 1M and MTP3 comparison](profiles/NEMOCHONK_NANO95_CONTEXT_TUNING_20261218.md) |
| Unsloth V3.1 IQ4_XS · [24] | [524,288 YaRN2, two slots, browser defaults](profiles/STRATA_V0166_524K_DEFAULTS_20261124.md) |
| SC117 · [7] / [18] | [Two-slot Q8 PLE preset](profiles/SC117_Q8_2SLOT.md) · [PLE asset notes](profiles/PLE_Q8.md) |
| Swift 1.5 Uncensored · [1] / [12] | [Two-slot profile](profiles/SWIFT15U_2SLOT_2026-09-26.md) |

## Evidence and history

- [Archived reports, retired Hive bundles, and one-off tooling](../archive/README.md)
- [Sanitized machine-readable results](../results/) · [Throughput CSV](../benchmarks/)
- [QEngine 1.7.1: exact Qwen4 asset intake, benchmark audit and dashboard preview](profiles/QWEN4_QENGINE_20261205.md)
- [Former README journal](archive/readme-history-2026-12-04.md) · [Former operator journal](../archive/reports/operator-notes-2026-12-04.md)

Old reports are observations, not live status or instructions. Keep detailed measurements in dated reports and the front page focused on getting started. See [how to refresh the menu image](menu-preview.md).
