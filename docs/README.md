# LocalLLM documentation

[Project overview](../README.md) · [HiveOS setup and operation](../hive-llm-miner/README.md) · [Sanitized result data](../results/)

## Profiles and serving

| Profile | Reference |
|---|---|
| Qwen4 Heretic Q8_0 · [25] | [Four-slot configuration and LAN validation](../QWEN4_HERETIC_20261204_FOUR_SLOT_LAN.md) · [Asset and runtime preparation](../QWEN4_HERETIC_20261204.md) |
| Unsloth V3.1 IQ4_XS · [24] | [524,288 YaRN2, two slots, browser defaults](../STRATA_V0166_524K_DEFAULTS_20261124.md) |
| SC117 · [7] / [18] | [Two-slot Q8 PLE preset](../SC117_Q8_2SLOT.md) · [PLE asset notes](../PLE_Q8.md) |
| Swift 1.5 Uncensored · [1] / [12] | [Two-slot profile](../SWIFT15U_2SLOT_2026-09-26.md) |

## Benchmarks and recovery reports

Report paths are retained so existing references and result links still work. Dated observations, permissions, and menu instructions are historical. Use the operating guide and fresh checks for any live action.

- **Qwen4:** [Four-GPU layout comparison](../QWEN4_HERETIC_20261204_QUICK_SLOTS.md), [one-slot near-1M qualification](../QWEN4_HERETIC_20261204_POSTBOOT.md), [initial fault investigation](../QWEN4_HERETIC_20261204_LIVE.md), [qualification plan](../QWEN4_HERETIC_20261204_PLAN.md).
- **Unsloth:** [510K retrieval](../STRATA_V0166_510K_20261124.md), [blocked 500K attempt](../STRATA_V0166_500K_20261124.md), [0.1.66 candidate](../STRATA_V0220_CANDIDATE.md), [0.1.59 tuning](../STRATA_V0159_TUNED.md), [overnight benchmark methodology](../STRATA_OVERNIGHT_20261113.md).
- **SC117:** [Concurrency and cache](../SC117_Q8_CONCURRENCY_20261101.md), [512K fault and recovery](../SC117_512K_TEST_20261101.md).
- **Retired projects:** [TensorSharp trial and recovery](../TENSORSHARP_SWIFT_20261106.md), [DeepSeek V4.1](../DEEPSEEK41_ABIRAY.md), [Orca tuning](../ORCA_Q4KS_V01441.md), [Heretic RE](../HERETIC_RE.md).
- **Project journal:** [Archived README with the full dated log](archive/readme-history-2026-12-04.md).

## Documentation maintenance

Keep the main README focused on getting started and the current menu. Put detailed measurements and incident narratives in dated reports and link them here. See [how to refresh the menu image](menu-preview.md).
