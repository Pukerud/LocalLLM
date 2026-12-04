# Qwen4 Q8 on Strata 0.1.74: two-group MTP enabled, benchmark blocked by host RAM

**Historical first RAM-limited trial.** [The later tuning run measured both MTP variants with the same 1M configuration](QWEN4_HERETIC_20261204_CUDA74_NIGHT.md). In the trial below, MTP startup succeeded but no MTP requests ran. The corrected recipe kept all four RTX 3090s, four slots, two decode groups, the exact weights and the 1,048,576-position configuration. With `STRATA_BATCH_SELF_COMMIT=0` and one Q8 draft proposal per slot, the signed engine reported `2 pipelined groups of 2 slots draft up to 1 MTP proposal per slot each window`. The prior [self-commit conflict](QWEN4_HERETIC_20261204_CUDA74_RETRY.md) is resolved at startup. No acceptance or speed result follows from that line.

| At the end of the MTP load | Sampled minimum | Existing loaded benchmark floor |
|---|---:|---:|
| Available **host RAM** | 23,421 MiB (22.87 GiB) | 24,576 MiB (24 GiB) |
| Free **GPU VRAM**, worst card | 6,591 MiB | 4,096 MiB per card |

There were 109 trial resource samples, max 60 °C. No new Xid or OOM-killer event was observed. The controller refused the benchmark before any synthetic client on the candidate. It was a host-memory headroom refusal, not an OOM, a failed draft verification or an MTP slowdown. Nothing was cleared or lowered to make the test run. Plain 0.1.74's previous 148.37 combined tok/s remains the matched reference, not a new measurement.

**Normal Hive [25]/[13] restored plain `quad-4-cuda74`.** Real key-free LAN text, reasoning, BF16 vision, tools, JSON, Host/Origin, four occupied slots and 49,149-input retrieval (4/4 ordered codes) passed on the restored service. The loaded context configuration is unchanged. Admission stayed active; no renter, container, power/clock, reset or reboot action. No candidate listener, temporary permission, lease or retry queued.

690 CPU regressions (4 skipped), eight shell suites and the pinned frontend's CPU-only environment propagation check passed. The normal serving recipe is unchanged; only its source bindings were refreshed. Before another live comparison, establish enough additional host headroom to stay above 24 GiB after loading the draft, without changing the reference recipe or lowering guards. Startup evidence is not proof of inference or permission to replay the window.

[Sanitized measurements](../../results/qwen4-heretic-cuda74-mtp-20261204.json)
