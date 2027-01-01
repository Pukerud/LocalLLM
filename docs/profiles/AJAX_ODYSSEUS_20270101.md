# Ajax 9B and Odysseus Agent — inactive candidate, 1 January 2027

**All 19 model files verified; Ajax is not serving.** Normal Qwen4 [25] / Hive [13] continued serving during the download. The candidate console is not the dispatched menu. There is no Ajax runtime, Hive profile, login or launch grant on the worker. Ajax has not run on the GPU. No action is queued. Do not install this branch over a sealed checkout or replay the interrupted maintenance transaction.

## What [29] / [17] targets

| Component | Pinned choice |
|---|---|
| Model | [Publisher GGUF](https://huggingface.co/pewdsiepie/Ajax-9B-GGUF/tree/9b5d7f1e836ebf8c3d1061264aedfb482ced73ed), Q8_0 base **plus** F32 LoRA and F16 vision projector |
| Inference | Dedicated copy of llama.cpp `b4db4eb`, physical GPU 0 only, one slot, 262,144 positions, F16 K/V, no shifting, no speculative decoding |
| Harness | [Odysseus stable source](https://github.com/odysseus-dev/odysseus/tree/a2aa081b2592fb7a5f2394a5f60399222e9b6304), isolated workspace and authenticated Agent mode |
| Routing | CPU-only [Jeff](https://github.com/firelex/jeff/tree/3720e7c66d73b79a6e90189f3d5b0d6ecf03ddc0), [v1.3 base](https://huggingface.co/mstrasser/jeff-base/tree/3cf045d8a52dc3ac2c6d0c842071235984d5fdf5), separate `ajax-router` and `ajax-think-router` adapters |
| Network | Trusted firewalled LAN only. Authenticated workspace on 7011; key-free model API on 8080. Model backend and router on private loopback. No public deployment. |

The [download example](https://data.pewdiepie.com/how-to-download) uses 65,536 positions. The [architecture](https://huggingface.co/pewdsiepie/Ajax-9B/blob/main/config.json) specifies 262,144. The **downloaded Q8_0 GGUF** also declares `qwen35.context_length = 262144`. That verifies the file metadata, not VRAM fit, the usable Agent budget or long-context retrieval. Do not silently shrink it, change precision or add a second card. With eight full attention layers, four KV heads and head dimension 256, the nominal F16 full-attention KV allocation alone is 8 GiB. That excludes recurrent state, weights, projection and compute buffers.

## Guarded Ajax download

The [separate foreground command](../../scripts/ajax_prefetch.py) is installed as `/opt/hostllm-ajax-fetch1` on the reference worker. It does not modify either console. The normal menu still refuses online downloads. From an interactive operator terminal the read-only check is:

```sh
sudo -n -- /usr/bin/python3.10 -ISB -X pycache_prefix=/dev/null /opt/hostllm-ajax-fetch1 check
```

`check` neither reserves access nor hashes model data. Only a separately requested `download` performs a transfer or manual resume; it repeats all checks. **This intake is complete; no need to run it again.** The command targets the exact 19 [catalog files](../../localllm/hive/ajax_assets.py) only, not dependencies, runtime setup, login, profile installation or startup. It refuses if Ajax deployment or competing state is present. No other profile gets an exception.

- Require the same stock four-card Qwen4 .74 owner, RUN, selection, approval, process family, listener, configuration and lock identities. Require active admission, empty Docker, clear auxiliary ports, no API clients, four idle slots, empty queues, fresh accounting, unchanged request count and a 120-second quiet period. The monitor checks while the network reader is blocked. Polling is not instantaneous: a refusal ends the operation, never the serving process. No automatic retry or restart.
- One parent-linked UID 1000 child, GPUs hidden, handles HTTPS and all model bytes. The existing [storage primitives](../../localllm/hive/model_storage.py) preserve the 64 MiB/s transfer limit, 128 GiB reserve plus 1 GiB margin, exclusive storage lock, checked byte ranges, private parts and no-overwrite renames. Every part needs its full SHA-256 before publication. Only the short publication step takes the nonblocking lifecycle and selector locks, in that order. The child hashes every final file again outside these locks.
- Inspect any interruption before resuming: a partial transfer can leave `.hostllm-part` files, and an interrupted publication or read-back can leave some or all final names. File presence alone does not prove verification. There is no automatic cleanup or grant. Preserve the earlier setup claim separately.

### Worker evidence · 1 January 2027 UTC

- The read-only check saw 0/19 files. The foreground command ran from 15:28:35 to 15:42:08 (812.2 seconds including checks and verification). All **12,860,025,577 bytes** matched the pinned SHA-256 hashes twice; independent inventory confirmed 19 private UID 1000 files, no missing files, and 389 GiB free. The runtime seal was absent as expected. The Qwen4 owner did not change during intake. OSN had cycled Hive independently at 14:39, so this was a fresh proof, not a reuse of the 14:03 observation.
- Header-only inspection at 15:43:26 found Qwen35 file type 7, 258 Q8_0 and 184 F32 tensors, four KV heads, key/value lengths 256, full-attention interval four and a chat template. The GGUF reports 33 blocks; do not assume the extra block is in the active inference path. The LoRA has 496 F32 tensors. The vision projector advertises `qwen3vl_merger` and has 112 F16 and 222 F32 tensors. No model was loaded to obtain this information.
- Key-free LAN Qwen4 text SSE and ordered two-image vision passed at 15:43:42–43. At 15:44:06 stock .74 was still selected and serving, both requests accounted for, all four slots idle, no clients, no containers and active admission. No miner command, marker or dispatcher change was needed.
- [Offline coverage](../../tests/test_ajax_prefetch.py): 13 added checks, including a stalled direct child, new client, rental refusal, exact resume, corrupt file, locked commit and independent read-back. 823 Python passes, six skips, five worker-only modules excluded, eight shell suites and 127 packaged checks. These interruption cases used synthetic inputs, not a real rental.

## Installation boundary

The [offline packager](../../scripts/package_ajax.py) takes a local copy of the exact prior dispatch script and an unused output filename. Run as UID 1000 with `python3 -ISB`, CUDA hidden. It builds a deterministic JSON payload, not an installer. The tested 25 files plus proposed dispatcher are 605,096 bytes, SHA-256 `669ef083cf595cdc66f8790096c7e02006e3458b353380fc6f2b538ed04049ff`. Nothing in this artifact authorizes activation. The existing general installer is **not** the publication path for this overlay. The worker's original selector, checkout, grants, consumed claims, other profiles and launcher must stay intact.

1. Require a fresh, operator-coordinated inactive maintenance window. Keep admission active, Docker empty and the machine free of miner commands, manual services, leases, pending transfers, clients and GPU work. Independently verify hardware, ownership, configuration and the rollback target. External activity ends the operation. Do not repeatedly stop the miner to make time for downloads.
2. In that window only, publish the new inactive bundle and separate `profile-menu-v2.sh` with lifecycle then selector locks. Reverify the already downloaded files before use. The guarded download above does not relax the inactive-worker gate for installation or switching. Retain the 128 GiB reserve plus 1 GiB margin. Deletion is operator-only; never target the runtime, receipts or workspace.
3. [Prepare](../../scripts/ajax_prepare.py) the independent runtime as GPU-hidden UID 1000 with pinned sources and wheel hashes. Require independent read-back, a root-controlled immutable tree, private workspace, and publisher admin bootstrap via stdin. No password in logs, source, shell arguments or reports. Do not use the workstation for real model work.
4. [Supervise](../../localllm/hive/ajax_supervisor.py) only through stock Hive ancestry. A bounded installation test needs an independently reviewed, boot-bound permit and a fresh RUN; neither is normal authorization. Treat any interrupted, partial or expired attempt as a hold. An unhealthy stack cannot use the healthy-owner switch. Review a separate recovery path before any new cutover.
5. After login explicitly register the private model endpoint through `/api/model-endpoints` and verify the exact model in the authenticated catalog. Require a real LAN stream, ordered images, context and GPU evidence, successful calls to **both** routers, and a real Agent tool round trip. Verify browser, search and memory separately. Inspect OSN, Docker, process identities, listeners, RAM, VRAM and temperatures. Do not promote on liveness alone.

## Earlier staging and maintenance attempt

- Isolated regression: 810 Python passes, six skips, five worker-only modules excluded, eight shell suites passed. A separate packaged fixture against stock `32c68dc` passed 114 tests. The artifact was reproduced byte for byte; an unknown dispatcher and output overwrite were rejected.
- In a private network namespace the real app accepted a fresh synthetic admin login, rejected anonymous model access and setup, and streamed a turn through the actual gateway. **Synthetic** model and router replies drove a genuine workspace write and a follow-up carrying its tool result. The browser opened, read and closed a local HTML page. No public browsing, model inference or real router decision was exercised. The test did not provision SearXNG or ChromaDB; vector memory and tool indexing were degraded.
- On the worker the staged console showed [29] under both `--storage` and `--details`. The normal live menu did not change. Before maintenance, fresh ownership, inactivity, fault and placement checks and the full Qwen4 rollback preflight passed. A single stock stop was requested around 13:59:28 UTC. Positive completion was not received. The old process tree, listener and GPU work drained, but the stop and current-miner markers were initially still present. No marker was edited and no further miner command was sent.
- The OSN journal showed a miner start at 14:00:13 UTC; a different genuine stock RUN appeared around 14:00:14. This was not an Ajax launch. At 14:03:15 the new owner, original .74 approval, native 1,048,576 configuration and four serving slots were verified. Key-free LAN text SSE and ordered two-image vision passed at 14:03:26–27. At 14:03:48 the same new owner had four idle slots, empty Docker and active admission. Preserve this service. These checks are not permission for another stop.
