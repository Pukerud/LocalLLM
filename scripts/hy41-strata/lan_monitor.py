"""Read-only Monitor/About adapter for the sealed four-card HY4.1 LAN service.

No desktop server lifecycle, request recorder, external tools or model controls.
Only the verified normal HTTP child imports the packaged telemetry module.
"""
import hashlib
import math
from pathlib import Path
import threading

from candidate import MODEL, CTX, recipe, require

APP = 'd48b487bd5962b0e3a75aecf7bb00cba8dc08b978dc62b3b65171d49421f9127'
ROUTED_MIB = sum(recipe()['expert_payload_mib'])


def app_js(server):
    """Adapt the exact packaged UI in memory. Never edit a sealed asset or enable management."""
    raw = Path(server.__file__).with_name('web').joinpath('app.js').read_bytes()
    require(hashlib.sha256(raw).hexdigest() == APP, 'unexpected Strata web client')
    text = raw.decode('utf-8')
    for old, new in (
        ('expertReady = true;', 'expertReady = false;'),
        ('async function loadMcp() {', 'async function loadMcp() { return renderMcp();'),
        ('async function loadConfig() {', 'async function loadConfig() { return;'),
        ('function modelButton(live) {', 'function modelButton(live) {\n'
         '  if (!metricsFailures && live) return setModelButton("Hive", "Model managed by HiveOS", true);'),
        ('["Anthropic base URL", base, true],', '["Parallel slots", "2 · one model across four GPUs"],'),
        ('$("state-badges").hidden = !live.queued;\n'
         '  $("state-badges").textContent = live.queued > 0 ? `${live.queued} queued` : "";',
         'const badges = (live.slots || []).map(s => `Slot ${s.slot}: ${s.state}` +\n'
         '    (s.state === "decoding" ? ` (${fmt(s.generated)} tokens)` : ""));\n'
         '  if (live.queued > 0) badges.push(`${fmt(live.queued)} queued`);\n'
         '  $("state-badges").hidden = !badges.length;\n'
         '  $("state-badges").textContent = badges.join(" · ");'),
    ):
        require(text.count(old) == 1, 'ambiguous Strata web client')
        text = text.replace(old, new)
    return text.encode('utf-8')


def numbers(row, keys):
    return {k: v for k in keys.split() if type(v := row.get(k)) in (int, float) and math.isfinite(v)}


def readings(svc, sampler, *, all_requests=False):
    """Build a positive list, not a copy of engine INFO, log records or credential metadata."""
    data = svc.metrics(all_requests=all_requests)
    info, live = data['engine'], data['live']
    require(info['model'] == MODEL and info['version'] == '0.1.97' and info['expert_slots'] == 20992 and
            info['max_context'] == CTX and live['parallel'] == 2 and not svc.api_monitor, 'wrong monitor source')
    engine = dict(model=MODEL, version='0.1.97', max_context=CTX, images=True, experts=20992, expert_slots=20992,
                  expert_cache_mib=ROUTED_MIB, kv='q4_0', kv_resident=65536, spec='off',
                  **numbers(info, 'gen gsq_chunk'))
    states = ('idle', 'reading', 'generating', 'unloaded')
    view = numbers(live, 'queued prompt_tokens prompt_read prompt_total generated max_tokens elapsed_s tok_s '
                         'tok_s_mean prefill_tok_s_mean reused parallel running outside_slots waiting admitting')
    view['state'] = live['state'] if live['state'] in states else 'unloaded'
    # The engine calls a writing slot 'decoding', but its overall status 'generating'.
    view['slots'] = [dict(state=s['state'], **numbers(s, 'slot held_tokens prompt_tokens prompt_read generated '
                                                     'elapsed_s tok_s')) for s in live['slots']
                     if s['state'] in ('idle', 'reading', 'decoding')]
    # The stock run average uses all emissions over summed per-request decode time.
    # That miscounts the first token and overlapping streams. Let the UI use the
    # most recent measured N-1 rate when idle, not a spurious aggregate rate.
    totals = numbers(data['totals'], 'since requests prompt_tokens reused output_tokens prompt_ms')
    rows = []
    for row in data['requests'][:500 if all_requests else 12]:
        item = numbers(row, 'time duration_s gen prompt_tokens reused output_tokens prompt_total prompt_read '
                            'engine_generated prompt_ms decode_ms')
        # A browser-local chart key; do not disclose native or client request identifiers.
        item['id'] = item.get('time')
        if row.get('finish') in ('stop', 'length', 'cancel', 'disconnect', 'timeout', 'error'):
            item['finish'] = row['finish']
        if item.get('engine_generated', 0) > 1 and item.get('decode_ms', 0) > 0:
            item['decode_tok_s'] = round((item['engine_generated'] - 1) * 1000 / item['decode_ms'], 1)
        rows.append(item)
    # The pinned Linux NVML reader emits device readings only. Keep host paths,
    # identifiers and any future extension fields outside the LAN response.
    sample = sampler.snapshot() if sampler else {'now': {}, 'static': {}, 'history': {}}
    now, static = sample['now'], sample['static']
    fields = 'util mem_used mem_total temp power power_limit pcie_gen pcie_gen_max pcie_width pcie_width_max pcie_rx_mb pcie_tx_mb'
    hw = numbers(now, 'cpu ram_used ram_total disk_read_mb disk_write_mb ' + ' '.join('gpu_' + k for k in fields.split()))
    hw['gpus'] = [numbers(g, 'index ' + fields) for g in now.get('gpus', [])]
    if now.get('gpu_pcie_bottleneck'):
        hw['gpu_pcie_bottleneck'] = numbers(now['gpu_pcie_bottleneck'], 'card gen gen_max width width_max')
    facts = numbers(static, 'gpu_count threads cores')
    for k in ('gpu_name', 'cpu_name'):
        if type(static.get(k)) is str:
            facts[k] = static[k][:200]
    if len(hw['gpus']) != 4:
        facts['gpu_note'] = 'Four-card readings unavailable'
    series = {k: [v if type(v) in (int, float) and math.isfinite(v) else None for v in values[-60:]]
              for k, values in sample['history'].items() if k in ('gpu_util', 'gpu_mem_used', 'gpu_temp', 'gpu_power',
                   'gpu_pcie_rx_mb', 'cpu', 'ram_used', 'disk_read_mb', 'tok_s', 'prefill_tok_s_mean')}
    return dict(engine=engine, live=view, totals=totals, requests=rows, requests_kept=data['requests_kept'],
                hardware=hw, hardware_static=facts, history=series, time=data['time'])


class Monitor:
    """One optional sampler per server, never one process/thread per browser poll."""
    def __init__(self):
        self.lock = threading.Lock()
        self.started = False
        self.sampler = None

    def read(self, svc, *, all_requests):
        with self.lock:
            if not self.started:
                self.started = True
                # Do not call Service.start_telemetry(): it changes engine.gpu_busy
                # and watchdog policy. An unavailable sensor must not break chat.
                try:
                    from serve.telemetry import Telemetry
                    self.sampler = Telemetry(gpu_indices=[0, 1, 2, 3], extra=lambda: {
                        'tok_s': svc._tok_s(), 'prefill_tok_s_mean': svc._prefill_tok_s_mean()})
                except (ImportError, OSError, RuntimeError):
                    pass
            sampler = self.sampler
        return readings(svc, sampler, all_requests=all_requests)

    def close(self):
        with self.lock:
            self.started = True
            if self.sampler is not None:
                self.sampler.close()
                self.sampler = None
