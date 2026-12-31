"""Read-only Qwen4 .74/.99 measurements. No launch, authorization or retry logic."""
import json
import os

from localllm.core.engine_safety import SafetyError


def runtime(ram_mib, free_mib, temp_c, *, report, disk_bytes=None):
    """Evaluate one sample, not a second reading taken after a refusal.

    During inference the hard limits are the normal Qwen4 service limits.
    The larger benchmark margins describe the run, not permission to run it.
    """
    if (not all(type(row) is list and len(row) == 4 for row in (free_mib, temp_c)) or
            not all(type(n) is int for n in (ram_mib, *free_mib, *temp_c)) or
            (disk_bytes is not None and type(disk_bytes) is not int)):
        report('RESOURCE_STOP invalid four-GPU telemetry')
        raise SafetyError('Invalid Qwen4 resource sample')

    stop, warnings = [], []
    if ram_mib < 12288:
        stop.append('ram')
    elif ram_mib < 24576:
        warnings.append('ram')
    if min(free_mib) < 768 or max(free_mib) > 24576:
        stop.append('vram')
    elif min(free_mib) < 4096:
        warnings.append('vram')
    if min(temp_c) <= 0 or max(temp_c) >= 80:
        stop.append('temperature')
    elif max(temp_c) >= 79:
        warnings.append('temperature')
    if disk_bytes is not None and disk_bytes < 128 << 30:
        stop.append('disk')

    sample = dict(ram_mib=ram_mib, vram_free_mib=free_mib, temp_c=temp_c,
                  disk_bytes=disk_bytes, warnings=warnings, stop=stop)
    if stop or warnings:
        detail = json.dumps(sample, separators=(',', ':'))
        report(('RESOURCE_STOP ' if stop else 'RESOURCE_WARNING ') + detail)
        if stop:
            raise SafetyError('Qwen4 runtime limits: ' + detail)
    return sample


def benchmark_sample(report):
    """Caller independently verifies the live owner, hardware, clients and admission."""
    from localllm.qwen4 import qualify_qwen4_heretic as Q

    reading = Q.resource_snapshot()
    disk = os.statvfs('/home/user')
    return runtime(reading['ram_available_mib'], reading['gpu_free_mib'], reading['temp_c'],
                   disk_bytes=disk.f_bavail * disk.f_frsize, report=report)
