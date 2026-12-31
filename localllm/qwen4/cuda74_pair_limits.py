"""Same four-card policy for both .74 source builds. No controls or retries."""
import json
import os

from localllm.core.engine_safety import SafetyError


def check(available, rows, *, pre_spawn, report=print):
    disk = os.statvfs('/home/user')
    free = disk.f_bavail*disk.f_frsize
    record = dict(ram_mib=available, gpu_free_mib_and_c=rows, disk_bytes=free, startup=pre_spawn)
    bad, warnings = [], []
    if (type(available) is not int or type(pre_spawn) is not bool or len(rows)!=4 or
            any(len(r)!=2 or not all(type(v) is int for v in r) for r in rows)):
        bad.append('invalid telemetry')
    else:
        if available < (112*1024 if pre_spawn else 12288):
            bad.append('ram')
        elif available < 24576:
            warnings.append('ram')
        if not all((23700 if pre_spawn else 768) <= mem <= 24576 for mem,temp in rows):
            bad.append('vram')
        elif min(mem for mem,temp in rows) < 4096:
            warnings.append('vram')
        if not all(0 < temp < (79 if pre_spawn else 80) for mem,temp in rows):
            bad.append('temperature')
        elif any(temp == 79 for mem,temp in rows):
            warnings.append('temperature')
    if free < 128 << 30:
        bad.append('disk')
    record.update(stop=bad, warnings=warnings)
    if bad or warnings:
        report(('RESOURCE_STOP ' if bad else 'RESOURCE_WARNING ')+json.dumps(record, separators=(',',':')))
        if bad:
            raise SafetyError('Qwen4 .74 pair: '+', '.join(bad))
    return record
