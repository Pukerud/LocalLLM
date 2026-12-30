"""Serving pins for the GSQ-RCO derivative. Intake/merge are separate, never automatic."""
import hashlib
import os
from pathlib import Path
import time

from localllm.core import engine_safety as safety
from localllm.hive import llama_files as files

REPOSITORY = 'ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF'
REVISION = 'd889a8ef40bc02a08db0719920607c095de81541'
ADAPTER = 'GCSA-AiLab/Hy4.1-Flash-Uncensored-LoRA'
ADAPTER_REVISION = '54cb8cf37b459fcd2f322463d8cc48e78dc74c08'
WEIGHTS = Path('/home/user/.local/share/localllm-hy41-gsq-20261229')
QUANT = 'Q3_K_S'
FIRST = 'Hy4.1-flash-GSQ-RCO-Q3_K_S-GCSA-F16.gguf'
ENGRAM = 'Hy4.1-flash-Engram-BF16.gguf'
VISION = 'mmproj-Hy4.1-flash-Q8_0.gguf'
# The stock backbone, source adapter and DFly are NOT runtime inputs.
PINS = {
    FIRST: (70848011200, '68417bea153634a0a72ab263adc0bd7eca0908f20c9bd49ebc281838b348bb50'),
    ENGRAM: (126721232160, '2062be9cf44f8295d9866d018d7be5da56154895097ddb2ff9807d0e75c3c6e6'),
    VISION: (784523840, 'b7b688b491010a5e28efe1caec5911851a6a2b707b655e852db141e82e08b01c'),
}


def verify(*, full, normal_strata=False):
    """Read large files as the model owner. Recheck rentals during the 198 GB pass."""
    files.need(os.getuid() == os.geteuid() == 1000 and os.environ.get('CUDA_VISIBLE_DEVICES') == '',
               'HY4 asset checks require GPU-hidden UID1000')
    files.check_assets(WEIGHTS, PINS, full=False)
    if not full:
        return

    gate = safety.docker_empty
    if normal_strata:
        from localllm.models.hy41.audio import audit_gate
        gate = audit_gate

    def identity(name):
        st = files.checked_file(WEIGHTS / name, 1000, private=True)
        files.need(st.st_size == PINS[name][0], 'HY4 file size changed')
        return st.st_dev, st.st_ino, st.st_mode, st.st_size, st.st_ctime_ns, st.st_mtime_ns

    original = {name: identity(name) for name in PINS}
    for name, (_, expected) in PINS.items():
        sha = hashlib.sha256()
        check_at = 0
        with (WEIGHTS / name).open('rb') as stream:
            opened = os.fstat(stream.fileno())
            files.need(original[name][:2] == (opened.st_dev, opened.st_ino), 'Changed HY4 input inode')
            while True:
                if time.monotonic() >= check_at:
                    gate()
                    check_at = time.monotonic() + 2
                data = stream.read(8 << 20)
                if not data:
                    break
                sha.update(data)
        files.need(sha.hexdigest() == expected, 'HY4 model pin failed: ' + name)
    gate()
    files.need(original == {name: identity(name) for name in PINS}, 'HY4 inputs changed during verification')
