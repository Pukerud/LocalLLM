"""Emit the pinned GSQ-RCO chat template with the Llama Chat Off switch mapped to HY4."""
import hashlib
import os
import sys

from localllm.hive.llama_files import checked_file, need
from localllm.models.hy41 import assets as A

# This model reads reasoning_effort, not the enable_thinking flag sent by the UI.
# Don't override explicit HY4 effort, tool fallback or the original High default.
PREFIX = b"""{%- if reasoning_effort is not defined and enable_thinking is defined and not enable_thinking %}
    {%- set reasoning_effort = 'no_think' %}
{%- endif %}
"""
SOURCE_SHA256 = '11b12531403da5726b7e1f6003f479043b05999e6746d39af949cbcdfd715c35'
SHA256 = '61fc74543432c190f570cbcdbc09079893ba7022ca7a52f8a851f351725636a3'


def derive(header):
    # Bounded extraction from this one pinned GGUF, not a general metadata parser.
    key = b'tokenizer.chat_template'
    marker = len(key).to_bytes(8, 'little') + key + (8).to_bytes(4, 'little')  # GGUF_TYPE_STRING
    need(header.startswith(b'GGUF') and header.count(marker) == 1, 'Expected one HY4 chat template')
    offset = header.index(marker) + len(marker)
    size = int.from_bytes(header[offset:offset + 8], 'little')
    source = header[offset + 8:offset + 8 + size]
    need(len(source) == size and hashlib.sha256(source).hexdigest() == SOURCE_SHA256, 'HY4 template changed')
    result = PREFIX + source
    need(hashlib.sha256(result).hexdigest() == SHA256, 'HY4 Off mapping changed')
    return result


if __name__ == '__main__':
    need(os.geteuid() == 1000 and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Use UID1000 with GPUs hidden')
    shard = A.WEIGHTS / A.FIRST
    need(checked_file(shard, 1000, private=True).st_size == A.PINS[A.FIRST][0], 'Wrong GSQ-RCO derivative')
    with shard.open('rb') as f:
        sys.stdout.buffer.write(derive(f.read(8 << 20)))
