#!/usr/bin/env python3
"""Check the candidate's observed GGUF header/tokenizer with a scripted CPU frontend, not inference."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

from qwen4_heretic_client import CAPACITY_TARGETS, Client, msgs, retrieval_fixture
from localllm.qwen4 import qwen4_heretic_profile as P


def main():
    if os.geteuid() != 1000 or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise SystemExit('Use UID1000 with GPUs hidden')
    import sys
    sys.path[:0] = [str(P.SOURCE), str(P.SOURCE/'tools')]
    from gguf_reader import GGUFFile
    from qwen4_split_gguf import merged_splits
    from serve.frontend import ChatTemplate, openai_to_messages
    from serve.server import Service, serve
    from serve.test_qwen4_template import _ScriptedEngine
    from strata_tokenizer import Tokenizer, extract

    os.umask(0o077)
    with tempfile.TemporaryDirectory(prefix='qwen4-header-cpu-') as tmp:
        model = P.F.FOLDER/P.F.MODEL
        # Bound the input and use this scratch header only. A hash of a header does not verify the weights.
        with (model if model.is_file() else model.with_suffix('.gguf.partial')).open('rb') as f:
            raw = f.read(16*1024**2)
        header = Path(tmp)/'metadata-only.gguf'
        header.write_bytes(raw)
        gguf = GGUFFile(header)
        m = gguf.metadata
        q = 'qwen4exp.'
        assert [m[k] for k in ('general.architecture', 'general.file_type', q+'block_count', q+'embedding_length',
                              q+'context_length', q+'expert_count', q+'expert_used_count', 'tokenizer.ggml.pre')] == [
                              'qwen4exp', 7, 40, 2048, P.CONTEXT, 256, 8, 'qwen4']
        table, = [t for t in gguf.tensors if t.name == 'per_layer_token_embd.weight']
        experts = [t for t in gguf.tensors if '_exps.weight' in t.name]
        assert len(experts) == 120 and all(t.type_name == 'Q8_0' and t.shape[-1] == 256 for t in experts)
        assert table.type_name == 'Q8_0' and table.shape == [128, 160003584]
        splits = merged_splits(m)
        assert sum(t.name in splits for t in gguf.tensors) == 140

        cfg = extract(header, tmp)
        template_file = Path(tmp)/'tokenizer/chat_template.jinja'
        template = ChatTemplate(template_file)
        t = Tokenizer.from_gguf(header)
        assert cfg['ignore_merges'] is True and t.ignore_merges
        sample = 'words: a café, 蓝色, 🪴 012345\n'
        assert t.decode(t.encode(sample)) == sample
        e = _ScriptedEngine(t, ['63'])
        e.max_context = P.CONTEXT
        s = Service(e, t, template, model_name=P.PROFILE)
        h = serve(s, port=0)
        c = Client('127.0.0.1', h.server_address[1], 1)
        try:
            r = c.stream(msgs('Reply only with the result of 7 x 9.'), 32)
            assert r['content'] == '63' and r['finish'] == 'stop'
            counts = []
            for target in CAPACITY_TARGETS:
                messages, _, counted = retrieval_fixture(c, target, 'cpu-header-normalization-fixture-v1')
                msgs_oa, tools, kw = openai_to_messages({'messages': messages, 'reasoning_effort': 'off'})
                n = len(s.encode_prompt(msgs_oa, tools, kw, store=False))
                if n != counted or abs(n-target) > 64:
                    raise ValueError(f'Count-only fixture differs after normalization: {target}, {counted}, {n}')
                counts.append([target, n])
                print(f'CPU normalized target/actual: {target}/{n}', flush=True)
            print(json.dumps({'header_only_not_weight_verification': True, 'gpu_used': False,
                              'vocab': cfg['vocab_size'], 'native_context_metadata': P.CONTEXT,
                              'q8_engram_bytes': table.expected_bytes(), 'q8_expert_tensors': len(experts),
                              'raw_template_sha256': hashlib.sha256(template_file.read_bytes()).hexdigest(),
                              'text_sse_scripted_only': True, 'normalized_counts': counts}), flush=True)
        finally:
            h.shutdown()
            h.server_close()


if __name__ == '__main__':
    main()
