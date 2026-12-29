"""Assemble the commissioning service from a sealed tokenizer and pre-owned engine.

An importable factory, not a CLI. No bind, process creation, configuration file,
startup recovery, background monitor or network access. The stock desktop main
and server.serve() are not used in commissioning.
"""
import json
from pathlib import Path

from candidate import CTX, MODEL, SLOTS, manifest, require
from bundle import TOKENS


def assemble(engine, terminal, directory, pictures, *, chunk=32):
    """Called after external verification. The caller supplies the private DSI1 directory."""
    from serve import server
    from serve.frontend import ChatTemplate
    import strata_tokenizer as st

    require(Path(server.__file__).resolve() == terminal / 'serve/server.py' and
            Path(st.__file__).resolve() == terminal / 'tools/strata_tokenizer.py' and
            directory.resolve() == directory and manifest(directory) == TOKENS, 'wrong frontend or tokenizer')
    require(engine.gsq_dual and engine.hy4_engine and engine.alive() and engine.slot_read and
            engine.batch == SLOTS and engine.max_context == CTX and engine.info.get('version') == '0.1.97' and
            chunk in (32, 64, 128) and engine.info.get('gsq_chunk') == chunk and
            all(engine.info.get(k) == v for k, v in dict(hy41_interleaved=1, batch_slots=2, slot_read=1,
                                                        batch_groups=1, expert_slots=20992, gsq_prime=1).items()),
            'native startup incomplete')
    pics = pictures.lstat()
    require(pictures.resolve() == pictures and pictures.is_dir() and pics.st_uid == 1000 and
            not pics.st_mode & 0o077 and not any(pictures.iterdir()), 'unsafe image scratch')
    cfg = json.loads((directory / 'tokenizer.json').read_bytes())
    vocab = json.loads((directory / 'vocab.json').read_bytes())
    tokens = [s for s, i in sorted(vocab.items(), key=lambda pair: pair[1])]
    merges = (directory / 'merges.txt').read_text(encoding='utf-8').split('\n')
    types = json.loads((directory / 'token_type.json').read_bytes())
    tk = st.Tokenizer(tokens, merges, types, cfg['pre'], cfg['special_ids'])
    tpl = ChatTemplate(directory / 'chat_template.jinja')
    svc = server.Service(engine, tk, tpl, model_name=MODEL, vision=server.Hy4FlashPictures(tmp_dir=pictures),
                         sampling_defaults={'temperature': .9, 'top_p': 1, 'min_p': 0}, fit_max_tokens=True)
    svc.model_arch = 'hy4-flash'
    svc.set_family('hy4-flash')
    svc.requested_slots = 2
    svc.offline = True
    svc.eager_reload = False
    svc.backend = 'cuda'
    svc.host_names = server.host_names_for('127.0.0.1')
    require(svc.loaded() and svc.has_vision() and svc.vision.max_span == 4096 and
            not svc.idle_warmup_enabled and not svc.api_monitor and svc.mcp is None and
            not svc.allowed_hosts and not svc.trusted_origins and not svc.cors_origins and not svc.api_key,
            'unsafe GSQ service settings')
    return svc
