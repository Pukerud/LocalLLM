"""Offline HY4.1 stop-policy prototype. Neither a launcher nor a release recipe."""
from pathlib import Path

import candidate as c
from candidate import recipe as base_recipe

EOS, EOT = 120025, 120008
ENDS = frozenset((EOS, EOT))
OPTION = ('--stop-ids', f'{EOS},{EOT}')


def proposal():
    """The native option replaces the metadata list, so include the original EOS."""
    c.offline()
    plan = base_recipe(32)
    args = plan['native_args']
    c.require(args[0] == '--serve' and args[-1] == '--localllm-gsq-dual' and
              not any(a.startswith(('--stop-ids', '--ignore-eos')) for a in args), 'unexpected HY4 argument set')
    return dict(plan, native_args=[*args, *OPTION])


def align(service):
    """Call immediately after frontend.assemble(), before any request or listener."""
    c.offline()
    from serve import hy4_kind
    engine, tk = service.engine, service.tok
    # Only fixture argv: the HTTP harness deliberately strips all absolute model paths.
    args = [Path(a).name if a.startswith('/') else a for a in proposal()['native_args']]
    c.require(service.hy4 and engine.gsq_dual and engine.proc.args == [engine.spawn[0], *args] and
              engine.spawn[1] == args[1:], 'wrong native stop option')
    c.require(tk.special_ids['eos'] == tk.special_ids['tokenizer.ggml.eos_token_id'] == EOS and
              all(tk.token_types[i] == 3 for i in ENDS) and tk.tokens[EOS] == '<｜hy_end:opensource｜>' and
              tk.tokens[EOT] == '<｜hy_EOT｜>' and
              hy4_kind.END_IDS == hy4_kind.end_ids(tk) == service.stop_ids == ENDS,
              'unexpected HY4 end controls')
    # Never change which tokens the service accepts, nor rewrite a returned finish.
    engine._model_eos_ids = set(ENDS)
    c.require(engine.batch_eos_ids == ENDS, 'parallel drain disagrees')
    return service
