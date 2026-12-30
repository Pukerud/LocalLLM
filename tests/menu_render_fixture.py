"""Pure display fixture; no subprocess, GPU query, API or real state."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from localllm.hive import hostllm_menu as M

def fixture_inventory(numbers):
    result = {}
    for model in M.library.catalog():
        present = tuple((asset, (1, i, asset.length, 0, 0, 1000, 0o100600))
                        for i, asset in enumerate(model.assets)) if model.number in numbers else ()
        missing = () if present else tuple((asset, None) for asset in model.assets)
        result[model.key] = M.library.Inventory(model, present, missing, (), ())
    return result


DATA = {'inventory': fixture_inventory({12, 18, 24, 25, 26, 27, 28}), 'free': 221 * M.library.GIB,
        'active': 'strata', 'api_state': 'API LIVE', 'running': 'Unsloth .66 / 512K YaRN2 / UI64K',
        'selected': M.NATIVE66, 'docker': 'clear', 'admission': 'active',
        'compute': '1 process (strata)', 'gpus': [(0, 23748, 24576), (1, 8480, 24576), (2, 22002, 24576), (3, 22950, 24576)],
        'native66_authorized': True, 'qwen4_case': None}

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview', action='store_true', help='Color example for the README')
    if parser.parse_args().preview:
        example = dict(DATA, api={'connections': 0, 'requests': (0, 0)}, inventory=fixture_inventory({24, 25, 28}),
                       qwen4_case='quad-4-cuda74-overlap', hy41_strata=True)
        print(M.render_menu(example, width=88, color=True))
    else:
        print(M.render_menu(DATA, width=80, color=False, unicode=False))
