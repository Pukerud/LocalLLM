"""Pure display fixture; no subprocess, GPU query, API or real state."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from localllm.hive import hostllm_menu as M

DATA = {'active': 'strata', 'api_state': 'API LIVE', 'running': 'Unsloth .66 / 512K YaRN2 / UI64K',
        'selected': M.NATIVE66, 'docker': 'clear', 'admission': 'active',
        'compute': '1 process (strata)', 'gpus': [(0, 23748, 24576), (1, 8480, 24576), (2, 22002, 24576), (3, 22950, 24576)],
        'native66_authorized': True, 'qwen4_case': None}
if __name__ == '__main__':
    print(M.render_menu(DATA, width=80, color=False, unicode=False))
