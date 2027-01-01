"""Public Ajax GGUF release and Jeff v1.3 (not the incompatible latest Jeff)."""
from pathlib import Path

PROFILE = 'ajax-9b-q8-odysseus'
CTX = 262144
LAN = ('192.168.1.69', 8080)
UI = (LAN[0], 7011)
BACKEND = ('127.0.0.1', 18080)
ROUTER = ('127.0.0.1', 8765)
ROOT = Path('/var/lib/localllm-ajax')
DATA = Path('/home/user/.local/share/localllm-ajax')
APPROVAL = ROOT / 'normal-hive.json'
PENDING = Path('/run/hostllm-ajax.pending')
STATE = Path('/run/localllm-ajax')
COMMISSION = Path('/run/hostllm-ajax.commission')
SPENT = STATE / 'commissioned-run'
GGUF = '9b5d7f1e836ebf8c3d1061264aedfb482ced73ed'
JEFF = '3cf045d8a52dc3ac2c6d0c842071235984d5fdf5'
PINS = {
    'ajax-adapter-f32.gguf': (346260896, '9829109f27c7cd01a9ab11e3e9a1a4d8ed1b000d776d373aad05aec43428184f'),
    'ajax-base-Q8_0.gguf': (9786068640, 'b3fea3baa3442cb3480754d34107311e7f7649445f8628d25a8ea4db319bafe9'),
    'mmproj-ajax-f16.gguf': (918165440, 'c8cdf77cfff9640da21570a7cd9a520eba6385d38f4fd825a3b1a9c6dde16ec9'),
    'router/ajax-router/adapter_config.json': (1329, 'b5d6026566d74c17e454ac200e6fcdda0e0927ee2567552ab57bdec15d41f567'),
    'router/ajax-router/adapter_model.safetensors': (40937456, '693dbeadcf6b829ba03aebcd9739772ea5331c4ca8f1448597825062afc307eb'),
    'router/ajax-router/decision_config.json': (24727, '247400f1875765602f69b354a3a6f435bfa73ae3ac44a7e07ee04327cadfe4ba'),
    'router/ajax-router/readout.safetensors': (522320, 'd599904e8d5db6ae1029ee6520c369e1f36b67b2cdc9ba89d5490a68a617f566'),
    'router/ajax-think-router/adapter_config.json': (1329, '298c864f8a7a8529d3dc3c91aeab1286ca3b58ad2f1f792f7b103338f98b3a47'),
    'router/ajax-think-router/adapter_model.safetensors': (40937456, 'bf97c6089c38a16f1971a7c479196175953e1034ec288d36bd19f9938add4fe0'),
    'router/ajax-think-router/decision_config.json': (24713, 'a0407a9ab9574b313bc0d920876ac976800e03c9f74df6181ac36c66033629bb'),
    'router/ajax-think-router/readout.safetensors': (522320, '42678d7b657c4b0d4f207377d08fe030483092c1fbf0ce4c787c91f8192fa702'),
    'base/chat_template.jinja': (7755, '273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80'),
    'base/config.json': (2692, 'e430598ca8aa6228b9856573dcc0425d0710acad4a19a937da52cde724b34f25'),
    'base/decision_config.json': (6620, '109c95dae0ae97466caced45e6c6387770dc1ad80d61ba9ae061be8158bcb045'),
    'base/model.safetensors': (1706027688, 'd324dd6c9bb61b30af65564135b33f6892c30a9b2bd22667b2e09b9c8118cf77'),
    'base/processor_config.json': (1218, 'abb488b9a03a53407dc9c8e43c0a2caec9142e5fc7a1203807fdf54b2149cc8f'),
    'base/readout.safetensors': (522320, 'b504d7a83a6b72837e6ad99e7da12eab28e5a54f9f637e8c4c8c8997c800c74a'),
    'base/tokenizer.json': (19989492, '6f32ce20dc35f57a7f9ad1eac03525bd7d30f9df8cea6507e958279cc3657706'),
    'base/tokenizer_config.json': (1166, '5f7aa0d810000c4a0940b35c8f16e56c3439260fccc13a321826ebc3ccf2501f'),
}


def url(name):
    if name.startswith('base/'):
        return f'https://huggingface.co/mstrasser/jeff-base/resolve/{JEFF}/{name[5:]}'
    return f'https://huggingface.co/pewdsiepie/Ajax-9B-GGUF/resolve/{GGUF}/{name}'
