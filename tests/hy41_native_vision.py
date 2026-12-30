"""Offline paired image path check. No prompts or replies from a live test.

python3.10 -B tests/hy41_native_vision.py TUNED_BUILD NATIVE_BUILD DEPS SPARSE_HEADER
The inputs are private development builds, not installed worker paths. DSI1
parity does not imply identical GPU logits or a correct model prediction.
"""
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import os
from pathlib import Path
import struct
import subprocess as sp
import sys
import tempfile

from hy41_strata_quality import label
from candidate import manifest, offline, require, sha
from dependencies import DEP_PIN, inventory
import host_review
import native_review


PICTURES = '752fb49c16c6c2eba0bdd4a3b6f5b84eb1ffa906e209d7f8ed54601f6695cff0'
OBJECTS = {'vision_cpu.cpp.o': 'a06187fd4c7e30ba3a54d8a34ccc59c8c3318e135be8ce5f9fbeef72e1c9b5f2',
           'vision_gguf.cu.o': 'ab2610849f7428b94254dec8bcce058e3b69bf1e7ed5df22c863fb48488a2ec4',
           'sampler.cpp.o': 'e2148b8d3374c91f4ea89842abd63ce2fece9e0ed91ba55a96e0ecaa29f81e63'}


def writer(base, package, work, cpu):
    lib = base / 'clean/build/libstrata_hy4_flash.a'
    members = sp.check_output(['ar', 't', lib], timeout=10).decode().splitlines()
    for name, pin in OBJECTS.items():
        require(members.count(name) == 1, 'ambiguous object')
        obj = sp.check_output(['ar', 'p', lib, name], timeout=10)
        require(hashlib.sha256(obj).hexdigest() == pin, 'changed projection, upload or reference sampler')
        if name == 'vision_cpu.cpp.o':
            cpu.write_bytes(obj)
    path = package / 'terminal/serve/hy4_flash_pictures.py'
    require(sha(path) == PICTURES, 'unexpected preprocessing')
    spec = importlib.util.spec_from_file_location('fixture_pictures', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    pictures = module.Hy4FlashPictures(work)
    pictures.max_span = 4096
    return pictures


def render(pictures, work, png):
    span = [120120] * 150
    ids, name = pictures.build([11, 120120, 12], [png])
    path = Path(name)
    require(path.parent == work and not path.is_symlink(), 'unexpected fixture path')
    data = path.read_bytes()
    path.unlink()
    require(ids == [11, *span, 12] and len(data) == 24 + 448*320*3 and
            struct.unpack('<4siqii', data[:24]) == (b'DSI1', 1, 1, 448, 320), 'bad image geometry')
    return data[24:]


def project(work, builds, metadata, pair):
    """Same two generated labels. Serial reference vs concurrent candidate; synthetic tensors only."""
    require(metadata.stat().st_size == 784523840 and metadata.stat().st_blocks <= 64 and
            sha(metadata) == 'aca41af3e6641f61809b91862c70ef015df95a117a4bb229fe95335f52ae2974',
            'only the sparse directory fixture is permitted')
    with (work / 'synthetic.gguf').open('xb') as f, metadata.open('rb') as src:
        f.write(src.read(32768))
        f.truncate(784523840)
    for name, data in zip(('first.rgb', 'second.rgb'), pair, strict=True):
        (work / name).write_bytes(data)
    fixture = Path(__file__).with_name('hy41_strata_projector.cpp').resolve()
    outputs = []
    for i, build in enumerate(builds):
        include = build / 'clean/tree/engine/include'
        require(sha(include / 'strata/hy4flash_gguf/vision.hpp') ==
                '88353b90f29347f91bc46c632d7b6a7418448cec257c1dafd8d6b7684c31c340' and
                sha(include / 'strata/artifact/gguf_reader.hpp') ==
                '69dbd80ac0f695a9cdfd3b1f3b69e91f29c19e4a9f9cf704e31d4639e968f62c', 'wrong fixture headers')
        exe = work / f'project{i}'
        flags = ['-DGSQ_SERIAL'] if i == 0 else []
        sp.run([os.environ['CXX'], '-std=c++20', '-O3', '-pthread', '-DASYNC_GSQ', '-DGSQ_LABEL_RGB',
                *flags, '-I', include, fixture, f'cpu{i}.o', '-o', exe], cwd=work, check=True, timeout=60)
        outputs.append(sp.check_output([exe], cwd=work, stderr=sp.PIPE, timeout=120))
    require(outputs[0] == outputs[1] and len(outputs[0]) == 2*150*3072*4, 'paired projections differ')
    print('LABEL_PROJECTOR_OK', len(outputs[0])//4, 'serial vs paired, exact CPU objects, synthetic weights')


def run(tuned, native, deps, metadata):
    offline()
    require(inventory(manifest(deps)) == DEP_PIN, 'wrong fixture wheels')
    sys.path.insert(0, str(deps))
    from PIL import Image, ImageOps
    require(Path(Image.__file__).resolve().is_relative_to(deps), 'not the sealed Pillow')
    old, new = tuned / 'reviewed', native / 'offline'
    host_review.inventory(host_review.PIN, old, offline_copy=True)
    native_review.inventory(native_review.PIN, new, offline_copy=True)
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(4) as pool:
        work = Path(tmp)
        writers = [writer(tuned, old, work, work / 'cpu0.o'), writer(native, new, work, work / 'cpu1.o')]
        # Both ranges, repeated characters, all digits in every non-leading
        # position, both ends of each range. Never infer the trial codes.
        offsets = sorted({0, 29999, *(i*10000 + j*1111 for i in range(3) for j in range(10)),
                          *(i*10**j for i in range(1, 10) for j in range(4))})
        seen = set()
        for offset in offsets:
            labels = [label(str(start + offset), bool(i)) for i, start in enumerate((10000, 60000))]
            inputs = [base64.b64decode(x.split(',')[1], validate=True) for x in labels]
            jobs = [pool.submit(render, p, work, png) for p in writers for png in inputs]
            a, b, c, d = [job.result(timeout=5) for job in jobs]
            require(a == c and b == d and a != b, 'preprocessing changed or peers aliased')
            for i, pixels in enumerate((a, b)):
                image = Image.frombytes('RGB', (448, 320), pixels)
                require(image.getpixel((224, 115)) == ((5, 147, 34), (240, 8, 18))[i], 'wrong shape color')
                crop = image.crop((0, 220, 448, 320))
                x0, y0, x1, y1 = ImageOps.invert(crop).getbbox()
                require(0 < x0 < x1 < 448 and 0 < y0 < y1 < 100, 'clipped or absent digits')
                seen.add(hashlib.sha256(crop.tobytes()).digest())
        require(not list(work.glob('*.dsi')) and len(seen) == len(offsets)*2, 'stale or duplicated digit pixels')
        project(work, (tuned, native), metadata, (a, b))
    print('PAIRED_PIXELS_OK', len(seen), 'distinct number crops; matched DSI1, vision and sampler objects; no inference')


if __name__ == '__main__':
    run(*(Path(arg).resolve(strict=True) for arg in sys.argv[1:]))
