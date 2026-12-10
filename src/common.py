import csv
import hashlib
import json
import os
import platform
import shutil
import ctypes
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCAL = Path(os.environ.get('HEFSS_HOME', str(ROOT.parent / (ROOT.name + '-local')))).resolve()
OUTPUT = Path(os.environ.get('HEFSS_OUTPUT_DIR', str(LOCAL / 'outputs'))).resolve()
NATIVE_DIR = LOCAL / 'native'
TOOLS = LOCAL / 'tools'
SOURCES = LOCAL / 'sources'
_DLL_HANDLES = [os.add_dll_directory(str(p)) for p in
    (NATIVE_DIR, TOOLS/'openssl/Library/bin', TOOLS/'openmp/Library/bin', TOOLS/'gmp/Library/bin')
    if os.name == 'nt' and p.is_dir()]

def source_name(path):
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if ROOT in path.parents else 'native/' + path.name

CONFIG = json.loads((ROOT / 'configs/experiment.json').read_text(encoding='utf-8'))
if CONFIG['integer_bits']!=32 or CONFIG['fractional_bits']!=12:
    raise ValueError('本最小工程的原生接口固定为 k=32、f=12，不能只改配置来宣称其他位宽结果。')

def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')

def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def atomic_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    write_json(temporary, data)
    os.replace(temporary, path)


def experiment_sources(include_sci_source=False):
    """Freeze all maintained implementation/build/test inputs and real DLLs."""
    paths = []
    for folder in ('src', 'scripts', 'tests', 'configs'):
        paths += [p for p in (ROOT/folder).rglob('*') if p.is_file()
                  and '__pycache__' not in p.parts
                  and (p.suffix in ('.py','.ps1','.rs','.cpp','.h','.toml','.lock','.json','.npy')
                       or p.name == 'CMakeLists.txt')]
    paths += list(ROOT.glob('requirements*.txt')) + [ROOT/'pytest.ini',ROOT/'run.ps1']
    paths += list(NATIVE_DIR.glob('*.dll'))
    return sorted(set(paths), key=lambda p: source_name(p).casefold())


def snapshot_sources(out, paths):
    for path in paths:
        destination = Path(out) / 'source_snapshot' / source_name(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)


def pin_pair(pair):
    import psutil
    allowed = psutil.Process().cpu_affinity()
    if len(allowed) < 3:
        raise RuntimeError('受控复测需要至少3个允许的逻辑CPU')
    assignments = [allowed[0], allowed[2]]
    for process, cpu in zip(pair.processes, assignments):
        psutil.Process(process.pid).cpu_affinity([cpu])
    if hasattr(pair, 'dealer_process'):
        cpu = allowed[4] if len(allowed) > 4 else allowed[1]
        psutil.Process(pair.dealer_process.pid).cpu_affinity([cpu])
    return {'C': assignments[0], 'S': assignments[1]}

def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

def fingerprint(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

def environment():
    import importlib.metadata as md
    from cryptography.hazmat.backends.openssl.backend import backend
    return {'记录时间': now(), 'python': sys.version, 'executable': sys.executable,
            'platform': platform.platform(), 'machine': platform.machine(),
            'processor': platform.processor(), 'logical_cpu_count': os.cpu_count(),
            'endpoint_threads': CONFIG['endpoint_threads'], 'config': CONFIG,
            'packages': {m: md.version(m) for m in ['pqcrypto','cryptography','numpy','tenseal','psutil','mpmath']},
            'openssl': backend.openssl_version_text(),
            'project': 'he-fss-boundary', 'native_directory': str(NATIVE_DIR)}
