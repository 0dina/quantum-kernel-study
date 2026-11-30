"""Run the archived synthetic workflow explicitly, never by import."""
import argparse
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['smoke', 'main'])
    a = parser.parse_args()
    folder = ROOT / 'experiments' / 'synthetic_v7'
    target = folder / 'prior_input_sha256.npy'
    expected = json.loads((ROOT / 'provenance' / 'packaging.json').read_text())['original_synthetic_hash_index_sha256']
    if not target.exists():
        with gzip.open(folder / 'prior_input_sha256.npy.gz', 'rb') as src, target.open('wb') as dst:
            shutil.copyfileobj(src, dst)
    assert hashlib.sha256(target.read_bytes()).hexdigest() == expected
    subprocess.run([sys.executable, str(folder / 'run_main.py'), 'main' if a.mode == 'main' else 'smoke_main'], env=dict(os.environ, MPLBACKEND='Agg', PYTHONUTF8='1'), check=True)


if __name__ == '__main__':
    main()
