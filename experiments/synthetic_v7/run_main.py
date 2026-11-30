"""Run the prepared main path in a separate process, preserving stage boundaries."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv)>1 else 'smoke_main'
    if mode not in {'main','smoke_main'}:
        raise ValueError(mode)
    if mode == 'main':
        status = json.loads((ROOT/'latest_preflight.json').read_text(encoding='utf-8'))
        if not status.get('all_checked_fits_converged'):
            raise RuntimeError('Finish the convergence preflight before starting main.')
        lock = json.loads((ROOT/'protocol_main.json').read_text(encoding='utf-8'))
        if lock.get('status') != 'frozen_ready':
            raise RuntimeError('Main protocol is provisional: resolve the recorded numerical convergence issue first.')
        for name, expected in lock['source_hashes'].items():
            if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != expected:
                raise RuntimeError(f'Frozen source changed: {name}. Record a new protocol before main.')
    env=os.environ.copy()
    env['QK_STUDY_MODE']='validation' if mode=='main' else 'smoke'
    env['QK_OUTPUT_ROOT']=str(ROOT/('main_runs' if mode=='main' else 'smoke_main_runs'))
    env['QK_N_JOBS']='6' if mode=='main' else '2'
    env['PYTHONUTF8']='1'
    subprocess.run([sys.executable,'-X','utf8',str(ROOT/'main_v7.py')],env=env,check=True)
