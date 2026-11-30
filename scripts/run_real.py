"""Portable launcher. Creates new run folders; never overwrites archived results."""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['init', 'pilot', 'run', 'summarize'])
    p.add_argument('--run-dir', type=Path, default=ROOT / 'outputs' / 'real_v3_rerun')
    p.add_argument('--data-root', type=Path, default=ROOT / 'data' / 'real')
    p.add_argument('--workers', type=int, default=3)
    a = p.parse_args()
    dest, data = a.run_dir.resolve(), a.data_root.resolve()
    env = dict(os.environ, QK_REPO_ROOT=str(ROOT), QK_DATA_ROOT=str(data), PYTHONUTF8='1')
    def run(script, *args):
        subprocess.run([sys.executable, str(dest / script), *args], env=env, check=True)
    if a.stage == 'init':
        if dest.exists():
            raise SystemExit('Run directory already exists. Use a new directory or resume with pilot/run.')
        dest.mkdir(parents=True)
        for f in (ROOT / 'experiments' / 'real_v3' / 'workflow').iterdir():
            if f.is_file():
                shutil.copyfile(f, dest / f.name)
        run('study.py', 'prepare')
        run('check_study.py')
        run('study.py', 'freeze')
    elif a.stage in ('pilot', 'run'):
        args = ['run', '--workers', str(a.workers)]
        if a.stage == 'pilot':
            args.append('--pilot')
        run('study.py', *args)
    else:
        run('summarize.py')


if __name__ == '__main__':
    main()
