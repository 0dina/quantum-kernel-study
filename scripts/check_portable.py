"""Verify that packaging did not change numerical or decision functions."""
import ast
import importlib.util
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / 'experiments' / 'real_v3' / 'frozen_original'
PORTABLE = ROOT / 'experiments' / 'real_v3' / 'workflow'


def functions(path):
    return {n.name: ast.dump(n, include_attributes=False) for n in ast.parse(path.read_text(encoding='utf-8')).body if isinstance(n, ast.FunctionDef)}


def main():
    original, portable = functions(ORIGINAL / 'study.py'), functions(PORTABLE / 'study.py')
    assert original.keys() == portable.keys()
    different = [k for k in original if original[k] != portable[k]]
    assert different == ['prepare'], different
    for name in ('check_study.py', 'summarize.py', 'postrun_audit.py', 'protocol.txt'):
        assert (ORIGINAL / name).read_bytes() == (PORTABLE / name).read_bytes(), name
    os.environ['QK_REPO_ROOT'] = str(ROOT)
    spec = importlib.util.spec_from_file_location('portable_study', PORTABLE / 'study.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.ARCHIVE == ORIGINAL
    assert mod.DATA == ROOT / 'data' / 'real'
    assert mod.CS == [.001, .01, .1, 1., 10., 100., 1000.]
    assert mod.SEED_BASE == 20261127
    print(f'PASS: {len(original)-1} numerical/decision functions unchanged; only prepare() paths differ.')


if __name__ == '__main__':
    main()
