"""Verify packaged evidence; stdlib by default, NumPy for prediction recount."""
import argparse
import csv
import hashlib
import io
import json
import math
import statistics
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_json(p):
    return json.loads(p.read_text(encoding='utf-8'))


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(2**20), b''):
            h.update(b)
    return h.hexdigest()


def near(a, b, atol=1e-12):
    assert math.isclose(a, b, rel_tol=0, abs_tol=atol), (a, b)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--predictions', action='store_true')
    a = parser.parse_args()
    manifest = read_json(ROOT / 'provenance' / 'repository_manifest.json')
    for rel, expected in manifest['sha256'].items():
        assert sha(ROOT / rel) == expected, f'Changed packaged file: {rel}'
    frozen = ROOT / 'experiments' / 'real_v3' / 'frozen_original'
    original = read_json(frozen / 'freeze_manifest.json')
    public_text = read_json(ROOT / 'provenance' / 'packaging.json')['public_real_text']
    checked_public_text = set()

    def expected_hash(rel, execution_hash):
        if rel not in public_text:
            return execution_hash
        record = public_text[rel]
        assert record['execution_sha256'] == execution_hash, rel
        checked_public_text.add(rel)
        return record['published_sha256']

    archived_hash_checks = 0
    raw_features_omitted = []
    with zipfile.ZipFile(ROOT / 'results' / 'real_v3' / 'evidence.zip') as z:
        for rel, expected in original['files'].items():
            if (frozen / rel).is_file():
                actual = sha(frozen / rel)
            elif rel in z.namelist():
                actual = hashlib.sha256(z.read(rel)).hexdigest()
            elif rel.startswith('prepared/') and rel.endswith('/X.npy'):
                raw_features_omitted.append(rel)
                continue
            else:
                raise AssertionError(f'Unexpected missing frozen file: {rel}')
            assert actual == expected_hash(rel, expected), rel
            archived_hash_checks += 1
        snapshots = read_json(frozen / 'source_provenance.json')['snapshots']
        for item in snapshots:
            rel = item['snapshot'].replace('\\', '/')
            assert sha(frozen / rel) == expected_hash(rel, item['sha256']), rel
        assert checked_public_text == set(public_text)
        tasks = read_json(frozen / 'tasks.json')
        summary = read_json(ROOT / 'results' / 'real_v3' / 'summary.json')
        assert len(tasks) == summary['completed_conditions'] == 150
        results = []
        prediction_checks = 0
        for task in tasks:
            base = 'runs/' + task['id'] + '/'
            r = json.loads(z.read(base + 'result.json'))
            pred_json = z.read(base + 'predictions_frozen.json')
            assert hashlib.sha256(pred_json).hexdigest() == r['predictions_frozen_sha256']
            fz = json.loads(pred_json)
            assert fz['study_manifest_sha256'] == sha(frozen / 'freeze_manifest.json')
            assert fz['frozen_at'] <= r['finished_at']
            near(r['gap'], r['ba_q'] - r['ba_rbf'])
            true_sign = (1 if r['gap'] > 0 else -1) if abs(r['gap']) >= .001 else 0
            kta = r['delta_kta']
            pred_sign = (1 if kta > 0 else -1) if kta else 0
            assert r['agree'] == int(true_sign != 0 and pred_sign == true_sign)
            assert r['always_rbf_agree'] == int(true_sign == -1)
            assert r['always_q_agree'] == int(true_sign == 1)
            candidates = list(csv.DictReader(io.StringIO(z.read(base + 'candidate_diagnostics.csv').decode())))
            assert len(candidates) == r['candidates'] == 189
            assert sum(c['valid'] == 'False' for c in candidates) == r['censored_candidates']
            if a.predictions:
                import numpy as np
                with np.load(io.BytesIO(z.read(base + 'test_predictions.npz'))) as p:
                    y = p['y_test']
                    for model in ('q', 'rbf', 'rbf_z', 'rbf_full'):
                        # Independent BA implementation, not the training scorer.
                        score = sum(float(np.mean(p[model][y == c] == c)) for c in (0, 1)) / 2
                        near(score, r['ba_' + model])
                        prediction_checks += 1
            results.append(r)
        for name, sizes in summary['groups'].items():
            for n, g in sizes.items():
                rows = [r for r in results if r['variant'] == name and r['n'] == int(n)]
                assert len(rows) == g['valid_pairs'] == 10
                near(statistics.mean(r['gap'] * 100 for r in rows), g['gap_pp']['mean'])
                assert sum(r['agree'] for r in rows) == g['primary_all_valid']['kta_correct']
        assert sum(r['censored_candidates'] for r in results) == summary['accounting']['censored_candidates'] == 5
    syn = ROOT / 'results' / 'synthetic_v7'
    sy = read_json(syn / 'run_summary.json')
    assert sy['status'] == 'complete' and sy['independent_base_blocks'] == 60
    source = ROOT / 'experiments' / 'synthetic_v7'
    for name, expected in read_json(source / 'protocol_main.json')['source_hashes'].items():
        assert sha(source / name) == expected
    with zipfile.ZipFile(syn / 'evidence.zip') as z:
        candidates = csv.DictReader(io.StringIO(z.read('candidate_diagnostics.csv').decode()))
        assert sum(1 for _ in candidates) == 856800
        predictions = list(csv.DictReader(io.StringIO(z.read('meta_test_predictions.csv').decode())))
        for row in sy['primary']:
            selected = [p for p in predictions if p['scenario'] == row['scenario'] and p['evaluation'] == 'refit_fixed_method' and p['control'] == 'full_controls']
            base = [float(p['squared_error']) for p in selected if p['predictor'] == 'base']
            augmented = [float(p['squared_error']) for p in selected if p['predictor'] == 'selected_KTA']
            assert len(base) == len(augmented) > 0
            near(statistics.mean(base), row['base_mse'])
            near(statistics.mean(augmented), row['augmented_mse'])
            assert row['simultaneous_low'] <= 0 <= row['simultaneous_high']
    print(json.dumps({'passed': True, 'packaged_hash_checks': len(manifest['sha256']), 'archived_artifact_hash_checks': archived_hash_checks, 'source_snapshot_hash_checks': len(snapshots), 'public_text_hash_checks': len(checked_public_text), 'raw_feature_arrays_excluded_by_design': len(raw_features_omitted), 'real_conditions_recounted': len(results), 'test_model_predictions_recounted': prediction_checks, 'synthetic_primary_scenarios_recounted': 3, 'synthetic_candidates_counted': 856800}, indent=2))


if __name__ == '__main__':
    main()
