"""Recount saved predictions and report fixed-dataset repeated-split results."""
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score

import study as s


def descriptive(values):
    a = np.asarray(values, dtype=float)
    return {'mean': float(a.mean()), 'sd': float(a.std(ddof=1)) if len(a) > 1 else None, 'min': float(a.min()), 'max': float(a.max())} if len(a) else None


def agreement(rows, denominator):
    return {'n': len(rows), 'excluded_from_valid_pairs': denominator - len(rows), 'coverage': len(rows) / denominator if denominator else None,
            'kta_correct': sum(r['agree'] for r in rows), 'always_rbf_correct': sum(r['always_rbf_agree'] for r in rows), 'always_q_correct': sum(r['always_q_agree'] for r in rows)}


def summarize(rows, planned=10):
    valid = [r for r in rows if r['pair_valid']]
    directional = [r for r in valid if not r['undirected_gap'] and r['delta_kta'] is not None and r['delta_kta'] != 0]
    secondary = [r for r in valid if not r['undirected_gap'] and r['delta_kta'] is not None and abs(r['delta_kta']) >= s.KTA_SECONDARY]
    main = agreement(valid, len(valid))
    return {'planned': planned, 'completed': len(rows), 'valid_pairs': len(valid), 'unavailable_pairs': len(rows) - len(valid),
            'undirected_gap': sum(r['undirected_gap'] for r in valid), 'missing_kta': sum(r['kta_missing'] for r in valid), 'zero_kta': sum(r['undirected_prediction'] for r in valid),
            'primary_all_valid': main, 'secondary_directional_common_cases': agreement(directional, len(valid)), 'secondary_kta_1e4_common_cases': agreement(secondary, len(valid)),
            'gap_pp': descriptive([100 * r['gap'] for r in valid]),
            'model_ba': {m: descriptive([r[f'ba_{m}'] for r in rows if r[f'ba_{m}'] is not None]) for m in s.MODELS},
            'censored_candidates': sum(r['censored_candidates'] for r in rows), 'failed_fit_attempts': sum(r['failed_fit_attempts'] for r in rows), 'aux_unavailable': sum(r['aux_unavailable'] for r in rows),
            'exploratory_7_of_10': main['kta_correct'] >= 7 if len(valid) == 10 else None,
            'exploratory_7_of_10_and_beats_both_constants': main['kta_correct'] >= 7 and main['kta_correct'] > max(main['always_rbf_correct'], main['always_q_correct']) if len(valid) == 10 else None,
            'sum_task_seconds': sum(r['seconds'] for r in rows)}


def main():
    manifest = s.read_json(s.HERE / 'freeze_manifest.json')
    files_ok = all(s.sha(s.HERE / rel) == expected for rel, expected in manifest['files'].items())
    assert files_ok
    rows = []
    checked_predictions = 0
    for task in s.read_json(s.HERE / 'tasks.json'):
        folder = s.HERE / 'runs' / task['id']
        if not (folder / 'result.json').exists():
            continue
        r = s.read_json(folder / 'result.json')
        assert r['predictions_frozen_sha256'] == s.sha(folder / 'predictions_frozen.json')
        frozen = s.read_json(folder / 'predictions_frozen.json')
        assert frozen['study_manifest_sha256'] == s.sha(s.HERE / 'freeze_manifest.json')
        assert frozen['frozen_at'] <= r['finished_at']
        assert frozen['delta_kta'] == r['delta_kta']
        y = np.load(s.HERE / 'prepared' / task['variant'] / 'y.npy')
        with np.load(s.HERE / 'splits' / f"{task['id']}.npz") as sp:
            te = sp['test']
        with np.load(folder / 'test_predictions.npz') as pred:
            np.testing.assert_array_equal(pred['test_indices'], te)
            np.testing.assert_array_equal(pred['y_test'], y[te])
            for m in s.MODELS:
                if r[f'ba_{m}'] is None:
                    assert m not in pred
                else:
                    np.testing.assert_allclose(balanced_accuracy_score(pred['y_test'], pred[m]), r[f'ba_{m}'], atol=1e-14, rtol=0)
                    checked_predictions += 1
        expected = s.evaluate_agreement(r['ba_q'], r['ba_rbf'], r['delta_kta'])
        for k, val in expected.items():
            assert r[k] == val, (task['id'], k)
        with (folder / 'candidate_diagnostics.csv').open(encoding='utf-8') as f:
            candidates = list(csv.DictReader(f))
        with (folder / 'fit_attempts.csv').open(encoding='utf-8') as f:
            attempts = list(csv.DictReader(f))
        assert len(candidates) == r['candidates'] == 189
        assert sum(c['valid'] == 'False' for c in candidates) == r['censored_candidates']
        assert sum(a['converged'] == 'False' for a in attempts) == r['failed_fit_attempts']
        for m in s.MODELS:
            chosen = None
            for c in [c for c in candidates if c['model'] == m]:
                if c['valid'] == 'True' and (chosen is None or float(c['cv_ba']) > float(chosen['cv_ba']) + 1e-12):
                    chosen = c
            selected = frozen['selections'][m]['selected']
            assert (chosen is None) == (selected is None)
            if chosen:
                assert int(chosen['parameter_id']) == selected['parameter_id'] and float(chosen['C']) == selected['C']
                if m != 'q':
                    med = frozen['outer_train_median_d2'][s.model_mode(m)]
                    np.testing.assert_allclose(frozen['selections'][m]['final_gamma'], selected['parameter_value'] / med, atol=0, rtol=1e-14)
        rows.append(r)
    grouped = {}
    for variant in s.VARIANTS:
        grouped[variant] = {str(n): summarize([r for r in rows if r['variant'] == variant and r['n'] == n]) for n in s.SIZES}
    comparisons = {}
    for variant in ('phishing', 'naticus', 'bodmas'):
        with (s.HERE / 'source_snapshot' / 'runs_v2' / variant / 'results.csv').open(encoding='utf-8') as f:
            old = list(csv.DictReader(f))
        comparisons[variant] = {}
        for n in s.SIZES:
            new = [r for r in rows if r['variant'] == variant and r['n'] == n and r['pair_valid']]
            pair = [(r, next(o for o in old if int(o['n']) == n and int(o['split']) == r['split'])) for r in new]
            pair = [(r, o) for r, o in pair if int(o['censored_pair']) == 0]
            comparisons[variant][str(n)] = {'common_n': len(pair), 'v2_gap_pp': descriptive([float(o['gap']) * 100 for r, o in pair]), 'v3_gap_pp': descriptive([r['gap'] * 100 for r, o in pair]), 'paired_gap_change_pp': descriptive([(r['gap'] - float(o['gap'])) * 100 for r, o in pair]), 'v2_kta_correct': sum(int(o['agree']) for r, o in pair), 'v3_kta_correct': sum(r['agree'] for r, o in pair)}
    complete = len(rows) == 150
    result = {'created': s.now(), 'status': 'complete' if complete else 'partial', 'completed_conditions': len(rows), 'planned_conditions': 150, 'descriptive_only': True, 'groups': grouped, 'v2_comparison': comparisons,
              'accounting': {'candidates': sum(r['candidates'] for r in rows), 'censored_candidates': sum(r['censored_candidates'] for r in rows), 'failed_fit_attempts': sum(r['failed_fit_attempts'] for r in rows), 'refit_unavailable': sum(r['refit_unavailable'] for r in rows), 'pair_unavailable': sum(not r['pair_valid'] for r in rows)},
              'audit': {'frozen_file_hashes_match': files_ok, 'test_predictions_recounted': checked_predictions, 'condition_aggregations_passed': len(rows), 'selection_recounts_passed': len(rows) * 4}}
    s.write_json(s.HERE / 'summary.json', result)
    s.write_csv(s.HERE / 'results.csv', rows)
    report = ['Real-data v3 results', f"Completed conditions: {len(rows)}/150. Descriptive statistics over repeated splits; not a confirmatory test.", '', 'Primary analysis at n=800 (gap in percentage points, quantum minus RBF):']
    for variant in s.VARIANTS:
        g = grouped[variant]['800']
        a = g['primary_all_valid']
        report.append(f"{variant}: valid {g['valid_pairs']}/10; KTA {a['kta_correct']}, always-RBF {a['always_rbf_correct']}, always-Q {a['always_q_correct']}; gap {g['gap_pp']}; gap without direction {g['undirected_gap']}")
    report += ['', 'Execution quality:', json.dumps(result['accounting'], ensure_ascii=False), json.dumps(result['audit'], ensure_ascii=False), '', 'Scope: CPU simulation of a 4-qubit, two-layer kernel within the tested search ranges. Repeated splits of fixed public datasets. This corrected implementation reuses v2 splits and is not an independent replication. NATICUS sensitivities are reported separately because population, weighting, and label definitions differ. These results do not establish quantum advantage, model equivalence, the general uselessness of KTA, or NPU performance.']
    (s.HERE / 'results_note.txt').write_text('\n'.join(report), encoding='utf-8')
    print(json.dumps({'status': result['status'], 'conditions': len(rows), 'accounting': result['accounting'], 'audit': result['audit'], 'n800': {v: grouped[v]['800'] for v in s.VARIANTS}}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
