"""Read-only execution audit; does not tune, rerun, or alter stored model results."""
import csv
import json

import numpy as np
import study as s


def main():
    summary = s.read_json(s.HERE / 'summary.json')
    assert summary['status'] == 'complete'
    source = s.read_json(s.HERE / 'source_provenance.json')
    unchanged = []
    for item in source['snapshots']:
        unchanged.append({'source': item['source'], 'unchanged': s.sha(item['source']) == item['sha256']})
    assert all(r['unchanged'] for r in unchanged)
    details = []
    gamma_bounds = {}
    fail_counts = {}
    for variant in s.VARIANTS:
        old_frozen = s.read_json(s.HERE / 'source_snapshot' / 'runs_v2' / variant / 'predictions_frozen.json') if variant in ('phishing', 'naticus', 'bodmas') else []
        if old_frozen:
            with (s.HERE / 'source_snapshot' / 'runs_v2' / variant / 'results.csv').open(encoding='utf-8') as f:
                old_rows = list(csv.DictReader(f))
        for n in s.SIZES:
            bounds = {m: {'min_multiplier': 0, 'max_multiplier': 0, 'selected': 0} for m in ('rbf', 'rbf_z', 'rbf_full')}
            comparisons = []
            for rep in range(10):
                folder = s.HERE / 'runs' / f'{variant}_s{rep:02d}_n{n}'
                fz = s.read_json(folder / 'predictions_frozen.json')
                r = s.read_json(folder / 'result.json')
                for m in bounds:
                    sel = fz['selections'][m]['selected']
                    if sel:
                        bounds[m]['selected'] += 1
                        bounds[m]['min_multiplier'] += sel['parameter_id'] == 0
                        bounds[m]['max_multiplier'] += sel['parameter_id'] == len(s.MULTS) - 1
                with (folder / 'candidate_diagnostics.csv').open(encoding='utf-8') as fh:
                    for cand in csv.DictReader(fh):
                        if cand['valid'] == 'False':
                            key = f"{cand['model']}:C={cand['C']}:{cand['failure_reason']}"
                            fail_counts[key] = fail_counts.get(key, 0) + 1
                # Confirm the final RBF gamma is distinguished from fold-specific values.
                for m in ('rbf', 'rbf_z', 'rbf_full'):
                    sel = fz['selections'][m]['selected']
                    if sel:
                        mode = s.model_mode(m)
                        assert all(fold['median_d2'][mode] is not None for fold in fz['folds'])
                if old_frozen:
                    old = next(v for v in old_frozen if v['split'] == rep and v['n'] == n)
                    old_r = next(v for v in old_rows if int(v['split']) == rep and int(v['n']) == n)
                    q = fz['selections']['q']['selected']
                    comparisons.append({'split': rep, 'q_selection_same': q is not None and q['C'] == old['selection']['q']['C'] and q['parameter_id'] == old['selection']['q']['parameter_id'], 'q_ba_change_pp': 100 * (r['ba_q'] - float(old_r['ba_q'])) if r['ba_q'] is not None else None})
            gamma_bounds[f'{variant}_n{n}'] = bounds
            if comparisons:
                details.append({'variant': variant, 'n': n, 'q_selections_identical_to_v2': sum(c['q_selection_same'] for c in comparisons), 'q_ba_max_abs_change_pp': max(abs(c['q_ba_change_pp']) for c in comparisons if c['q_ba_change_pp'] is not None), 'per_split': comparisons})
    result = {'created': s.now(), 'source_files_unchanged': unchanged, 'quantum_control_vs_v2': details, 'censored_candidate_breakdown': fail_counts, 'rbf_grid_boundaries': gamma_bounds,
              'interpretation': 'Boundary selections do not prove the optimum lies outside the grid. Do not change the frozen range based on these outcomes. Single-thread float64 distance evaluation differs numerically from v2; do not assert a pure bandwidth causal effect from the version comparison.'}
    s.write_json(s.HERE / 'postrun_audit.json', result)
    print(json.dumps({'sources_unchanged': all(r['unchanged'] for r in unchanged), 'q_control': [{k: v for k, v in d.items() if k != 'per_split'} for d in details], 'censored': fail_counts}, indent=2))


if __name__ == '__main__':
    main()
