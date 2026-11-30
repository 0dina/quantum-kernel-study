"""Behavioral checks before freezing; no selection based on held-out outcomes."""
import ast
import json
import warnings
from pathlib import Path

import study as s
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.metrics import balanced_accuracy_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import StratifiedKFold


def main():
    checks = {}
    rng = np.random.default_rng(876239)
    X = rng.normal(size=(72, 9)).astype(np.float32)
    y = np.tile([0, 1], 36).astype(np.int8)
    folds = list(StratifiedKFold(3, shuffle=True, random_state=51).split(X, y))
    cache = s.fold_cache(X, y, folds)
    mutated = X.copy()
    mutated[folds[0][1]] += 1000
    mutated_cache = s.fold_cache(mutated, y, folds)
    for mode in ('mix', 'z', 'full'):
        np.testing.assert_array_equal(cache[0]['A'][mode], mutated_cache[0]['A'][mode])
        assert cache[0]['median'][mode] == mutated_cache[0]['median'][mode]
    assert cache[0]['audit']['preprocessing_sha256'] == mutated_cache[0]['audit']['preprocessing_sha256']
    checks['validation_values_cannot_change_fold_fit_or_gamma'] = True
    A, _ = s.fit_preprocessor(X)
    for mode in A:
        old = ((A[mode][:, None] - A[mode][None]) ** 2).sum(-1)
        expected = float(np.median(old[np.triu_indices(len(X), 1)]))
        np.testing.assert_allclose(s.median_d2(A[mode]), expected, rtol=1e-12, atol=1e-12)
        gamma = .5 / expected
        np.testing.assert_allclose(np.exp(-gamma * cdist(A[mode], A[mode], 'sqeuclidean')), rbf_kernel(A[mode], gamma=gamma), atol=1e-12, rtol=1e-12)
    checks['memory_safe_distances_and_rbf_match_reference'] = True
    # Load only function ASTs, never execute the original application/backend.
    tree = ast.parse((s.HERE / 'source_snapshot' / 'cpu_backend.py').read_text(encoding='utf-8'))
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ('zz_constants', 'zz_states')]
    ns = {'np': np}
    exec(compile(ast.Module(body=funcs, type_ignores=[]), '<snapshot>', 'exec'), ns)
    Z = rng.uniform(-.2, 1.2, size=(23, 4))
    for scale in s.SCALES:
        np.testing.assert_array_equal(s.zz_states(Z, scale), ns['zz_states'](Z, scale, 2))
    checks['quantum_states_bit_exact_to_original'] = True
    # A precomputed kernel with a deliberately tiny iteration budget exercises
    # both shrinking attempts. Nonconvergence must remain in the log.
    log = []
    K = rbf_kernel(X, gamma=.1)
    est = s.fit_svc(K, y, 1000, log, {'phase': 'check', 'model': 'q', 'parameter_id': 0, 'fold': 0}, max_iter=1)
    assert est is None and len(log) == 2 and all(not r['converged'] for r in log)
    checks['both_solver_failures_are_recorded'] = True
    test_cases = [
        ((.8, .7, .02), (True, 1, 0, 1)),
        ((.7, .8, -.02), (True, 1, 1, 0)),
        ((.8, .8005, -.02), (True, 0, 0, 0)),
        ((.8, .7, 0.), (True, 0, 0, 1)),
        ((.8, .7, None), (True, 0, 0, 1)),
        ((None, .7, .02), (False, 0, 0, 0))
    ]
    for values, expected in test_cases:
        r = s.evaluate_agreement(*values)
        assert (r['pair_valid'], r['agree'], r['always_rbf_agree'], r['always_q_agree']) == expected
    checks['missing_pair_kta_ties_micro_gaps_and_common_denominator'] = True
    # Absent auxiliary scores are not inputs to the primary pair rule.
    assert s.evaluate_agreement(.8, .7, .01)['pair_valid']
    checks['auxiliary_failure_does_not_remove_primary_pair'] = True
    audits = s.read_json(s.HERE / 'split_audit.json')
    assert len(audits) == 150 and all(r['outer_and_inner_group_overlap'] == 0 for r in audits)
    stats = s.read_json(s.HERE / 'prepared_stats.json')
    tasks = s.read_json(s.HERE / 'tasks.json')
    old_tree = ast.parse((s.HERE / 'source_snapshot' / 'real_data_experiment_v2.py').read_text(encoding='utf-8'))
    old_functions = [n for n in old_tree.body if isinstance(n, ast.FunctionDef) and n.name in ('class_counts', 'split', 'train_subset')]
    old_ns = {'np': np, 'N_TRAIN': [250, 500, 800], 'N_PROBE': 200, 'N_TEST': 600}
    exec(compile(ast.Module(body=old_functions, type_ignores=[]), '<v2_split_snapshot>', 'exec'), old_ns)
    class_count_corrections = []
    for task in tasks:
        y_real = np.load(s.HERE / 'prepared' / task['variant'] / 'y.npy')
        groups = np.load(s.HERE / 'prepared' / task['variant'] / 'groups.npy')
        with np.load(s.HERE / 'splits' / f"{task['id']}.npz") as sp:
            tr, pr, te = sp['train'], sp['probe'], sp['test']
            for arr, n in ((tr, task['n']), (pr, 200), (te, 600)):
                assert len(arr) == n
                assert int(y_real[arr].sum()) == stats[task['variant']]['class_counts'][str(n)]['positive']
            for a, b in ((tr, pr), (tr, te), (pr, te)):
                assert not np.intersect1d(groups[a], groups[b]).size
            for k in range(3):
                a, b = sp[f'fold{k}_train'], sp[f'fold{k}_validation']
                assert not np.intersect1d(groups[tr[a]], groups[tr[b]]).size
        if task['variant'] in ('phishing', 'naticus', 'bodmas'):
            tr800, p_old, t_old = old_ns['split'](y_real, task['seed'])
            np.testing.assert_array_equal(pr, p_old)
            np.testing.assert_array_equal(te, t_old)
            if task['n'] == 800:
                np.testing.assert_array_equal(tr, tr800)
            old_sub = old_ns['train_subset'](tr800, y_real, task['n'])
            if not np.array_equal(old_sub, tr):
                class_count_corrections.append({'id': task['id'], 'v2_positive': int(y_real[old_sub].sum()), 'v3_positive': int(y_real[tr].sum())})
    checks['all_150_outer_and_inner_splits_group_disjoint_exact_counts'] = True
    checks['v2_outer_partitions_preserved'] = True
    # Independently reconstruct the NATICUS sensitivity populations.
    rx, ry = s.read_raw('naticus')
    rh = s.hashes(rx)
    unique, idx, inverse, counts = np.unique(rh, return_index=True, return_inverse=True, return_counts=True)
    pos = np.bincount(inverse, weights=ry, minlength=len(unique))
    conflict = (pos > 0) & (pos < counts)
    ties = 2 * pos == counts
    main_h = np.load(s.HERE / 'prepared' / 'naticus' / 'groups.npy')
    assert not np.intersect1d(main_h, unique[conflict]).size
    maj_h = np.load(s.HERE / 'prepared' / 'naticus_majority' / 'groups.npy')
    maj_y = np.load(s.HERE / 'prepared' / 'naticus_majority' / 'y.npy')
    np.testing.assert_array_equal(maj_h, unique[~ties])
    np.testing.assert_array_equal(maj_y, (2 * pos[~ties] > counts[~ties]).astype(np.int8))
    np.testing.assert_array_equal(np.load(s.HERE / 'prepared' / 'naticus_group' / 'y.npy'), ry)
    checks['conflicts_preserved_or_removed_by_declared_population_ties_excluded'] = True
    s.write_json(s.HERE / 'checks.json', {'created': s.now(), 'passed': all(checks.values()), 'checks': checks, 'count': len(checks), 'split_conditions_checked': len(audits), 'class_count_corrections_vs_v2': class_count_corrections})
    print(json.dumps(checks, indent=2))


if __name__ == '__main__':
    main()
