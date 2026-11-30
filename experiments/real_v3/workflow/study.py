"""Corrected real-data study; external source data are read-only. See protocol.txt."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

# Each worker runs single-threaded BLAS; parallelism is across conditions.
for _key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '1'

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.io import arff
from scipy.spatial.distance import cdist, pdist, squareform
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ['QK_REPO_ROOT']).resolve()
ARCHIVE = REPO / 'experiments' / 'real_v3' / 'frozen_original'
DATA = Path(os.environ.get('QK_DATA_ROOT', str(REPO / 'data' / 'real'))).resolve()
VARIANTS = ('phishing', 'naticus', 'bodmas', 'naticus_group', 'naticus_majority')
MODELS = ('q', 'rbf', 'rbf_z', 'rbf_full')
CS = [.001, .01, .1, 1., 10., 100., 1000.]
SCALES = [.001953125, .00390625, .0078125, .015625, .03125, .0625, .125, .25, .5, 1., 2., 4.]
MULTS = [.25, .5, 1., 2., 4.]
SIZES = (250, 500, 800)
SEED_BASE = 20261127
MICRO_GAP = .001
KTA_SECONDARY = 1e-4
MAX_ITER = 1_000_000
TOL = 1e-3


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def array_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_csv(path, records):
    if not records:
        return
    with Path(path).open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def read_raw(name):
    if name == 'phishing':
        a, _ = arff.loadarff(DATA / 'phishing' / 'Training Dataset.arff')
        df = pd.DataFrame(a)
        for col in df:
            if df[col].dtype == object:
                df[col] = df[col].str.decode('utf-8').astype(int)
        return df.drop(columns='Result').to_numpy(np.float32), (df.Result.to_numpy(int) == 1).astype(np.int8)
    if name == 'naticus':
        df = pd.read_csv(DATA / 'naticus' / 'data.csv')
        return df.drop(columns='Result').to_numpy(np.float32), df.Result.to_numpy(np.int8)
    with np.load(DATA / 'bodmas' / 'bodmas.npz') as a:
        return a['X'].astype(np.float32, copy=False), a['y'].astype(np.int8)


def hashes(X):
    return np.asarray([hashlib.sha256(np.ascontiguousarray(row).tobytes()).hexdigest() for row in X], dtype='S64')


def count_pos(n, p):
    return int(round(n * p))


def main_split(y, seed):
    """Identical outer pools to v2; subset counts use population p directly."""
    rng = np.random.default_rng(seed)
    p = float(y.mean())
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    rng.shuffle(pos)
    rng.shuffle(neg)
    pools = []
    ip = ine = 0
    for n in (800, 200, 600):
        np_ = count_pos(n, p)
        nn = n - np_
        pools.append(np.concatenate((pos[ip:ip + np_], neg[ine:ine + nn])))
        ip += np_
        ine += nn
    return pools


def subset(pool, y, n, p):
    np_ = count_pos(n, p)
    out = np.concatenate((pool[y[pool] == 1][:np_], pool[y[pool] == 0][:n - np_]))
    assert len(out) == n and int(y[out].sum()) == np_
    return out


def grouped_split(y, groups, seed):
    """Group-disjoint sampling pools, then exact class quotas within each pool.

    All original rows/labels remain eligible. This is a row-weighted sensitivity
    population, distinct from the main deduplicated population.
    """
    assignment = np.full(len(y), -1, dtype=np.int8)
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    for k, (_, idx) in enumerate(cv.split(np.zeros(len(y)), y, groups)):
        assignment[idx] = k
    pools = (np.flatnonzero(assignment >= 2), np.flatnonzero(assignment == 1), np.flatnonzero(assignment == 0))
    rng = np.random.default_rng(seed)
    out = []
    for pool, n in zip(pools, (800, 200, 600)):
        pos, neg = pool[y[pool] == 1].copy(), pool[y[pool] == 0].copy()
        rng.shuffle(pos)
        rng.shuffle(neg)
        out.append(subset(np.concatenate((pos, neg)), y, n, float(y.mean())))
    return out


def prepare():
    if (HERE / 'freeze_manifest.json').exists():
        raise RuntimeError('Frozen study: preparation is immutable. Use a new version directory for changes.')
    snap = HERE / 'source_snapshot'
    snap.mkdir(exist_ok=True)
    inputs = [ARCHIVE / 'source_snapshot' / name for name in ('real_data_experiment_v2.py', 'cpu_backend.py', 'stats_real.json', 'SOURCES.json', 'real_data_validation_protocol_v2.md')]
    provenance = []
    for p in inputs:
        dest = snap / p.name
        dest.write_bytes(p.read_bytes())
        provenance.append({'source': str(p), 'snapshot': str(dest.relative_to(HERE)), 'sha256': sha(dest)})
    for name in ('phishing', 'naticus', 'bodmas'):
        for filename in ('results.csv', 'predictions_frozen.json'):
            p = ARCHIVE / 'source_snapshot' / 'runs_v2' / name / filename
            dest = snap / 'runs_v2' / name / filename
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(p.read_bytes())
            provenance.append({'source': str(p), 'snapshot': str(dest.relative_to(HERE)), 'sha256': sha(dest)})
    stats = {}
    raw_manifest = []
    for name in ('phishing', 'naticus', 'bodmas'):
        X, y = read_raw(name)
        assert np.isfinite(X).all() and set(np.unique(y)) == {0, 1}
        h = hashes(X)
        rawfile = {'phishing': DATA / 'phishing' / 'Training Dataset.arff', 'naticus': DATA / 'naticus' / 'data.csv', 'bodmas': DATA / 'bodmas' / 'bodmas.npz'}[name]
        raw_manifest.append({'path': str(rawfile), 'sha256': sha(rawfile)})
        with np.load(REPO / 'data' / 'metadata' / 'prepared' / f'{name}.npz') as a:
            keep = a['keep_idx']
            np.testing.assert_array_equal(h[keep], a['hashes'])
            np.testing.assert_array_equal(y[keep], a['y'])
        variants = [(name, X[keep], y[keep], h[keep], keep, {})]
        if name == 'naticus':
            unique, first, inverse, counts = np.unique(h, return_index=True, return_inverse=True, return_counts=True)
            positives = np.bincount(inverse, weights=y, minlength=len(unique)).astype(int)
            tied = 2 * positives == counts
            majority = (2 * positives > counts).astype(np.int8)
            idx = first[~tied]
            variants.extend([
                ('naticus_group', X, y, h, np.arange(len(y)), {'population': 'all original rows and labels; row weighted'}),
                ('naticus_majority', X[idx], majority[~tied], h[idx], idx, {'population': 'one feature group, majority label; ties excluded', 'tie_groups_excluded': int(tied.sum()), 'tie_rows_excluded': int(counts[tied].sum()), 'rows_relabelled_vs_representative': int((y[idx] != majority[~tied]).sum())})
            ])
        for variant, vx, vy, vh, vi, extra in variants:
            dest = HERE / 'prepared' / variant
            dest.mkdir(parents=True, exist_ok=True)
            for key, val in (('X', vx), ('y', vy), ('groups', vh), ('original_indices', vi)):
                np.save(dest / f'{key}.npy', val)
            stats[variant] = {'rows': len(vy), 'features': vx.shape[1], 'positive': int(vy.sum()), 'unique_feature_groups': len(np.unique(vh)), 'class_counts': {str(n): {'positive': count_pos(n, float(vy.mean())), 'negative': n - count_pos(n, float(vy.mean()))} for n in (*SIZES, 200, 600)}, **extra}
            print(f'prepared {variant}: {len(vy)} rows', flush=True)
        del X, y, h, variants
    write_json(HERE / 'prepared_stats.json', stats)
    write_json(HERE / 'source_provenance.json', {'created': now(), 'snapshots': provenance, 'raw_files': raw_manifest})
    tasks = []
    split_audit = []
    for variant in VARIANTS:
        y = np.load(HERE / 'prepared' / variant / 'y.npy')
        groups = np.load(HERE / 'prepared' / variant / 'groups.npy')
        for rep in range(10):
            seed = SEED_BASE + rep
            tr, probe, test = grouped_split(y, groups, seed) if variant.endswith('_group') else main_split(y, seed)
            for a, b in ((tr, probe), (tr, test), (probe, test)):
                assert not np.intersect1d(a, b).size
                assert not np.intersect1d(groups[a], groups[b]).size
            for n in SIZES:
                train = subset(tr, y, n, float(y.mean()))
                splitter = StratifiedGroupKFold(3, shuffle=True, random_state=rep) if variant.endswith('_group') else StratifiedKFold(3, shuffle=True, random_state=rep)
                folds = list(splitter.split(np.zeros(n), y[train], groups[train])) if variant.endswith('_group') else list(splitter.split(np.zeros(n), y[train]))
                record = {'train': train, 'probe': probe, 'test': test}
                for k, (a, b) in enumerate(folds):
                    assert len(np.unique(y[train[a]])) == len(np.unique(y[train[b]])) == 2
                    assert not np.intersect1d(groups[train[a]], groups[train[b]]).size
                    record[f'fold{k}_train'], record[f'fold{k}_validation'] = a, b
                task_id = f'{variant}_s{rep:02d}_n{n}'
                path = HERE / 'splits' / f'{task_id}.npz'
                path.parent.mkdir(exist_ok=True)
                np.savez_compressed(path, **record)
                tasks.append({'id': task_id, 'variant': variant, 'split': rep, 'seed': seed, 'n': n})
                split_audit.append({'id': task_id, 'train_positive': int(y[train].sum()), 'probe_positive': int(y[probe].sum()), 'test_positive': int(y[test].sum()), 'train_groups': len(np.unique(groups[train])), 'outer_and_inner_group_overlap': 0})
    write_json(HERE / 'tasks.json', tasks)
    write_json(HERE / 'split_audit.json', split_audit)


def zz_states(X, scale=.5, reps=2):
    X = np.asarray(X, dtype=float)
    d = X.shape[1]
    bits = ((np.arange(2 ** d)[:, None] >> np.arange(d)) & 1).astype(float)
    parity = np.stack([bits[:, j] != bits[:, j + 1] for j in range(d - 1)], axis=1).astype(float)
    walsh = (-1.) ** ((bits @ bits.T).astype(int) % 2) / np.sqrt(2 ** d)
    angles = np.pi * scale * X
    pairs = (np.pi - angles[:, :-1]) * (np.pi - angles[:, 1:])
    phase = np.exp(2j * (angles @ bits.T + pairs @ parity.T))
    states = np.zeros((len(X), 2 ** d), dtype=complex)
    states[:, 0] = 1.
    for _ in range(reps):
        states = (states @ walsh) * phase
    return states


def qgram(A, B, scale):
    return np.clip(np.abs(zz_states(A, scale).conj() @ zz_states(B, scale).T) ** 2, 0., 1.)


def fit_preprocessor(X):
    sc = StandardScaler().fit(X)
    Z = sc.transform(X)
    pca = PCA(4, random_state=0).fit(Z)
    P = pca.transform(Z)
    mm, zs = MinMaxScaler().fit(P), StandardScaler().fit(P)
    prep = {'sc': sc, 'pca': pca, 'mm': mm, 'zs': zs}
    return {'mix': mm.transform(P).astype(float), 'z': zs.transform(P).astype(float), 'full': Z.astype(float)}, prep


def apply_preprocessor(X, prep):
    Z = prep['sc'].transform(X)
    P = prep['pca'].transform(Z)
    return {'mix': prep['mm'].transform(P).astype(float), 'z': prep['zs'].transform(P).astype(float), 'full': Z.astype(float)}


def median_d2(A):
    # O(n^2) storage, no n*n*d temporary (important for 2,381 features).
    d = pdist(A, metric='sqeuclidean')
    med = float(np.median(d))
    return med if np.isfinite(med) and med > 0 else None


def prep_digest(prep):
    return {name: array_sha(value) for name, value in {
        'scaler_mean': prep['sc'].mean_, 'scaler_scale': prep['sc'].scale_,
        'pca_components': prep['pca'].components_, 'pca_mean': prep['pca'].mean_,
        'minmax_min': prep['mm'].min_, 'minmax_scale': prep['mm'].scale_,
        'pca_z_mean': prep['zs'].mean_, 'pca_z_scale': prep['zs'].scale_
    }.items()}


def fold_cache(X, y, folds):
    cache = []
    for k, (tr, va) in enumerate(folds):
        A, prep = fit_preprocessor(X[tr])
        B = apply_preprocessor(X[va], prep)
        med = {mode: median_d2(A[mode]) for mode in A}
        cache.append({'A': A, 'B': B, 'y_train': y[tr], 'y_validation': y[va], 'median': med,
                      'audit': {'fold': k, 'fit_rows': tr.tolist(), 'validation_rows': va.tolist(), 'median_d2': med, 'preprocessing_sha256': prep_digest(prep)}})
    return cache


def fit_svc(K, y, C, log, context, max_iter=MAX_ITER):
    for shrinking in (False, True):
        start = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', ConvergenceWarning)
            est = SVC(C=C, kernel='precomputed', class_weight='balanced', tol=TOL, max_iter=max_iter, shrinking=shrinking).fit(K, y)
        warned = any(issubclass(w.category, ConvergenceWarning) for w in caught)
        good = est.fit_status_ == 0 and not warned
        log.append({**context, 'C': C, 'shrinking': shrinking, 'fit_status': int(est.fit_status_), 'convergence_warning': warned, 'iterations': int(est.n_iter_.max()), 'converged': good, 'seconds': time.perf_counter() - start})
        if good:
            return est
    return None


def model_mode(model):
    return {'q': 'mix', 'rbf': 'mix', 'rbf_z': 'z', 'rbf_full': 'full'}[model]


def select_model(model, cache, attempts):
    mode = model_mode(model)
    params = SCALES if model == 'q' else MULTS
    candidates = []
    for pid, value in enumerate(params):
        grams = []
        for fold in cache:
            A, B = fold['A'][mode], fold['B'][mode]
            med = fold['median'][mode]
            if model != 'q' and med is None:
                grams.append(None)
            elif model == 'q':
                grams.append((qgram(A, A, value), qgram(B, A, value)))
            else:
                gamma = value / med
                grams.append((np.exp(-gamma * squareform(pdist(A, 'sqeuclidean'))), np.exp(-gamma * cdist(B, A, 'sqeuclidean'))))
        for ci, C in enumerate(CS):
            scores = []
            reason = None
            for k, (fold, gram) in enumerate(zip(cache, grams)):
                if gram is None:
                    reason = 'nonpositive_or_nonfinite_fold_median'
                    break
                est = fit_svc(gram[0], fold['y_train'], C, attempts, {'phase': 'cv', 'model': model, 'parameter_id': pid, 'fold': k})
                if est is None:
                    reason = 'cv_nonconvergence'
                    break
                scores.append(float(balanced_accuracy_score(fold['y_validation'], est.predict(gram[1]))))
            candidates.append({'model': model, 'candidate_order': ci * len(params) + pid, 'C': C, 'parameter_id': pid, 'parameter_value': value, 'valid': reason is None, 'failure_reason': reason, 'folds_completed': len(scores), 'cv_ba': float(np.mean(scores)) if reason is None else None})
    # Preserve v2's C-major, parameter-minor tie ordering and 1e-12 tolerance.
    candidates.sort(key=lambda r: r['candidate_order'])
    best = None
    for r in candidates:
        if r['valid'] and (best is None or r['cv_ba'] > best['cv_ba'] + 1e-12):
            best = r.copy()
    return best, candidates


def kernel(model, A, B, selected, med):
    value = selected['parameter_value']
    if model == 'q':
        return qgram(A, B, value)
    if med is None:
        return None
    return np.exp(-(value / med) * cdist(A, B, 'sqeuclidean'))


def adjusted_kta(K, y):
    yc = 2 * np.asarray(y, dtype=float) - 1
    yc -= yc.mean()
    Kc = K - K.mean(0)[None, :] - K.mean(1)[:, None] + K.mean()
    norm = float(np.linalg.norm(Kc, 'fro'))
    den = norm * float(yc @ yc)
    if den <= 1e-14 or norm == 0:
        return None
    value = float(yc @ Kc @ yc / den - np.trace(Kc) / ((len(y) - 1) * norm))
    return value if np.isfinite(value) else None


def evaluate_agreement(ba_q, ba_rbf, delta):
    valid = ba_q is not None and ba_rbf is not None
    gap = ba_q - ba_rbf if valid else None
    truth = int(np.sign(gap)) if valid and abs(gap) >= MICRO_GAP else 0
    pred = int(np.sign(delta)) if delta is not None else 0
    return {'pair_valid': valid, 'gap': gap, 'true_sign': truth, 'predicted_sign': pred,
            'undirected_gap': valid and truth == 0, 'kta_missing': delta is None,
            'undirected_prediction': delta is not None and pred == 0,
            'agree': int(valid and truth != 0 and pred != 0 and truth == pred),
            'always_rbf_agree': int(valid and truth == -1), 'always_q_agree': int(valid and truth == 1)}


def condition(task):
    threadpool_limits(1)
    started = time.perf_counter()
    dest = HERE / 'runs' / task['id']
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / 'result.json').exists():
        return {'id': task['id'], 'status': 'already_complete'}
    manifest = read_json(HERE / 'freeze_manifest.json')
    assert sha(HERE / 'study.py') == manifest['files']['study.py']
    write_json(dest / 'progress.json', {'status': 'running', 'started': now(), 'task': task})
    try:
        data = HERE / 'prepared' / task['variant']
        X = np.load(data / 'X.npy', mmap_mode='r')
        y = np.load(data / 'y.npy', mmap_mode='r')
        split_path = HERE / 'splits' / f"{task['id']}.npz"
        assert sha(split_path) == manifest['files'][str(split_path.relative_to(HERE)).replace('\\', '/')]
        with np.load(split_path) as sp:
            tr, probe, test = sp['train'], sp['probe'], sp['test']
            folds = [(sp[f'fold{k}_train'], sp[f'fold{k}_validation']) for k in range(3)]
        Xtr, ytr = X[tr], y[tr]
        cache = fold_cache(Xtr, ytr, folds)
        A, prep = fit_preprocessor(Xtr)
        Bprobe = apply_preprocessor(X[probe], prep)
        med = {mode: median_d2(A[mode]) for mode in A}
        attempts, candidates, selections, estimators = [], [], {}, {}
        for model in MODELS:
            selected, rows = select_model(model, cache, attempts)
            candidates.extend(rows)
            selections[model] = {'selected': selected, 'status': 'no_valid_cv_candidate' if selected is None else 'selected'}
            if selected is not None:
                mode = model_mode(model)
                K = kernel(model, A[mode], A[mode], selected, med[mode])
                est = None if K is None else fit_svc(K, ytr, selected['C'], attempts, {'phase': 'refit', 'model': model, 'parameter_id': selected['parameter_id'], 'fold': -1})
                estimators[model] = est
                selections[model]['status'] = 'ready' if est is not None else ('invalid_final_median' if K is None else 'refit_nonconvergence')
                selections[model]['final_gamma'] = None if model == 'q' or med[mode] is None else selected['parameter_value'] / med[mode]
        ktas = {}
        for model in ('q', 'rbf'):
            sel = selections[model]
            ktas[model] = adjusted_kta(kernel(model, Bprobe['mix'], Bprobe['mix'], sel['selected'], med['mix']), y[probe]) if sel['status'] == 'ready' else None
        delta = ktas['q'] - ktas['rbf'] if all(v is not None for v in ktas.values()) else None
        frozen = {'task': task, 'frozen_at': now(), 'study_manifest_sha256': sha(HERE / 'freeze_manifest.json'), 'selections': selections, 'kta': ktas, 'delta_kta': delta, 'predicted_sign': int(np.sign(delta)) if delta is not None else None, 'outer_train_median_d2': med, 'outer_preprocessing_sha256': prep_digest(prep), 'folds': [f['audit'] for f in cache], 'split_file_sha256': sha(split_path)}
        write_json(dest / 'predictions_frozen.json', frozen)
        write_csv(dest / 'candidate_diagnostics.csv', candidates)
        write_csv(dest / 'fit_attempts.csv', attempts)
        # Test feature transformation, prediction, and labels are first used here.
        Btest = apply_preprocessor(X[test], prep)
        ba, predictions = {}, {'y_test': y[test], 'test_indices': test}
        for model in MODELS:
            est = estimators.get(model)
            if est is None:
                ba[model] = None
                continue
            mode = model_mode(model)
            pred = est.predict(kernel(model, Btest[mode], A[mode], selections[model]['selected'], med[mode]))
            predictions[model] = pred
            ba[model] = float(balanced_accuracy_score(y[test], pred))
        np.savez_compressed(dest / 'test_predictions.npz', **predictions)
        result = {**task, 'finished_at': now(), 'seconds': time.perf_counter() - started, **{f'ba_{k}': v for k, v in ba.items()}, 'delta_kta': delta, **evaluate_agreement(ba['q'], ba['rbf'], delta), 'candidates': len(candidates), 'censored_candidates': sum(not r['valid'] for r in candidates), 'failed_fit_attempts': sum(not r['converged'] for r in attempts), 'refit_unavailable': sum(selections[m]['status'] != 'ready' for m in MODELS), 'aux_unavailable': sum(ba[m] is None for m in ('rbf_z', 'rbf_full')), 'predictions_frozen_sha256': sha(dest / 'predictions_frozen.json')}
        write_json(dest / 'result.json', result)
        write_json(dest / 'progress.json', {'status': 'complete', 'finished': now(), 'seconds': result['seconds']})
        return {'id': task['id'], 'status': 'complete', 'seconds': result['seconds']}
    except Exception as exc:
        import traceback
        write_json(dest / 'progress.json', {'status': 'error', 'time': now(), 'error': repr(exc), 'traceback': traceback.format_exc()})
        raise


def freeze():
    path = HERE / 'freeze_manifest.json'
    if path.exists():
        raise RuntimeError('Already frozen; do not overwrite.')
    checks = read_json(HERE / 'checks.json')
    assert checks['passed']
    required = [HERE / f for f in ('study.py', 'check_study.py', 'summarize.py', 'protocol.txt', 'tasks.json', 'prepared_stats.json', 'source_provenance.json', 'split_audit.json', 'checks.json')]
    required += list((HERE / 'splits').glob('*.npz'))
    required += list((HERE / 'prepared').glob('*/*.npy'))
    files = {str(p.relative_to(HERE)).replace('\\', '/'): sha(p) for p in required}
    write_json(path, {'frozen_at': now(), 'status': 'frozen_before_corrected_test_results', 'files': files, 'versions': {'python': sys.version, 'platform': platform.platform(), 'numpy': np.__version__, 'scipy': scipy.__version__, 'sklearn': sklearn.__version__, 'pandas': pd.__version__}, 'config': {'C': CS, 'quantum_scales': SCALES, 'rbf_multipliers': MULTS, 'sizes': SIZES, 'variants': VARIANTS, 'seed_base': SEED_BASE, 'splits': 10, 'tol': TOL, 'max_iter': MAX_ITER, 'micro_gap': MICRO_GAP, 'kta_primary_zero': 0, 'kta_secondary_threshold': KTA_SECONDARY}})
    print('Frozen', path, flush=True)


def run(workers, pilot=False):
    manifest = read_json(HERE / 'freeze_manifest.json')
    for rel, expected in manifest['files'].items():
        assert sha(HERE / rel) == expected, f'Frozen file changed: {rel}'
    tasks = read_json(HERE / 'tasks.json')
    if pilot:
        tasks = [t for t in tasks if t['split'] == 0 and t['n'] == 800]
    pending = [t for t in tasks if not (HERE / 'runs' / t['id'] / 'result.json').exists()]
    start = time.perf_counter()
    print(f'RUN {len(pending)} pending of {len(tasks)} tasks; {workers} workers', flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(condition, t): t for t in pending}
        for i, f in enumerate(as_completed(futures), 1):
            value = f.result()
            print(json.dumps({'done_this_run': i, 'pending_initial': len(pending), **value}), flush=True)
            write_json(HERE / 'execution_progress.json', {'updated': now(), 'pilot': pilot, 'completed_this_run': i, 'pending_initial': len(pending), 'elapsed_seconds': time.perf_counter() - start})
    write_json(HERE / ('pilot_timing.json' if pilot else 'execution_complete.json'), {'completed_at': now(), 'workers': workers, 'elapsed_seconds': time.perf_counter() - start, 'tasks_in_scope': len(tasks), 'tasks_run': len(pending)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['prepare', 'freeze', 'run'])
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare()
    elif args.command == 'freeze':
        freeze()
    else:
        run(args.workers, args.pilot)
