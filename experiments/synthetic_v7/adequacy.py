"""Development-only sufficiency checks. No test-driven main-study selection."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import warnings
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import special as sc_special
from scipy.spatial.distance import cdist
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics.pairwise import linear_kernel, polynomial_kernel, rbf_kernel
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
SCENARIOS = {
    'reference': dict(teacher='original', input='independent_uniform'),
    'teacher_shift': dict(teacher='ryrz_cz_matern32', input='independent_uniform'),
    'input_shift': dict(teacher='original', input='gaussian_copula'),
    'both_shift': dict(teacher='ryrz_cz_matern32', input='gaussian_copula'),
}
STREAM = dict(anchors=101, weights=102, calibration=103, train=104,
              probe=105, test=106, cv=107, checks=108, bootstrap=109)
BASE_C = [.01, .1, 1., 10., 100.]
FULL_C = [.001, *BASE_C, 1000.]
BASE_SCALES = [2.**k for k in range(-8, 2)]
FULL_SCALES = [2.**-9, *BASE_SCALES, 4.]
BASE_GAMMAS = [2.**k for k in range(-6, 7, 2)]
FULL_GAMMAS = [2.**-8, *BASE_GAMMAS, 256.]
TOLS = [1e-3, 1e-4, 1e-5]
MODELS = ['q', 'rbf', 'linear', 'poly']


def protocol():
    return {
        'stage': 'development_preflight', 'version': '7.0.0',
        'development_seeds': [20261125101, 20261125102, 20261125103],
        'development_alphas': [0., .5, 1.],
        'main_master_seed': 20261125110,
        'train_sizes': [250, 500, 800], 'probe_size': 200, 'test_size': 600,
        'C_base': BASE_C, 'C_expanded': FULL_C,
        'q_scales_base': BASE_SCALES, 'q_scales_expanded': FULL_SCALES,
        'rbf_gammas_base': BASE_GAMMAS, 'rbf_gammas_expanded': FULL_GAMMAS,
        'tolerances': TOLS, 'cv_folds': 3, 'main_tolerance': 1e-5,
        'solver_iteration_guard': 1000000,
        'guard_interpretation': 'A fit hitting this resource guard is a failure, never a completed training result.',
        'architecture_grid': [[q, r] for q in [4, 8, 12] for r in [1, 2, 4]],
        'architecture_development_data': 'mixed alpha=0.5 development block, n=800',
        'encoding': 'Same four inputs for all learners; cyclic repetition to 4/8/12 qubits; no extra input information.',
        'primary_learner': {'qubits': 4, 'depth': 2},
        'main_blocks': 60, 'meta_train_blocks': 30,
        'main_scenarios': list(SCENARIOS), 'main_alphas': [0., .25, .5, .75, 1.],
        'interpretation': 'Development diagnostics cannot update a hypothesis verdict or prove generalization.',
        'gate': 'All fits must converge; inspect boundary ties and tolerance sensitivity. No automatic pass based on favorable accuracy.',
        'range_policy': 'Exactly one prespecified expansion; any further change needs a new protocol before main data are generated.',
        'primary_scope': '4-qubit 2-layer conditional synthetic replication. Architecture breadth is a separate supplement.',
        'npu_executed': False,
    }


@lru_cache(maxsize=8)
def bits_and_parity(qubits):
    basis = np.arange(2**qubits)
    bits = ((basis[:, None] >> np.arange(qubits)) & 1).astype(float)
    parity = (bits[:, :-1] != bits[:, 1:]).astype(float)
    return bits, parity


def hadamard_states(states):
    """Normalized Walsh-Hadamard transform without a dense 2^q by 2^q matrix."""
    out = np.array(states, dtype=np.complex128, copy=True)
    width = out.shape[1]
    stride = 1
    while stride < width:
        view = out.reshape(len(out), -1, 2, stride)
        left = view[:, :, 0, :].copy()
        right = view[:, :, 1, :].copy()
        view[:, :, 0, :] = left + right
        view[:, :, 1, :] = left - right
        stride *= 2
    return out / np.sqrt(width)


def states_fast(X, scale, depth=2, qubits=None):
    X = np.asarray(X, float)
    qubits = X.shape[1] if qubits is None else qubits
    encoded = X[:, np.arange(qubits) % X.shape[1]]
    bits, parity = bits_and_parity(qubits)
    angles = np.pi * scale * encoded
    pairs = (np.pi - angles[:, :-1]) * (np.pi - angles[:, 1:])
    phase = np.exp(2j * (angles @ bits.T + pairs @ parity.T))
    state = np.zeros((len(X), 2**qubits), complex)
    state[:, 0] = 1.
    for _ in range(depth):
        state = hadamard_states(state) * phase
    return state


def gram(X, Z, model, param, qubits=4, depth=2):
    if model == 'q':
        a = states_fast(X, param['scale'], depth, qubits)
        b = a if Z is X else states_fast(Z, param['scale'], depth, qubits)
        return np.clip(np.abs(a.conj() @ b.T)**2, 0., 1.)
    if model == 'rbf':
        return rbf_kernel(X, Z, **param)
    if model == 'linear':
        return linear_kernel(X, Z)
    return polynomial_kernel(X, Z, **param)


def candidates(model, expanded=True):
    if model == 'q':
        return [dict(scale=s) for s in (FULL_SCALES if expanded else BASE_SCALES)]
    if model == 'rbf':
        return [dict(gamma=g) for g in (FULL_GAMMAS if expanded else BASE_GAMMAS)]
    if model == 'linear':
        return [{}]
    return [dict(degree=d, gamma=g, coef0=c)
            for d in [2, 3] for g in [.0625, .25, 1.] for c in [0., 1.]]


def ba(y, pred):
    return .5 * (np.mean(pred[y == 0] == 0) + np.mean(pred[y == 1] == 1))


def checked_fit(K, y, C, tol, shrinking=False):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', ConvergenceWarning)
        svc = SVC(C=C, kernel='precomputed', class_weight='balanced',
                  tol=tol, max_iter=1_000_000, shrinking=shrinking).fit(K, y)
    if svc.fit_status_ != 0 or any(issubclass(w.category, ConvergenceWarning) for w in caught):
        raise RuntimeError(f'SVC did not converge: n={len(y)}, C={C}, tol={tol}, shrinking={shrinking}, iterations={svc.n_iter_.tolist()}. '
                           'Keep this failure; do not silently discard the candidate.')
    return svc


def search(bank, y, folds, params, tol):
    rows = []
    for C in FULL_C:
        for pid, K in enumerate(bank):
            scores, iterations = [], []
            for tr, va in folds:
                fit = checked_fit(K[np.ix_(tr, tr)], y[tr], C, tol)
                scores.append(ba(y[va], fit.predict(K[np.ix_(va, tr)])))
                iterations.append(int(np.max(fit.n_iter_)))
            rows.append(dict(C=C, parameter_id=pid, cv_ba=float(np.mean(scores)),
                             cv_sd=float(np.std(scores)), max_iterations=max(iterations),
                             all_converged=True, tol=tol, **params[pid]))
    return rows


def choose(rows, model, expanded):
    allowed = candidates(model, expanded)
    keys = ('scale', 'gamma', 'degree', 'coef0')
    valid = [r for r in rows if r['C'] in (FULL_C if expanded else BASE_C)
             and {k: r[k] for k in keys if k in r} in allowed]
    top = max(r['cv_ba'] for r in valid)
    ties = [r for r in valid if r['cv_ba'] >= top - 1e-12]
    selected = dict(ties[0])
    selected['tied_best_candidates'] = len(ties)
    cs = FULL_C if expanded else BASE_C
    def at_boundary(r):
        if r['C'] in [cs[0], cs[-1]]:
            return True
        if model == 'q':
            scales = FULL_SCALES if expanded else BASE_SCALES
            return r['scale'] in [scales[0], scales[-1]]
        if model == 'rbf':
            gammas = FULL_GAMMAS if expanded else BASE_GAMMAS
            return r['gamma'] in [gammas[0], gammas[-1]]
        return False
    selected['selected_on_boundary'] = at_boundary(selected)
    selected['all_best_candidates_on_boundary'] = all(at_boundary(r) for r in ties)
    return selected


def make_development_data(seed, alpha, dest):
    config = json.loads((ROOT / 'base_config.json').read_text())
    config.update(master_seed=seed, train_sizes=[250, 500, 800], alphas=[alpha])
    env = dict(np=np, hashlib=hashlib, CFG=config, STREAM=STREAM,
               SCENARIOS=SCENARIOS, sc_special=sc_special, cdist=cdist, rbf_kernel=rbf_kernel)
    exec(compile((ROOT / 'legacy_generator_functions.py').read_text(encoding='utf-8'),
                 'legacy_generator_functions.py', 'exec'), env)
    teacher = env['teacher_setup'](0, 'reference')
    data = {}
    for part, count in [('train', 800), ('probe', 200), ('test', 600)]:
        pool = env['select_pool'](0, part, count, teacher)
        ids = pool['selected'][0]['matched']
        data[part + '_X'] = pool['X'][ids]
        data[part + '_y'] = (pool['scores'][ids, 0] >= 0).astype(int)
        data[part + '_margin'] = pool['margins'][ids, 0]
        assert data[part + '_y'].mean() == .5
        for n in ([250, 500, 800] if part == 'train' else [count]):
            assert data[part + '_y'][:n].mean() == .5
    data['targets'] = teacher['targets']
    np.savez_compressed(dest, **data)
    return data


def run_case(index, run_dir):
    """Three tolerances and two prespecified search ranges on the same CV folds."""
    with threadpool_limits(limits=1):
        p = protocol()
        seed, alpha = p['development_seeds'][index], p['development_alphas'][index]
        data = make_development_data(seed, alpha, run_dir / f'development_{index}.npz')
        X, y = data['train_X'], data['train_y']
        Xt, yt = data['test_X'], data['test_y']
        Xp, yp = data['probe_X'], data['probe_y']
        records, candidate_rows, predictions = [], [], {}
        for model in MODELS:
            params = candidates(model)
            started = time.perf_counter()
            bank = [gram(X, X, model, par) for par in params]
            for n in p['train_sizes']:
                fold_seed = int(np.random.default_rng(np.random.SeedSequence([seed, n, 107])).integers(2**31 - 1))
                folds = list(StratifiedKFold(3, shuffle=True, random_state=fold_seed).split(X[:n], y[:n]))
                for tol in TOLS:
                    rows = search([k[:n, :n] for k in bank], y[:n], folds, params, tol)
                    candidate_rows.extend(dict(development_case=index, alpha=alpha, n=n, model=model, **r) for r in rows)
                    for expanded in [False, True]:
                        selected = choose(rows, model, expanded)
                        pid = selected['parameter_id']
                        fit = checked_fit(bank[pid][:n, :n], y[:n], selected['C'], tol)
                        pred = fit.predict(gram(Xt, X[:n], model, params[pid]))
                        predictions[f'{model}_{n}_{tol}_{expanded}'] = pred
                        Kp = gram(Xp, Xp, model, params[pid])
                        yc = 2 * yp.astype(float) - 1
                        kc = Kp - Kp.mean(0, keepdims=True) - Kp.mean(1, keepdims=True) + Kp.mean()
                        norm = np.linalg.norm(kc)
                        kta = float(yc @ kc @ yc / (norm * (yc @ yc)) - np.trace(kc) / ((len(yp) - 1) * norm))
                        records.append(dict(development_case=index, alpha=alpha, n=n, model=model,
                                            policy='expanded' if expanded else 'base',
                                            development_ba=ba(yt, pred), selected_probe_kta=kta,
                                            final_iterations=int(np.max(fit.n_iter_)), **selected))
            print(f'development {index}, {model}: {time.perf_counter()-started:.1f}s', flush=True)
        frame = pd.DataFrame(records)
        frame.to_csv(run_dir / f'development_{index}_selected.csv', index=False)
        pd.DataFrame(candidate_rows).to_csv(run_dir / f'development_{index}_candidates.csv', index=False)
        np.savez_compressed(run_dir / f'development_{index}_predictions.npz', **predictions)
        return records


def architecture_case(q, depth, run_dir):
    with threadpool_limits(limits=1):
        data = np.load(run_dir / 'development_1.npz')
        X, y = data['train_X'], data['train_y']
        Xt, yt = data['test_X'], data['test_y']
        params = candidates('q')
        # Use the same folds as the mixed development block at n=800.
        fold_seed = int(np.random.default_rng(np.random.SeedSequence([20261125102,800,107])).integers(2**31-1))
        folds = list(StratifiedKFold(3, shuffle=True, random_state=fold_seed).split(X, y))
        started = time.perf_counter()
        bank = [gram(X, X, 'q', p, q, depth) for p in params]
        rows = search(bank, y, folds, params, 1e-5)
        choice = choose(rows, 'q', True)
        pid = choice['parameter_id']
        fit = checked_fit(bank[pid], y, choice['C'], 1e-5)
        pred = fit.predict(gram(Xt, X, 'q', params[pid], q, depth))
        row = dict(qubits=q, depth=depth, n=len(X), development_ba=ba(yt, pred),
                   seconds=time.perf_counter()-started, **choice)
        pd.DataFrame(rows).to_csv(run_dir / f'architecture_q{q}_r{depth}_candidates.csv', index=False)
        print(f'architecture q={q}, depth={depth}: {row["seconds"]:.1f}s', flush=True)
        return row


def implementation_checks():
    from qiskit.circuit.library import zz_feature_map
    from qiskit.quantum_info import Statevector
    rng = np.random.default_rng(20261125100)
    rows = []
    with threadpool_limits(limits=1):
        for q in [4, 8, 12]:
            for depth in [1, 2, 4]:
                X = rng.uniform(-1, 1, (3, 4))
                encoded = X[:, np.arange(q) % 4]
                circuit = zz_feature_map(q, reps=depth, entanglement='linear')
                for scale in [FULL_SCALES[0], .5, FULL_SCALES[-1]]:
                    reference = np.array([Statevector.from_instruction(circuit.assign_parameters(np.pi * scale * x)).data for x in encoded])
                    K = np.abs(reference.conj() @ reference.T)**2
                    actual = gram(X, X, 'q', {'scale':scale}, q, depth)
                    error = float(np.max(np.abs(K-actual)))
                    assert error < 1e-10, (q, depth, scale, error)
                    rows.append(dict(qubits=q, depth=depth, scale=scale, max_abs_error=error))
        # Check the exact old NumPy path, including high-dimensional transform ordering.
        X = rng.uniform(-1, 1, (5, 4))
        env = dict(np=np, CFG={'reps':2})
        source = (ROOT/'legacy_generator_functions.py').read_text(encoding='utf-8')
        exec(compile(source, 'legacy_generator_functions.py', 'exec'), env)
        old = env['fidelity_gram'](env['zz_states'](X,.5))
        assert np.max(abs(old-gram(X,X,'q',{'scale':.5}))) < 1e-12
    return rows


def summarize(run_dir, elapsed):
    df = pd.read_csv(run_dir/'selected.csv')
    keys = ['development_case', 'model', 'n', 'policy']
    loose = df[df.tol.eq(1e-3)].set_index(keys)
    tight = df[df.tol.eq(1e-5)].set_index(keys)
    delta = (tight.development_ba-loose.development_ba).abs()
    cv_delta = (tight.cv_ba-loose.cv_ba).abs()
    base = df[(df.policy=='base') & df.tol.eq(1e-5)].set_index(['development_case','model','n'])
    expanded = df[(df.policy=='expanded') & df.tol.eq(1e-5)].set_index(['development_case','model','n'])
    change = expanded.cv_ba-base.cv_ba
    selected_changed = (loose.C != tight.C) | (loose.parameter_id != tight.parameter_id)
    result = dict(stage='development_only', elapsed_seconds=elapsed,
                  all_checked_fits_converged=True,
                  max_abs_development_ba_change_tol_1e3_to_1e5=float(delta.max()),
                  max_abs_cv_ba_change_tol_1e3_to_1e5=float(cv_delta.max()),
                  tolerance_selected_candidate_changes=int(selected_changed.sum()),
                  tolerance_comparisons=len(delta),
                  expanded_range_max_cv_gain=float(change.max()),
                  expanded_range_mean_cv_gain=float(change.mean()),
                  expanded_all_best_candidates_on_boundary=int(expanded.all_best_candidates_on_boundary.sum()),
                  expanded_comparisons=len(expanded),
                  generalization_established=False, main_executed=False, npu_executed=False,
                  conclusion='Inspect residual sensitivity; this development check is not a paper result or a proof that the search is exhaustive.')
    (run_dir/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result


def _run_preflight(n_jobs=3):
    p = protocol()
    excluded = set(json.loads((ROOT/'seed_exclusions.json').read_text()))
    assert not excluded.intersection(p['development_seeds']+[p['main_master_seed'],20261125100,20261125104])
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    run_dir = ROOT/'preflight_runs'/stamp
    run_dir.mkdir(parents=True,exist_ok=False)
    p['source_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (run_dir/'protocol_before_sampling.json').write_text(json.dumps(p,indent=2),encoding='utf-8')
    started = time.perf_counter()
    checks = implementation_checks()
    (run_dir/'implementation_checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    print(f'Implementation: {len(checks)} Qiskit comparisons passed. Run: {run_dir}',flush=True)
    records = Parallel(n_jobs=n_jobs, backend='loky', inner_max_num_threads=1)(
        delayed(run_case)(i,run_dir) for i in range(3))
    pd.DataFrame([r for group in records for r in group]).to_csv(run_dir/'selected.csv',index=False)
    architecture = Parallel(n_jobs=n_jobs, backend='loky', inner_max_num_threads=1)(
        delayed(architecture_case)(q,r,run_dir) for q,r in p['architecture_grid'])
    pd.DataFrame(architecture).to_csv(run_dir/'architecture.csv',index=False)
    result = summarize(run_dir,time.perf_counter()-started)
    (ROOT/'latest_preflight.json').write_text(json.dumps({'run_dir':str(run_dir.resolve()),**result},indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)
    return result


def run_preflight(n_jobs=3):
    try:
        return _run_preflight(n_jobs=n_jobs)
    except Exception as error:
        failure = dict(stage='preflight_failed', main_ready=False,
                       all_checked_fits_converged=False,
                       error_type=type(error).__name__, error=str(error),
                       main_executed=False, npu_executed=False,
                       interpretation='Failure is preserved. No hypothesis or generalization verdict may be drawn.')
        (ROOT/'latest_preflight.json').write_text(json.dumps(failure,indent=2),encoding='utf-8')
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--jobs',type=int,default=3)
    args = parser.parse_args()
    # Import under a stable module name: Windows worker processes must be able
    # to resolve the cached transform helper instead of looking in __main__.
    from adequacy import run_preflight as entry_point
    entry_point(max(1,min(args.jobs,6)))
