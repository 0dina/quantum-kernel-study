"""Real-data validation v2 (fold-wise preprocessing, matched inputs, explicit denominators).

Modes: "mix" = PCA(4)->MinMax (primary, used by both quantum and RBF);
       "z"   = PCA(4)->StandardScaler (baseline);  "full" = StandardScaler(all features).

Usage:
  QK_SPLITS=1 python diagnostics/real_data_experiment_v2.py --stage freeze --name phishing
  QK_SPLITS=1 python diagnostics/real_data_experiment_v2.py --stage evaluate --name phishing
"""

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import balanced_accuracy_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

from prepare_real_data import load_raw

ROOT = REPO / "data" / "real"
C_GRID = [.001, .01, .1, 1., 10., 100., 1000.]
Q_SCALES = [.001953125, .00390625, .0078125, .015625, .03125, .0625, .125, .25, .5, 1., 2., 4.]
C_MULTS = [0.25, 0.5, 1., 2., 4.]
TOL, MAX_ITER = 1e-3, 1_000_000
N_TRAIN, N_PROBE, N_TEST = [250, 500, 800], 200, 600
SEED_BASE, MICRO_GAP = 20261127, 0.001
SPLITS = range(int(os.environ.get("QK_SPLITS", "10")))


# ---------- preprocessing ----------
def fit_transform(mode, Xf):
    sc = StandardScaler().fit(Xf)
    Z = sc.transform(Xf)
    if mode == "full":
        return Z, {"mode": "full", "sc": sc}
    pca = PCA(4, random_state=0).fit(Z)
    P = pca.transform(Z)
    if mode == "z":
        zs = StandardScaler().fit(P)
        return zs.transform(P), {"mode": "z", "sc": sc, "pca": pca, "zs": zs}
    mm = MinMaxScaler().fit(P)
    return mm.transform(P), {"mode": "mix", "sc": sc, "pca": pca, "mm": mm}


def transform(A, prep):
    if prep["mode"] == "full":
        return prep["sc"].transform(A)
    P = prep["pca"].transform(prep["sc"].transform(A))
    return prep["zs"].transform(P) if prep["mode"] == "z" else prep["mm"].transform(P)


# ---------- kernels ----------
def kernel(kind, A, B, param):
    if kind == "q":
        from platforms.cpu_backend import zz_states
        Sa, Sb = zz_states(A, param["scale"], 2), zz_states(B, param["scale"], 2)
        return np.clip(np.abs(Sa.conj() @ Sb.T) ** 2, 0.0, 1.0)
    return rbf_kernel(A, B, gamma=param["gamma"])


def median_d2(A, cap=1500):
    if len(A) > cap:
        A = A[np.random.default_rng(0).choice(len(A), cap, replace=False)]
    d2 = ((A[:, None, :] - A[None, :, :]) ** 2).sum(-1)
    return float(np.median(d2[np.triu_indices(len(A), 1)]))


def fit_conv(C, K, y):
    for shrinking in (False, True):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            est = SVC(C=C, kernel="precomputed", class_weight="balanced", tol=TOL,
                      max_iter=MAX_ITER, shrinking=shrinking).fit(K, y)
        if est.fit_status_ == 0 and not any(issubclass(w.category, ConvergenceWarning) for w in caught):
            return est
    raise RuntimeError("no convergence")


# ---------- data ----------
def class_counts(n, p):
    pos = int(round(n * p))
    return pos, n - pos


def split(y, seed):
    rng = np.random.default_rng(seed)
    p = float(y.mean())
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    rng.shuffle(pos); rng.shuffle(neg)
    trp, trn = class_counts(max(N_TRAIN), p)
    prp, prn = class_counts(N_PROBE, p)
    tep, ten = class_counts(N_TEST, p)
    tr = np.concatenate([pos[:trp], neg[:trn]])
    probe = np.concatenate([pos[trp:trp + prp], neg[trn:trn + prn]])
    test = np.concatenate([pos[trp + prp:trp + prp + tep], neg[trn + prn:trn + prn + ten]])
    return tr, probe, test


def train_subset(tr, y, n):
    tp, tn = class_counts(n, float(y[tr].mean()))
    return np.concatenate([tr[y[tr] == 1][:tp], tr[y[tr] == 0][:tn]])


# ---------- selection ----------
def select(mode, Xtr, ytr, folds, kind, params):
    best = None
    for C in C_GRID:
        for pid, param in enumerate(params):
            scores = []
            try:
                for tr, va in folds:
                    A, prep = fit_transform(mode, Xtr[tr])
                    B = transform(Xtr[va], prep)
                    est = fit_conv(C, kernel(kind, A, A, param), ytr[tr])
                    scores.append(balanced_accuracy_score(ytr[va], est.predict(kernel(kind, B, A, param))))
            except RuntimeError:
                continue
            cv = float(np.mean(scores))
            if best is None or cv > best["cv_ba"] + 1e-12:
                best = dict(C=C, parameter_id=pid, cv_ba=cv)
    if best is None:
        raise RuntimeError(f"no converged candidate ({mode},{kind},n={len(ytr)})")
    return best


def grids(mode, Xtr):
    A, _ = fit_transform(mode, Xtr)
    med = median_d2(A)
    return [dict(gamma=c / med) for c in C_MULTS], med


def kta(K, y):
    yc = 2 * y.astype(float) - 1
    yc -= yc.mean()
    Kc = K - K.mean(0)[None, :] - K.mean(1)[:, None] + K.mean()
    den = np.linalg.norm(Kc, "fro") * (yc @ yc)
    raw = float(yc @ Kc @ yc / den) if den > 1e-14 else np.nan
    null = float(np.trace(Kc) / ((len(y) - 1) * np.linalg.norm(Kc, "fro")))
    return raw - null


def run(name, stage):
    X, y = load_raw(ROOT, name)
    keep = np.load(ROOT / "prepared" / f"{name}.npz")["keep_idx"]
    X, y = X[keep], y[keep]
    out = ROOT / "runs_v2" / name
    out.mkdir(parents=True, exist_ok=True)
    rows, frozen = [], None
    if stage == "evaluate":
        frozen = json.loads((out / "predictions_frozen.json").read_text(encoding="utf-8"))
    for seed in SPLITS:
        tr, probe, test = split(y, SEED_BASE + seed)
        for n in N_TRAIN:
            trn = train_subset(tr, y, n)
            ytr = y[trn]
            if stage == "freeze":
                folds = list(StratifiedKFold(3, shuffle=True, random_state=seed).split(np.zeros(n), ytr))
                p_q = [dict(scale=s) for s in Q_SCALES]
                p_r, _ = grids("mix", X[trn])
                p_z, _ = grids("z", X[trn])
                p_f, _ = grids("full", X[trn])
                rec = {"q": select("mix", X[trn], ytr, folds, "q", p_q),
                       "rbf": select("mix", X[trn], ytr, folds, "r", p_r),
                       "rbf_z": select("z", X[trn], ytr, folds, "r", p_z),
                       "rbf_full": select("full", X[trn], ytr, folds, "r", p_f)}
                U, prep = fit_transform("mix", X[trn])
                Upr = transform(X[probe], prep)
                sq = p_q[rec["q"]["parameter_id"]]["scale"]
                dq = kta(kernel("q", Upr, Upr, dict(scale=sq)), y[probe])
                dr = kta(kernel("r", Upr, Upr, p_r[rec["rbf"]["parameter_id"]]), y[probe])
                rows.append(dict(dataset=name, split=seed, n=n, selection=rec,
                                 delta_kta=dq - dr, predicted_sign=int(np.sign(dq - dr))))
                print(f"{name} s{seed} n{n} dKTA={dq-dr:+.4f}", flush=True)
            else:
                item = next(r for r in frozen if r["split"] == seed and r["n"] == n)
                rec = item["selection"]
                res = dict(dataset=name, split=seed, n=n, delta_kta=item["delta_kta"],
                           predicted_sign=item["predicted_sign"])
                U, prep = fit_transform("mix", X[trn])
                Ute, Upr = transform(X[test], prep), transform(X[probe], prep)
                try:
                    sq = p_q_s = Q_SCALES[rec["q"]["parameter_id"]]
                    est = fit_conv(rec["q"]["C"], kernel("q", U, U, dict(scale=sq)), ytr)
                    res["ba_q"] = balanced_accuracy_score(y[test], est.predict(kernel("q", Ute, U, dict(scale=sq))))
                except Exception:
                    res["ba_q"] = np.nan
                try:
                    med = median_d2(U)
                    g = C_MULTS[rec["rbf"]["parameter_id"]] / med
                    est = fit_conv(rec["rbf"]["C"], kernel("r", U, U, dict(gamma=g)), ytr)
                    res["ba_rbf"] = balanced_accuracy_score(y[test], est.predict(kernel("r", Ute, U, dict(gamma=g))))
                except Exception:
                    res["ba_rbf"] = np.nan
                for key, mode, idx in (("rbf_z", "z", 0), ("rbf_full", "full", 0)):
                    try:
                        A, prep2 = fit_transform(mode, X[trn])
                        B = transform(X[test], prep2)
                        g = C_MULTS[rec[key]["parameter_id"]] / median_d2(A)
                        est = fit_conv(rec[key]["C"], kernel("r", A, A, dict(gamma=g)), ytr)
                        res["ba_" + key] = balanced_accuracy_score(y[test], est.predict(kernel("r", B, A, dict(gamma=g))))
                    except Exception:
                        res["ba_" + key] = np.nan
                ok = not (np.isnan(res.get("ba_q", np.nan)) or np.isnan(res.get("ba_rbf", np.nan)))
                res["censored_pair"] = int(not ok)
                res["gap"] = (res["ba_q"] - res["ba_rbf"]) if ok else np.nan
                res["undirected"] = int(ok and abs(res["gap"]) < MICRO_GAP)
                res["undirected_pred"] = int(item["predicted_sign"] == 0)
                res["agree"] = int(ok and not res["undirected"] and not res["undirected_pred"]
                                   and np.sign(res["gap"]) == res["predicted_sign"])
                rows.append(res)
    if stage == "freeze":
        (out / "predictions_frozen.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    else:
        df = pd.DataFrame(rows)
        df.to_csv(out / "results.csv", index=False)
        ok = df[(df.censored_pair == 0) & (df.undirected == 0)]
        print(df.groupby("n").agg(valid=("censored_pair", lambda s: int((1 - s).sum())),
                                  undirected=("undirected", "sum"), agree=("agree", "sum")).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["freeze", "evaluate"], required=True)
    ap.add_argument("--name", choices=["phishing", "naticus", "bodmas"], required=True)
    a = ap.parse_args()
    run(a.name, a.stage)
