"""Week 3 bandwidth sweep with features rescaled to [0, pi].

  python pipeline.py DATASET DIR     DATASET in {fmnist, agnews, speech, digits, breast_cancer,
                                     synthetic}; DIR holds the executed
                                     notebook folders. Writes results/<DATASET>/*.csv

Same data, splits and folds as the Week 2 notebooks. Preprocessing, fit on training rows only:
standardize -> 16-component PCA -> min-max to [0, pi] per component.
Models: IQP and Hamiltonian quantum kernels (exact and 5,000 shots), and classical SVMs with
RBF, Laplacian and linear kernels. Every (model, n, lambda or gamma) is scored by five-fold CV
over C, refit on all training rows and tested once, so the full bandwidth grid has test scores;
the CV-selected setting is the reported model.
"""
import contextlib
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.spatial.distance import cdist
from scipy.stats import binomtest
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

HERE = Path(__file__).resolve().parent
DIMS = tuple(range(2, 17, 2))
LAMBDAS = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
GAMMAS = tuple(np.round(np.logspace(-4, 1, 11), 6))
CS = (.006, .015, .03, .0625, .125, .25, .5, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
SHOTS, SEED = 5000, 42
RAW = {"fmnist": ("X", "X_test"), "agnews": ("F", "F_test"), "speech": ("F", "F_test")}


def load(name, root):
    """Raw features, labels, folds and the accelerated fidelity code of one executed notebook."""
    import matplotlib
    matplotlib.use("Agg")
    import IPython.display
    IPython.display.display = lambda *a, **k: None
    g = {"__name__": "nb"}
    os.chdir(Path(root) / name)
    with contextlib.redirect_stdout(io.StringIO()):
        for c in json.load(open("executed.ipynb"))["cells"]:
            if c["cell_type"] == "code":
                exec(compile("".join(c["source"]), "nb", "exec"), g)
                if "final_view" in g and "fidelity_matrix" in g:
                    break
    # stay in the notebook folder: its kernel code uses relative cache paths
    a, b = RAW[name]
    return dict(train=np.asarray(g[a], float), test=np.asarray(g[b], float), y=np.asarray(g["y"]),
                y_test=np.asarray(g["y_test"]), folds=g["FOLDS"], fidelity=g["fidelity_matrix"],
                folder=Path(root) / name)


def load_builtin(name, root):
    """scikit-learn datasets (nothing downloaded): stratified 1,200/200 split (breast cancer 469/100)."""
    from sklearn.datasets import load_breast_cancer, load_digits
    from sklearn.model_selection import StratifiedKFold, train_test_split
    rng = np.random.default_rng(0)
    if name == "digits":                       # 8x8 handwritten digits; even vs odd
        b = load_digits()
        rows = rng.choice(len(b.target), 1400, replace=False)
        X, y = b.data[rows], b.target[rows] % 2
    elif name == "breast_cancer":              # 30 tabular measurements, 569 samples
        b = load_breast_cancer()
        X, y = b.data, b.target
    elif name == "synthetic":                  # two isotropic Gaussian classes in 50 dimensions
        u = rng.normal(size=50)
        u /= np.linalg.norm(u)
        y = rng.integers(0, 2, 1400)
        X = rng.normal(size=(1400, 50)) + np.where(y[:, None] == 1, u, -u)
    else:
        raise ValueError(name)
    test_size = 100 if name == "breast_cancer" else 200
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, stratify=y, random_state=SEED)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xtr, ytr))
    k = load("fmnist", root)                   # borrow the accelerated fidelity code
    work = Path(root) / "builtin"
    work.mkdir(exist_ok=True)
    os.chdir(work)
    return dict(train=Xtr, test=Xte, y=ytr, y_test=yte, folds=folds, fidelity=k["fidelity"], folder=work)


def project(train, other):
    """Standardize -> PCA(16) -> [0, pi], every step fit on the training rows."""
    s = StandardScaler().fit(train)
    p = PCA(n_components=16, svd_solver="full").fit(s.transform(train))
    a, b = p.transform(s.transform(train)), p.transform(s.transform(other))
    m = MinMaxScaler(feature_range=(0, np.pi)).fit(a)
    return m.transform(a), m.transform(b)


def psd(K):
    w, U = eigh((K + K.T) / 2)
    A = (U * np.maximum(w, 0)) @ U.T
    return (A + A.T) / 2


def sample(K, L, key):
    """Binomial 5,000-shot estimates of every off-diagonal training entry and every test entry."""
    import hashlib
    r = np.random.default_rng(int.from_bytes(hashlib.sha256(repr(key).encode()).digest()[:8], "little"))
    i, j = np.tril_indices(len(K), -1)
    A = np.eye(len(K))
    A[i, j] = A[j, i] = r.binomial(SHOTS, np.clip(K[i, j], 0, 1)) / SHOTS
    return psd(A), r.binomial(SHOTS, np.clip(L, 0, 1)) / SHOTS


def classical(model, a, b, gamma):
    if model == "RBF":
        return np.exp(-gamma * cdist(a, a, "sqeuclidean")), np.exp(-gamma * cdist(b, a, "sqeuclidean"))
    if model == "Laplacian":
        return np.exp(-gamma * cdist(a, a, "cityblock")), np.exp(-gamma * cdist(b, a, "cityblock"))
    return a @ a.T, b @ a.T                                   # linear


def fit_scores(K, L, y_tr, y_te):
    """Correct counts for every C."""
    out = []
    for c in CS:
        svc = SVC(C=float(c), kernel="precomputed").fit(K, y_tr)
        out.append(svc.predict(L))
    return [int((p == y_te).sum()) for p in out], out


def main(name, root):
    d = load(name, root) if name in RAW else load_builtin(name, root)
    out = HERE / "results" / name
    out.mkdir(parents=True, exist_ok=True)
    views = [project(d["train"][tr], d["train"][va]) for tr, va in d["folds"]]
    final = project(d["train"], d["test"])
    y, yt = d["y"], d["y_test"]
    np.savez(out / "views.npz", final_train=final[0], final_test=final[1])
    cv_rows, test_rows, conc_rows, preds, lam1 = [], [], [], {}, {}

    def run(model, n, scale, make):
        """make(points_a, points_b) -> (K_aa, K_ba); scores CV folds and the final split."""
        conds = ("exact", "5000") if model in ("IQP", "Hamiltonian") else ("exact",)
        correct = {c: np.zeros(len(CS), int) for c in conds}
        for f, ((tr, va), (a, b)) in enumerate(zip(d["folds"], views)):
            K, L = make(a[:, :n], b[:, :n])
            for c in conds:
                A, B = (K, L) if c == "exact" else sample(K, L, (name, model, n, scale, f))
                correct[c] += np.array(fit_scores(A, B, y[tr], y[va])[0])
        K, L = make(final[0][:, :n], final[1][:, :n])
        if model in ("IQP", "Hamiltonian"):
            off = K[np.tril_indices(len(K), -1)]
            conc_rows.append(dict(model=model, n=n, qubits=n + (model == "Hamiltonian"), scale=scale,
                                  off_mean=off.mean(), off_var=off.var(), shot_factor=np.mean(off * (1 - off)),
                                  spread_over_floor=SHOTS * off.var() / np.mean(off * (1 - off))))
            if scale == 1.0:
                lam1[f"{model}_{n}"] = K.astype(np.float32)
        for c in conds:
            A, B = (K, L) if c == "exact" else sample(K, L, (name, model, n, scale, "final"))
            k = int(np.argmax(correct[c]))            # first maximum = smallest C
            counts, p = fit_scores(A, B, y, yt)
            for ci, cc in enumerate(CS):
                cv_rows.append(dict(model=model, n=n, scale=scale, condition=c, C=cc, cv_correct=int(correct[c][ci])))
            test_rows.append(dict(model=model, n=n, qubits=(n + (model == "Hamiltonian")) if model in ("IQP", "Hamiltonian") else 0,
                                  scale=scale, condition=c, C=CS[k], cv_accuracy=correct[c][k] / len(y),
                                  test_accuracy=counts[k] / len(yt)))
            preds[f"{model}|{n}|{scale}|{c}"] = p[k]

    for n in DIMS:
        for lam in LAMBDAS:
            for model in ("IQP", "Hamiltonian"):
                run(model, n, lam, lambda a, b, m=model, l=lam: blocks_q(d, m, l, a, b))
        for model in ("RBF", "Laplacian"):
            for g in GAMMAS:
                run(model, n, g, lambda a, b, m=model, g=g: classical(m, a, b, g))
        run("Linear", n, 0.0, lambda a, b: classical("Linear", a, b, 0))
        pd.DataFrame(test_rows).to_csv(out / "grid_test.csv", index=False)   # progress checkpoint
        print(name, "n =", n, "done", flush=True)

    pd.DataFrame(cv_rows).to_csv(out / "cv_grid.csv", index=False)
    test = pd.DataFrame(test_rows)
    test.to_csv(out / "grid_test.csv", index=False)
    pd.DataFrame(conc_rows).to_csv(out / "concentration.csv", index=False)
    np.savez_compressed(out / "lambda1_train_grams.npz", **lam1)
    np.savez_compressed(out / "predictions.npz", **preds)

    # Selection: highest CV accuracy, ties to the smaller scale, then (already) the smaller C.
    best = (test.sort_values(["cv_accuracy", "scale"], ascending=[False, True])
            .drop_duplicates(["model", "n", "condition"]).sort_values(["model", "condition", "n"]))
    best.to_csv(out / "selected.csv", index=False)

    rows = []
    sel16 = best[best.n == 16]
    for r in sel16[sel16.model.isin(["IQP", "Hamiltonian"])].itertuples():
        right = preds[f"{r.model}|16|{r.scale}|{r.condition}"] == yt
        c = next(x for x in conc_rows if x["model"] == r.model and x["n"] == 16 and x["scale"] == r.scale)
        row = dict(model=r.model, condition=r.condition, scale=r.scale, C=r.C, test_accuracy=r.test_accuracy,
                   p_chance=binomtest(int(right.sum()), len(right), .5, alternative="greater").pvalue,
                   spread_over_floor=c["spread_over_floor"])
        for ref in ("RBF", "Laplacian", "Linear"):
            q = sel16[(sel16.model == ref) & (sel16.condition == "exact")].iloc[0]
            other = preds[f"{ref}|16|{q.scale}|exact"] == yt
            a, b = int((right & ~other).sum()), int((~right & other).sum())
            row[f"{ref}_accuracy"] = q.test_accuracy
            row[f"{ref}_only_quantum"], row[f"{ref}_only_classical"] = a, b
            row[f"{ref}_p"] = 1.0 if a + b == 0 else binomtest(a, a + b, .5).pvalue
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "formal_tests.csv", index=False)
    print(name, "finished", flush=True)


def blocks_q(d, model, lam, a, b):
    G = d["fidelity"](np.vstack([a, b]), model, lam)
    m = len(a)
    return np.ascontiguousarray(G[:m, :m]), np.ascontiguousarray(G[m:, :m])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
