"""Exact concentration at lambda = 1 on six datasets, against the closed forms.

  python datasets.py DIR     DIR holds the executed notebook folders fmnist/, agnews/, speech/
                             -> six_datasets.csv

Every dataset goes through the notebooks' preprocessing: standardize, then a 16-component
PCA fit on the rows used (1,200 training rows, or all rows when a dataset has fewer).
Identical pairs (distance 0) are dropped from the statistics.
"""
import contextlib
import io
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "week2_notebook"))
from random_inputs import DIMS, batched, haar, ham_states, iqp_one_round_mean_cov, iqp_states, pairs, sqdist  # noqa: E402

ROWS = 1200


def project(x):
    z = StandardScaler().fit_transform(np.asarray(x, float))
    return PCA(n_components=16, svd_solver="full").fit_transform(z)


def notebook_view(folder):
    """Training rows of an executed notebook, already projected by its own code."""
    import matplotlib
    matplotlib.use("Agg")
    import IPython.display
    IPython.display.display = lambda *a, **k: None
    here, g = os.getcwd(), {"__name__": "nb"}
    os.chdir(folder)
    with contextlib.redirect_stdout(io.StringIO()):
        for c in json.load(open("executed.ipynb"))["cells"]:
            if c["cell_type"] == "code":
                exec(compile("".join(c["source"]), "nb", "exec"), g)
                if "final_view" in g:
                    break
    os.chdir(here)
    return g["final_view"][:ROWS], np.asarray(g["y"])[:ROWS]


def builtin(name):
    rng = np.random.default_rng(0)
    if name == "digits":                      # 8x8 handwritten digits, 64 pixels
        d = load_digits()
        rows = rng.choice(len(d.target), ROWS, replace=False)
        return project(d.data[rows]), d.target[rows] % 2
    if name == "breast_cancer":               # 30 tabular cell measurements, 569 rows
        d = load_breast_cancer()
        return project(d.data), d.target
    if name == "synthetic":                   # two isotropic Gaussian classes in 50 dimensions
        u = rng.normal(size=50)
        u /= np.linalg.norm(u)
        y = rng.integers(0, 2, ROWS)
        return project(rng.normal(size=(ROWS, 50)) + np.where(y[:, None] == 1, u, -u)), y
    raise ValueError(name)


def one(task):
    name, x, n = task
    x = x[:, :n]
    keep = sqdist(x).sum(1) > 1e-18
    out = dict(data=name, n=n, points=len(x), identical_pairs=int((~keep).sum()),
               total_variance=float(x.var(0).sum()),
               formula_mean=iqp_one_round_mean_cov(x.var(0)), haar_mean=haar(n)[0], haar_var=haar(n)[1])
    for model, fun, extra in (("IQP", iqp_states, 0), ("Hamiltonian", ham_states, 1)):
        k = pairs(batched(fun, x, 1.0))[keep]
        out[f"{model}_qubits"] = n + extra
        out[f"{model}_mean"] = k.mean()
        out[f"{model}_var"] = k.var()
        out[f"{model}_ratio_5000"] = 5000 * k.var() / (k * (1 - k)).mean()
    return out


if __name__ == "__main__":
    root = Path(sys.argv[1])
    data = {name: notebook_view(root / folder)[0]
            for name, folder in (("Fashion-MNIST", "fmnist"), ("AG News", "agnews"), ("Speech Commands", "speech"))}
    for name, label in (("digits", "Digits"), ("breast_cancer", "Breast cancer"), ("synthetic", "Synthetic")):
        data[label] = builtin(name)[0]
    tasks = [(name, x, n) for n in sorted(DIMS, reverse=True) for name, x in data.items()]
    with Pool(2) as pool:
        rows = pool.map(one, tasks, chunksize=1)
    pd.DataFrame(rows).sort_values(["data", "n"]).to_csv(HERE / "six_datasets.csv", index=False)
