"""Final-model hardware run: test accuracy of the selected IQP models on IBM hardware.

  python hardware_final.py prepare DIR   subsets, circuits, transpile, preflight (no QPU)
  python hardware_final.py submit --yes  ONE SamplerV2 job (USES QPU TIME; refuses if a job exists)
  python hardware_final.py collect       fetch counts
  python hardware_final.py analyze       hardware_final_summary.csv

For each main dataset: the IQP model selected by five-fold CV under 5,000 shots at n = 4
([0, pi] features, report/week3/results/<d>/selected.csv), on a stratified subset of 16 training
and 16 test points. Circuits: 120 training pairs, 256 test-by-train entries and 8 diagonal
circuits per dataset, 500 shots each. Exact, ideal-shot, noise-model and hardware kernels are
all scored with the same SVM protocol (C chosen by leave-one-out on the 16 training points),
next to RBF, Laplacian and linear SVMs on the same points.
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from qiskit import qpy, transpile
from qiskit_aer import AerSimulator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from hardware import kernel_circuit, now, service_backend, zero_frequency  # noqa: E402
from pipeline import CS, classical, load, project  # noqa: E402
sys.path.insert(0, str(HERE.parent / "week2_notebook"))
from random_inputs import iqp_states  # noqa: E402

OUT = HERE / "hardware_final"
DATASETS = (("Fashion-MNIST", "fmnist"), ("AG News", "agnews"), ("Speech Commands", "speech"))
N, PER_CLASS, DIAG, SHOTS, SEED = 4, 8, 8, 500, 7
MAX_SECONDS = 240
# 29 Nov 2026 job, same device: 450 circuits x 1,000 shots, 131.7 s execution, 125 s charged.
SEC_PER_SHOT, SEC_PER_CIRCUIT = 125 / (450 * 1000), 0.0


def subsets(y, rng):
    return np.sort(np.concatenate([rng.choice(np.flatnonzero(y == c), PER_CLASS, replace=False)
                                   for c in np.unique(y)]))


def prepare(root):
    rows, logical, meta = [], [], {}
    for name, key in DATASETS:
        d = load(key, root)
        tr, te = project(d["train"], d["test"])
        stored = np.load(HERE / "results" / key / "views.npz")
        assert np.allclose(tr, stored["final_train"]) and np.allclose(te, stored["final_test"]), key
        sel = pd.read_csv(HERE / "results" / key / "selected.csv")
        pick = lambda m, c="exact": sel[(sel.model == m) & (sel.n == N) & (sel.condition == c)].iloc[0]
        q = pick("IQP", "5000")
        rng = np.random.default_rng(SEED)
        itr, ite = subsets(d["y"], rng), subsets(d["y_test"], rng)
        a, b = tr[itr, :N], te[ite, :N]
        lam = float(q.scale)
        sa, sb = iqp_states(a, lam), iqp_states(b, lam)
        Kaa, Kba = abs(sa.conj() @ sa.T) ** 2, abs(sb.conj() @ sa.T) ** 2
        meta[name] = dict(key=key, lam=lam, C_cv=float(q.C), train_rows=itr.tolist(), test_rows=ite.tolist(),
                          y_train=d["y"][itr].tolist(), y_test=d["y_test"][ite].tolist(),
                          rbf_gamma=float(pick("RBF").scale), lap_gamma=float(pick("Laplacian").scale),
                          x_train=a.tolist(), x_test=b.tolist())
        entries = ([("train", i, j, Kaa[i, j]) for i, j in combinations(range(len(a)), 2)]
                   + [("test", i, j, Kba[i, j]) for i in range(len(b)) for j in range(len(a))]
                   + [("diag", i, i, 1.0) for i in range(DIAG)])
        for kind, i, j, k in entries:
            left = b[i] if kind == "test" else a[i]
            logical.append(kernel_circuit(left, a[j], lam))
            rows.append(dict(data=name, kind=kind, i=i, j=j, exact=float(k)))
    members = pd.DataFrame(rows)

    from qiskit.quantum_info import Statevector
    for k in range(0, len(logical), 53):
        p0 = abs(Statevector(logical[k].remove_final_measurements(inplace=False)).data[0]) ** 2
        assert abs(p0 - members.exact[k]) < 1e-9, (k, p0, members.exact[k])

    service, backend = service_backend()
    isa = transpile(logical, backend, optimization_level=3, seed_transpiler=SEED)
    members["depth"] = [c.depth() for c in isa]
    members["two_qubit"] = [sum(len(i.qubits) == 2 and i.operation.name != "barrier" for i in c.data) for c in isa]
    ideal = AerSimulator(seed_simulator=SEED).run(isa, shots=SHOTS).result()
    members["ideal_shots"] = [zero_frequency(ideal.get_counts(k)) for k in range(len(isa))]
    noisy = AerSimulator.from_backend(backend, seed_simulator=SEED + 1).run(isa, shots=SHOTS).result()
    members["noise_model"] = [zero_frequency(noisy.get_counts(k)) for k in range(len(isa))]

    sd = np.sqrt(np.maximum(members.exact * (1 - members.exact), 1e-4) / SHOTS)
    z = float((abs(members.ideal_shots - members.exact) / sd).max())
    left = service.usage().get("usage_remaining_seconds")
    est = len(isa) * SHOTS * SEC_PER_SHOT
    report = dict(prepared_utc=now(), backend=backend.name, circuits=len(isa), shots=SHOTS, n=N,
                  ideal_max_z=z, passed=bool(z < 5), estimate_charged_s=round(est), cap_s=MAX_SECONDS,
                  remaining_s=left, max_two_qubit=int(members.two_qubit.max()), max_depth=int(members.depth.max()))
    OUT.mkdir(exist_ok=True)
    with open(OUT / "circuits.qpy", "wb") as f:
        qpy.dump(isa, f)
    members.to_csv(OUT / "members.csv", index=False)
    (OUT / "design.json").write_text(json.dumps(meta, indent=1))
    (OUT / "preflight.json").write_text(json.dumps(report, indent=1))
    (OUT / "calibration.json").write_text(json.dumps(backend.properties().to_dict(), default=str))
    print(json.dumps(report, indent=1))
    print({k: (v["lam"], v["C_cv"]) for k, v in meta.items()})


def submit():
    if "--yes" not in sys.argv:
        raise SystemExit("Refusing: pass --yes to spend QPU time.")
    if (OUT / "job.json").exists():
        raise SystemExit("A job was already submitted; use collect.")
    pre = json.loads((OUT / "preflight.json").read_text())
    if not pre["passed"]:
        raise SystemExit("Preflight did not pass.")
    from qiskit_ibm_runtime import SamplerV2
    service, backend = service_backend()
    left = service.usage().get("usage_remaining_seconds")
    if left is not None and left < MAX_SECONDS + 30:
        raise SystemExit(f"Only {left} s left; refusing.")
    with open(OUT / "circuits.qpy", "rb") as f:
        isa = qpy.load(f)
    sampler = SamplerV2(mode=backend)
    sampler.options.max_execution_time = MAX_SECONDS
    job = sampler.run([(c,) for c in isa], shots=SHOTS)
    (OUT / "job.json").write_text(json.dumps(dict(job_id=job.job_id(), backend=backend.name, shots=SHOTS,
                                                  circuits=len(isa), submitted_utc=now()), indent=1))
    print("submitted", job.job_id())


def collect():
    info = json.loads((OUT / "job.json").read_text())
    service, _ = service_backend()
    job = service.job(info["job_id"])
    result = job.result()
    members = pd.read_csv(OUT / "members.csv")
    assert len(result) == len(members)
    counts = [pub.data.meas.get_counts() for pub in result]
    members["hardware"] = [zero_frequency(c) for c in counts]
    members.to_csv(OUT / "members.csv", index=False)
    (OUT / "counts.json").write_text(json.dumps(counts))
    (OUT / "job_metrics.json").write_text(json.dumps(job.metrics(), default=str, indent=1))
    print(job.metrics().get("usage"))


def psd(K):
    w, U = np.linalg.eigh((K + K.T) / 2)
    return (U * np.maximum(w, 0)) @ U.T


def loo_scores(K, L, ytr, yte):
    """C by leave-one-out on the training kernel, then test predictions."""
    from sklearn.svm import SVC
    best, bc = -1, CS[0]
    for c in CS:
        right = 0
        for i in range(len(ytr)):
            keep = np.arange(len(ytr)) != i
            if len(np.unique(ytr[keep])) < 2:
                continue
            s = SVC(C=float(c), kernel="precomputed").fit(K[np.ix_(keep, keep)], ytr[keep])
            right += int(s.predict(K[i, keep][None])[0] == ytr[i])
        if right > best:
            best, bc = right, c
    s = SVC(C=float(bc), kernel="precomputed").fit(K, ytr)
    pred = s.predict(L)
    return int((pred == yte).sum()), float(bc), best, pred


def analyze():
    members = pd.read_csv(OUT / "members.csv")
    meta = json.loads((OUT / "design.json").read_text())
    rows = []
    for name, m in meta.items():
        g = members[members.data == name]
        ytr, yte = np.array(m["y_train"]), np.array(m["y_test"])
        n_tr, n_te = len(ytr), len(yte)
        out = dict(data=name, lam=m["lam"], train=n_tr, test=n_te)
        cols = ["exact", "ideal_shots", "noise_model"] + (["hardware"] if "hardware" in g else [])
        for col in cols:
            K = np.eye(n_tr)
            t = g[g.kind == "train"]
            K[t.i, t.j] = K[t.j, t.i] = t[col].values
            L = np.zeros((n_te, n_tr))
            s = g[g.kind == "test"]
            L[s.i, s.j] = s[col].values
            A = K if col == "exact" else psd(K)
            right, c, loo, pred = loo_scores(A, L, ytr, yte)
            out[f"{col}_correct"], out[f"{col}_C"], out[f"{col}_loo"] = right, c, loo
            out[f"{col}_mae"] = float(np.mean(abs(np.concatenate([t[col], s[col]]) - np.concatenate([t.exact, s.exact]))))
            v = t[col].values
            out[f"{col}_train_mean"] = float(v.mean())
            out[f"{col}_excess_var"] = float(v.var(ddof=1) - (0 if col == "exact" else np.mean(v * (1 - v)) / (SHOTS - 1)))
            out[f"{col}_spread_over_noise"] = float(SHOTS * out[f"{col}_excess_var"] / np.mean(v * (1 - v)))
            out[f"{col}_diag"] = float(g[g.kind == "diag"][col].mean())
        a, b = np.array(m["x_train"]), np.array(m["x_test"])
        for model, gamma in (("RBF", m["rbf_gamma"]), ("Laplacian", m["lap_gamma"]), ("Linear", 0.0)):
            K, L = classical(model, a, b, gamma)
            out[f"{model}_correct"] = loo_scores(K, L, ytr, yte)[0]
        if "hardware" in g:
            D = 2.0**N
            f = (out["hardware_diag"] - 1 / D) / (1 - 1 / D)
            out["depol_f"] = f
            out["depol_pred_excess_var"] = f**2 * out["exact_excess_var"]
            out["depol_pred_mean"] = f * out["exact_train_mean"] + (1 - f) / D
            from scipy.stats import binomtest
            out["hardware_p_chance"] = binomtest(out["hardware_correct"], n_te, .5, alternative="greater").pvalue
        rows.append(out)
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "hardware_final_summary.csv", index=False)
    print(df.round(4).T.to_string())


if __name__ == "__main__":
    {"prepare": lambda: prepare(sys.argv[2]), "submit": submit, "collect": collect,
     "analyze": analyze}[sys.argv[1]]()
