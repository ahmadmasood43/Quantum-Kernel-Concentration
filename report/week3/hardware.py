"""Week 3 hardware run: IQP kernel concentration on three datasets on one IBM device.

  python hardware.py prepare  DIR    build circuits from the executed notebooks in DIR, transpile, preflight
  python hardware.py submit   --yes  submit ONE SamplerV2 job (USES QPU TIME; refuses if a job exists)
  python hardware.py collect         fetch the results of the submitted job
  python hardware.py analyze         hardware_summary.csv

Design: Week 2 IQP map (all-to-all ZZ, two rounds), lambda = 1, n = 2, 4, 6 qubits,
10 training points per dataset (5 per class), all 45 off-diagonal pairs plus 5 diagonal
circuits per block, 1,000 shots. The account is the one already saved on this computer.
"""
import json
import sys
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from qiskit import QuantumCircuit, qpy, transpile
from qiskit_aer import AerSimulator

HERE = Path(__file__).resolve().parent
OUT = HERE / "hardware"
sys.path.insert(0, str(HERE.parent / "week2_notebook"))
from random_inputs import iqp_states  # noqa: E402

BACKEND, ACCOUNT = "ibm_marrakesh", "qkc"
DATASETS = (("Fashion-MNIST", "fmnist"), ("AG News", "agnews"), ("Speech Commands", "speech"))
QUBITS, LAM, M, DIAG, SHOTS, SEED = (2, 4, 6), 1.0, 10, 5, 1000, 0
MAX_SECONDS = 240                       # hard cap passed to the job
# 11 Nov 2026 job on the same device: 495 circuits x 1,000 shots charged 135 s.
CHARGED_PER_CIRCUIT = 135 / 495


def now():
    return datetime.now(timezone.utc).isoformat()


def feature_map(x, lam):
    """Same gates as the notebooks' feature_circuit('IQP', ...)."""
    n = len(x)
    qc = QuantumCircuit(n)
    for _ in range(2):
        qc.h(range(n))
        for j in range(n):
            qc.rz(-2 * lam * x[j], j)
            for k in range(j + 1, n):
                qc.rzz(-2 * lam**2 * x[j] * x[k], j, k)
    return qc


def kernel_circuit(a, b, lam):
    qc = feature_map(a, lam)
    qc.barrier()                        # keeps both halves; without it U U^dagger cancels
    qc.compose(feature_map(b, lam).inverse(), inplace=True)
    qc.measure_all()
    return qc


def zero_frequency(counts):
    total = sum(counts.values())
    return sum(c for s, c in counts.items() if set(s.replace(" ", "")) == {"0"}) / total


def service_backend():
    from qiskit_ibm_runtime import QiskitRuntimeService
    service = QiskitRuntimeService(name=ACCOUNT)
    return service, service.backend(BACKEND)


def prepare(root):
    sys.path.insert(0, str(HERE))
    from datasets import notebook_view
    rows, logical = [], []
    for name, folder in DATASETS:
        x, y = notebook_view(Path(root) / folder)
        rng = np.random.default_rng(SEED)
        labels = np.unique(y)
        ids = np.sort(np.concatenate([rng.choice(np.flatnonzero(y == c), M // 2, replace=False) for c in labels]))
        for n in QUBITS:
            v = x[ids, :n]
            psi = iqp_states(v, LAM)
            exact = abs(psi.conj() @ psi.T) ** 2
            pairs = list(combinations(range(M), 2)) + [(i, i) for i in range(DIAG)]
            for i, j in pairs:
                qc = kernel_circuit(v[i], v[j], LAM)
                logical.append(qc)
                rows.append(dict(data=name, n=n, i=i, j=j, row_i=int(ids[i]), row_j=int(ids[j]), exact=float(exact[i, j])))
    members = pd.DataFrame(rows)

    # Gate check: logical circuits against the notebooks' statevector code.
    from qiskit.quantum_info import Statevector
    for k in range(0, len(logical), 97):
        qc = logical[k].remove_final_measurements(inplace=False)
        p0 = abs(Statevector(qc).data[0]) ** 2
        assert abs(p0 - members.exact[k]) < 1e-9, (k, p0, members.exact[k])

    service, backend = service_backend()
    isa = transpile(logical, backend, optimization_level=3, seed_transpiler=SEED)
    members["depth"] = [c.depth() for c in isa]
    members["two_qubit"] = [sum(len(i.qubits) == 2 and i.operation.name != "barrier" for i in c.data) for c in isa]
    members["duration_s"] = [float(c.estimate_duration(backend.target, unit="s")) for c in isa]

    ideal = AerSimulator(seed_simulator=SEED).run(isa, shots=SHOTS).result()
    members["ideal_shots"] = [zero_frequency(ideal.get_counts(k)) for k in range(len(isa))]
    noisy = AerSimulator.from_backend(backend, seed_simulator=SEED + 1).run(isa, shots=SHOTS).result()
    members["noise_model"] = [zero_frequency(noisy.get_counts(k)) for k in range(len(isa))]

    sd = np.sqrt(np.maximum(members.exact * (1 - members.exact), 1e-4) / SHOTS)
    z = (abs(members.ideal_shots - members.exact) / sd).max()
    usage = service.usage()
    est = CHARGED_PER_CIRCUIT * len(isa)
    report = dict(prepared_utc=now(), backend=backend.name, circuits=len(isa), shots=SHOTS, lam=LAM,
                  qubits=QUBITS, points=M, diagonal=DIAG, seed=SEED,
                  ideal_max_z=float(z), passed=bool(z < 5),
                  estimate_charged_s=round(est), cap_s=MAX_SECONDS,
                  remaining_s=usage.get("usage_remaining_seconds"),
                  max_two_qubit=int(members.two_qubit.max()), max_depth=int(members.depth.max()))
    OUT.mkdir(exist_ok=True)
    with open(OUT / "circuits.qpy", "wb") as f:
        qpy.dump(isa, f)
    members.to_csv(OUT / "members.csv", index=False)
    (OUT / "preflight.json").write_text(json.dumps(report, indent=1))
    props = backend.properties()
    (OUT / "calibration.json").write_text(json.dumps(props.to_dict(), default=str))
    print(json.dumps(report, indent=1))
    print(members.groupby(["data", "n"])[["two_qubit", "depth"]].agg(["mean", "max"]).round(1))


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


def excess(kmat_vals, shots):
    """Sample variance minus the mean binomial variance: unbiased for the device kernel's spread."""
    return kmat_vals.var(ddof=1) - np.mean(kmat_vals * (1 - kmat_vals)) / (shots - 1)


def analyze():
    members = pd.read_csv(OUT / "members.csv")
    rng = np.random.default_rng(SEED)
    rows = []
    for (name, n), g in members.groupby(["data", "n"], sort=False):
        off, diag = g[g.i != g.j], g[g.i == g.j]
        out = dict(data=name, n=n, exact_mean=off.exact.mean(), exact_var=off.exact.var(ddof=1),
                   haar_mean=2.0**-n, mean_two_qubit=off.two_qubit.mean())
        for col in ("ideal_shots", "noise_model", "hardware"):
            if col not in g:
                continue
            out[f"{col}_mean"] = off[col].mean()
            out[f"{col}_excess_var"] = excess(off[col].values, SHOTS)
            out[f"{col}_diag"] = diag[col].mean()
            # bootstrap over points, not pairs (pairs sharing a point are dependent)
            K = np.full((M, M), np.nan)
            for r in off.itertuples():
                K[r.i, r.j] = K[r.j, r.i] = getattr(r, col)
            boots = []
            for _ in range(2000):
                p = rng.choice(M, M, replace=True)
                sub = K[np.ix_(p, p)][np.triu_indices(M, 1)]
                sub = sub[~np.isnan(sub)]
                if len(sub) > 2:
                    boots.append(excess(sub, SHOTS))
            out[f"{col}_lo"], out[f"{col}_hi"] = np.percentile(boots, [2.5, 97.5])
        if "hardware" in g:
            D = 2.0**n
            f = (out["hardware_diag"] - 1 / D) / (1 - 1 / D)    # global-depolarizing survival from diagonals
            out["depol_f"] = f
            out["depol_pred_mean"] = f * out["exact_mean"] + (1 - f) / D
            out["depol_pred_var"] = f**2 * out["exact_var"]
        rows.append(out)
    pd.DataFrame(rows).to_csv(HERE / "hardware_summary.csv", index=False)
    print(pd.DataFrame(rows).round(5).to_string())


if __name__ == "__main__":
    {"prepare": lambda: prepare(sys.argv[2]), "submit": submit, "collect": collect, "analyze": analyze}[sys.argv[1]]()
