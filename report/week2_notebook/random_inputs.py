"""Closed-form kernel statistics on random inputs, and the simulations that check them.

  python random_inputs.py              simulate random inputs -> random_inputs.csv
  python random_inputs.py --data DIR   compare with the datasets -> dataset_lambda1.csv
                                       (DIR holds fmnist/, agnews/, speech/ run folders)
  python random_inputs.py --plot       figures/random_inputs.pdf, figures/kernel_landscapes.pdf
  python random_inputs.py --check      check the formulas and the drawn circuits

The state code repeats the notebooks' `numpy_states`.
"""
import sys
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
DIMS = tuple(range(2, 17, 2))
POINTS, TROTTER, BATCH = 1200, 40, 25


# ---------- feature maps (same conventions as the notebooks) ----------
def iqp_states(x, lam):
    m, n = x.shape
    s = np.zeros((m, 1))
    for a in (lam * x).T:
        s = np.concatenate([s + a[:, None], s - a[:, None]], axis=1)
    phase = np.exp(1j * (s + 0.5 * s * s))
    psi = phase.copy()
    for j in range(n):
        p = psi.reshape(m, -1, 2, 2**j)
        a, b = p[:, :, 0].copy(), p[:, :, 1].copy()
        p[:, :, 0], p[:, :, 1] = a + b, a - b
    return psi * phase / 2**n


def haar_product(q, seed=1):
    u = np.random.default_rng(seed).uniform(size=(q, 2))
    theta, phi = 2 * np.arcsin(np.sqrt(u[:, 0])), 2 * np.pi * u[:, 1]
    s = np.ones(1, complex)
    for a, b in zip(theta, phi):
        s = np.kron([np.cos(a / 2), np.exp(1j * b) * np.sin(a / 2)], s)
    return s


def ham_states(x, lam, steps=TROTTER, seed=1):
    m, n = x.shape
    rel = 0.5 * np.expm1(4j * lam * x / steps)
    psi = np.tile(haar_product(n + 1, seed), (m, 1))
    for _ in range(steps):
        for j in range(n):
            p = psi.reshape(m, -1, 4, 2**j)
            d = (p[:, :, 1] - p[:, :, 2]) * rel[:, j, None, None]
            p[:, :, 1] += d
            p[:, :, 2] -= d
    return psi


def pairs(states):
    k = abs(states.conj() @ states.T) ** 2
    return k[np.triu_indices(len(k), 1)]


def batched(fun, x, lam):
    return np.vstack([fun(x[i:i + BATCH], lam) for i in range(0, len(x), BATCH)])


def sqdist(x):
    i, j = np.triu_indices(len(x), 1)
    return ((x[i] - x[j]) ** 2)


# ---------- closed forms for x, x' ~ N(0, I_n) ----------
def haar(n):
    D = 2.0**n
    return 1 / D, (D - 1) / (D**2 * (D + 1))


def rbf(n, g):
    m = (1 + 4 * g) ** (-n / 2)
    return m, (1 + 8 * g) ** (-n / 2) - m**2


def angle(n, lam):
    e = np.exp(-lam**2)
    m = ((1 + e) / 2) ** n
    return m, ((3 + 4 * e + e**4) / 8) ** n - m**2


def iqp_one_round_mean(n, lam):
    k = np.arange(n + 1)
    q = 1 + 4 * lam**4 * k * (n - k)
    c = np.array([comb(n, int(i)) for i in k], float)
    return float((c * np.exp(-4 * lam**2 * k / q) / q).sum() / 2.0**n)


def iqp_one_round_mean_cov(variances, lam=1.0):
    """Same mean for x ~ N(0, diag(variances)): average over all subsets of features."""
    v = np.zeros(1)
    for a in lam**2 * np.asarray(variances):
        v = np.concatenate([v, v + a])
    q = 1 + 4 * v * (v[-1] - v)
    return float((np.exp(-4 * v / q) / q).mean())


# ---------- simulation ----------
def simulate(n, seed=7):
    """Kernels of one random input set, at lambda=1 and at matched gamma_eff=1/(2n)."""
    x = np.random.default_rng([seed, n]).normal(size=(POINTS, n))
    d = sqdist(x)
    rows = []
    for setting, g, li, lh, la in (
        ("lambda=1", 1.0, 1.0, 1.0, 1.0),
        ("gamma_eff=1/2n", 1 / (2 * n), (2 * n) ** -0.5, (3 / (16 * n)) ** 0.5, (2 / n) ** 0.5),
    ):
        ks = {
            "RBF": np.exp(-g * d.sum(1)),
            "Angle": np.prod(np.cos(la * np.sqrt(d) / 2) ** 2, axis=1),
            "IQP": pairs(batched(iqp_states, x, li)),
            "Hamiltonian": pairs(batched(ham_states, x, lh)),
        }
        exact = {"RBF": rbf(n, g), "Angle": angle(n, la)}
        for name, k in ks.items():
            rows.append(dict(setting=setting, kernel=name, n=n, mean=k.mean(), var=k.var(),
                             shots_needed=(k * (1 - k)).mean() / k.var(),
                             exact_mean=exact.get(name, (np.nan,))[0],
                             exact_var=exact.get(name, (0, np.nan))[1]))
    return rows


def datasets(root):
    """IQP kernels at lambda=1 on the 1,200 training rows of each executed notebook."""
    import contextlib, io, json, os
    import matplotlib
    matplotlib.use("Agg")
    import IPython.display
    IPython.display.display = lambda *a, **k: None
    rows, here = [], os.getcwd()
    for name in ("fmnist", "agnews", "speech"):
        os.chdir(Path(root) / name)
        g = {"__name__": "nb"}
        with contextlib.redirect_stdout(io.StringIO()):
            for c in json.load(open("executed.ipynb"))["cells"]:
                if c["cell_type"] == "code":
                    exec(compile("".join(c["source"]), "nb", "exec"), g)
                    if "final_view" in g:
                        break
        os.chdir(here)
        x = g["final_view"][:1200]
        for n in DIMS:
            keep = sqdist(x[:, :n]).sum(1) > 1e-18      # drops identical pairs (Speech only)
            k = pairs(iqp_states(x[:, :n], 1.0))[keep]
            surrogate = np.random.default_rng(0).normal(size=(1200, n)) * x[:, :n].std(0)
            small = pairs(iqp_states(x[:, :n], 0.01))   # lambda=0.01 against RBF with gamma=lambda^2
            rbf_small = np.exp(-1e-4 * sqdist(x[:, :n]).sum(1))
            rows.append(dict(data=name, n=n, identical_pairs=int((~keep).sum()), mean=k.mean(), var=k.var(),
                             ratio_5000=5000 * k.var() / (k * (1 - k)).mean(),
                             formula_mean=iqp_one_round_mean_cov(x[:, :n].var(0)),
                             gaussian_mean=pairs(iqp_states(surrogate, 1.0)).mean(),
                             total_variance=x[:, :n].var(0).sum(),
                             corr_rbf_lam001=np.corrcoef(small, rbf_small)[0, 1],
                             haar_mean=haar(n)[0], haar_var=haar(n)[1]))
    pd.DataFrame(rows).to_csv(HERE / "dataset_lambda1.csv", index=False)


BLUE, ORANGE, AQUA, VIOLET, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#0b0b0b", "#898781"


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    plt.rcParams.update({"font.size": 7.5, "font.family": "serif", "mathtext.fontset": "cm", "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                         "axes.edgecolor": MUTED, "axes.grid": True, "grid.color": "#e1e0d9", "grid.linewidth": 0.5,
                         "legend.frameon": False, "legend.fontsize": 6.5, "lines.linewidth": 1.4, "lines.markersize": 4})
    r, d = pd.read_csv(HERE / "random_inputs.csv"), pd.read_csv(HERE / "dataset_lambda1.csv")
    t, n = np.linspace(2, 16, 100), np.array(DIMS)
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.35))

    sim = lambda setting, kernel, col: r[(r.setting == setting) & (r.kernel == kernel)].sort_values("n")[col].values
    ax[0].plot(t, angle(t, 1.0)[1], color=VIOLET, label="Angle (exact)")
    ax[0].plot(t, rbf(t, 1.0)[1], color=AQUA, label="RBF (exact)")
    ax[0].plot(t, haar(t)[1], color=INK, ls="--", lw=1, label="Haar (exact)")
    ax[0].plot(n, sim("lambda=1", "IQP", "var"), "o", color=BLUE, label="IQP (sim.)")
    ax[0].plot(n, sim("lambda=1", "Hamiltonian", "var"), "s", color=ORANGE, label="Ham. (sim.)")
    ax[0].set(yscale="log", title=r"(a) Random inputs, $\lambda=\gamma=1$", ylabel=r"$\mathrm{Var}(K)$")
    ax[0].legend(loc="lower left", handlelength=1.6, labelspacing=0.25)

    g = 1 / (2 * t)
    shots = lambda m, v: (m - v - m**2) / v
    ax[1].plot(t, 2.0**t, color=INK, ls="--", lw=1, label=r"Haar: $2^n$")
    ax[1].plot(t, shots(*angle(t, np.sqrt(2 / t))), color=VIOLET, label="Angle (exact)")
    ax[1].plot(t, shots(*rbf(t, g)), color=AQUA, label="RBF (exact)")
    ax[1].plot(n, sim("gamma_eff=1/2n", "IQP", "shots_needed"), "o", color=BLUE, label="IQP (sim.)")
    ax[1].plot(n, sim("gamma_eff=1/2n", "Hamiltonian", "shots_needed"), "s", color=ORANGE, label="Ham. (sim.)")
    ax[1].set(yscale="log", ylim=(1, 2e5), title=r"(b) Scaled bandwidth, $\gamma_{\mathrm{eff}}=1/(2n)$",
              ylabel=r"shots for noise $=$ spread")
    ax[1].legend(loc="upper left", handlelength=1.6, labelspacing=0.25)

    for name, label, c, m in (("agnews", "AG News", "#eda100", "D"), ("fmnist", "Fashion-MNIST", "#e87ba4", "o"),
                              ("speech", "Speech (no dupl.)", "#008300", "^")):
        q = d[d.data == name]
        ax[2].plot(q.n, q.formula_mean, color=c)
        ax[2].plot(q.n, q["mean"], m, color=c, label=label, mec="white", mew=0.4, ms=4.6)
    ax[2].plot(t, 2.0**-t, color=INK, ls="--", lw=1, label=r"$2^{-n}$ (lower bound)")
    ax[2].set(yscale="log", title=r"(c) IQP on the datasets, $\lambda=1$", ylabel=r"mean off-diagonal $K$")
    ax[2].legend(loc="lower left", handlelength=1.6, labelspacing=0.25)
    for a in ax:
        a.set(xlabel="components $n$", xticks=n)
        title = a.get_title()
        a.set_title("")
        a.set_title(title, fontsize=7.5, loc="left")
        a.minorticks_off()
    fig.tight_layout(pad=0.3, w_pad=1.0)
    fig.savefig(HERE / "figures/random_inputs.pdf")

    cmap = LinearSegmentedColormap.from_list("b", ["#ffffff", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
    s = np.linspace(-4, 4, 161)
    grid = np.array([(a, b) for b in s for a in s])
    ref, lams = np.array([[1.0, 0.5]]), (0.1, 0.3, 1.0)
    fig, ax = plt.subplots(3, 3, figsize=(3.45, 2.95), sharex=True, sharey=True, layout="constrained")
    for j, lam in enumerate(lams):
        maps = (abs(iqp_states(grid, lam) @ iqp_states(ref, lam)[0].conj()) ** 2,
                abs(ham_states(grid, lam) @ ham_states(ref, lam)[0].conj()) ** 2,
                np.exp(-lam**2 * ((grid - ref) ** 2).sum(1)))
        for i, (k, name) in enumerate(zip(maps, ("IQP ($ZZ$)", "Hamiltonian", r"RBF, $\gamma=\lambda^2$"))):
            im = ax[i, j].imshow(k.reshape(161, 161), origin="lower", extent=(-4, 4, -4, 4), cmap=cmap, vmin=0, vmax=1)
            ax[i, j].plot(*ref[0], "+", color=ORANGE, ms=5, mew=1.2)
            ax[i, j].grid(False)
            ax[i, j].set(xticks=(-4, 0, 4), yticks=(-4, 0, 4))
            if i == 0:
                ax[i, j].set_title(rf"$\lambda={lam:g}$", fontsize=7.5)
            if j == 0:
                ax[i, j].set_ylabel(name + "\n$x_2$", fontsize=7)
            if i == 2:
                ax[i, j].set_xlabel("$x_1$")
    fig.colorbar(im, ax=ax, shrink=0.6, aspect=25, pad=0.02).set_label(r"$K(\mathbf{x},\mathbf{x}_0)$")
    fig.savefig(HERE / "figures/kernel_landscapes.pdf")


def check():
    rng = np.random.default_rng(0)
    # RBF and angle kernels, closed forms against 4 million independent pairs
    for n, lam in ((4, 1.0), (8, 1.0), (16, 0.25)):
        d = rng.normal(scale=np.sqrt(2), size=(4_000_000, n)) * lam
        for name, k, exact in (("RBF", np.exp(-(d**2).sum(1)), rbf(n, lam**2)),
                               ("Angle", np.prod(np.cos(d / 2) ** 2, axis=1), angle(n, lam))):
            print(f"{name} n={n} lam={lam}: var {k.var():.4e} formula {exact[1]:.4e}; "
                  f"mean {k.mean():.4e} formula {exact[0]:.4e}")
    # one-round IQP mean, closed form against simulation
    for n, lam in ((4, 0.3), (8, 0.3), (8, 1.0)):
        x = rng.normal(size=(3000, n))
        s = np.zeros((3000, 1))
        for a in (lam * x).T:
            s = np.concatenate([s + a[:, None], s - a[:, None]], axis=1)
        k = pairs(np.exp(1j * (s + 0.5 * s * s)) / 2 ** (n / 2)).mean()
        print(f"one-round IQP n={n} lam={lam}: simulated {k:.5f}, formula {iqp_one_round_mean(n, lam):.5f}")
    # small-bandwidth slopes: 1 for IQP, 8/3 on average over initial states for Hamiltonian
    for n in (4, 6):
        x = rng.normal(size=(60, n))
        d2 = 1e-4 * sqdist(x).sum(1)
        a = ((1 - pairs(iqp_states(x, 0.01))) / d2).mean()
        b = [((1 - pairs(ham_states(x, 0.01, steps=4, seed=s))) / d2).mean() for s in range(400)]
        print(f"n={n}: IQP slope {a:.4f} (1), Hamiltonian {np.mean(b):.3f} +- {np.std(b) / 20:.3f} (8/3)")
    # circuits as drawn in the report against the state code
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector
    x, lam, n = rng.normal(size=4), 0.7, 4
    qc = QuantumCircuit(n)
    for _ in range(2):
        qc.h(range(n))
        for j in range(n):
            qc.rz(-2 * lam * x[j], j)
        for j in range(n):
            for k in range(j + 1, n):
                qc.cx(j, k); qc.rz(-2 * lam**2 * x[j] * x[k], k); qc.cx(j, k)
    print("IQP circuit fidelity", abs(np.vdot(Statevector(qc).data, iqp_states(x[None], lam)[0])) ** 2)
    x = x[:3]
    u = np.random.default_rng(1).uniform(size=(4, 2))
    qc = QuantumCircuit(4)
    for j in range(4):
        qc.ry(2 * np.arcsin(np.sqrt(u[j, 0])), j); qc.rz(2 * np.pi * u[j, 1], j)
    for _ in range(TROTTER):
        for j in range(3):
            t = 2 * lam * x[j] / TROTTER
            qc.rxx(t, j, j + 1); qc.ryy(t, j, j + 1); qc.rzz(t, j, j + 1)
    print("Hamiltonian circuit fidelity", abs(np.vdot(Statevector(qc).data, ham_states(x[None], lam)[0])) ** 2)


if __name__ == "__main__":
    if "--check" in sys.argv:
        check()
    elif "--data" in sys.argv:
        datasets(sys.argv[sys.argv.index("--data") + 1])
    elif "--plot" in sys.argv:
        plot()
    else:
        from multiprocessing import Pool
        with Pool(3) as pool:
            out = pool.map(simulate, sorted(DIMS, reverse=True), chunksize=1)
        frame = pd.DataFrame([r for rows in out for r in rows]).sort_values(["setting", "kernel", "n"])
        frame.to_csv(HERE / "random_inputs.csv", index=False)
