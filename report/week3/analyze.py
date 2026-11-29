"""Tables and figures for the Week 3 report from results/<dataset>/ and hardware_summary.csv.

  python analyze.py      -> slopes.csv, tables/*.tex, figures/*.pdf
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
DATA = (("fmnist", "Fashion-MNIST"), ("agnews", "AG News"), ("speech", "Speech Commands"),
        ("digits", "Digits"), ("breast_cancer", "Breast cancer"), ("synthetic", "Synthetic"))
# dataviz reference palette, categorical slots in fixed order
COLOR = dict(zip([d for d, _ in DATA], ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"]))
MARK = dict(zip([d for d, _ in DATA], "osD^vP"))
INK, MUTED = "#0b0b0b", "#898781"


def load(d, name):
    return pd.read_csv(RES / d / f"{name}.csv")


def identical_mask(d):
    x = np.load(RES / d / "views.npz")["final_train"]
    _, inv, cnt = np.unique(x.round(12), axis=0, return_inverse=True, return_counts=True)
    m = np.ones((len(x), len(x)), bool)
    np.fill_diagonal(m, False)
    for g in np.flatnonzero(cnt > 1):
        idx = np.flatnonzero(inv.ravel() == g)
        m[np.ix_(idx, idx)] = False
    return m


def slopes(boots=1000, seed=0):
    rows = []
    for d, label in DATA:
        grams = np.load(RES / d / "lambda1_train_grams.npz")
        mask = identical_mask(d)
        npts = mask.shape[0]
        rng = np.random.default_rng(seed)
        w = rng.multinomial(npts, np.full(npts, 1 / npts), size=boots).astype(float)
        for model in ("IQP", "Hamiltonian"):
            ns = sorted(int(k.split("_")[1]) for k in grams.files if k.startswith(model))
            q = np.array(ns, float) + (model == "Hamiltonian")
            var, draws = [], []
            for n in ns:
                K = grams[f"{model}_{n}"].astype(float)
                Km, K2m, M = K * mask, K * K * mask, mask.astype(float)
                off = K[mask]
                var.append(off.var())
                s0 = np.einsum("bi,bi->b", w @ M, w)
                s1 = np.einsum("bi,bi->b", w @ Km, w) / s0
                s2 = np.einsum("bi,bi->b", w @ K2m, w) / s0
                draws.append(s2 - s1**2)
            lv, ld = np.log(var), np.log(np.array(draws))
            c = q - q.mean()
            slope = c @ lv / (c @ c)
            bs = (c @ ld) / (c @ c)
            fit_e = np.polyfit(q, lv, 1)
            fit_p = np.polyfit(np.log(q), lv, 1)
            r2 = lambda f, xx: 1 - np.sum((lv - np.polyval(f, xx))**2) / np.sum((lv - lv.mean())**2)
            rows.append(dict(data=label, model=model, slope=slope, lo=np.quantile(bs, .025), hi=np.quantile(bs, .975),
                             r2_exp=r2(fit_e, q), r2_pow=r2(fit_p, np.log(q)), identical_pairs=int((~mask).sum() - npts) // 2,
                             var_last=var[-1], haar_last=(2.0**q[-1] - 1) / (4.0**q[-1] * (2.0**q[-1] + 1))))
    out = pd.DataFrame(rows)
    out.to_csv(HERE / "slopes.csv", index=False)
    return out


def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7.5, "font.family": "serif", "mathtext.fontset": "cm", "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6,
                         "axes.edgecolor": MUTED, "axes.grid": True, "grid.color": "#e1e0d9", "grid.linewidth": .5,
                         "legend.frameon": False, "legend.fontsize": 6.5, "lines.linewidth": 1.2, "lines.markersize": 3.6})
    return plt


def fig_lambda1(plt):
    """Variance and accuracy of the same model at lambda = 1, against n, for six datasets."""
    fig, ax = plt.subplots(2, 2, figsize=(7.16, 4.3), sharex=True)
    t = np.linspace(2, 17, 100)
    for r, model in enumerate(("IQP", "Hamiltonian")):
        for d, label in DATA:
            c = load(d, "concentration")
            c = c[(c.model == model) & (c.scale == 1.0)].sort_values("n")
            g = load(d, "grid_test")
            g = g[(g.model == model) & (g.scale == 1.0) & (g.condition == "exact")].sort_values("n")
            ax[r, 0].plot(c.n, c.off_var, marker=MARK[d], color=COLOR[d], label=label)
            ax[r, 1].plot(g.n, 100 * g.test_accuracy, marker=MARK[d], color=COLOR[d], label=label)
        q = t + (model == "Hamiltonian")
        ax[r, 0].plot(t, (2**q - 1) / (4**q * (2**q + 1)), color=INK, ls="--", lw=1, label="Haar limit")
        ax[r, 0].set(yscale="log", ylabel=r"Var$(K)$, off-diagonal")
        ax[r, 1].set(ylabel="Test accuracy (%)", ylim=(40, 100))
        ax[r, 1].axhline(50, color=MUTED, lw=.8, ls=":")
        ax[r, 0].set_title(f"({'ac'[r]}) {model}: kernel variance, $\\lambda=1$", loc="left", fontsize=7.5)
        ax[r, 1].set_title(f"({'bd'[r]}) {model}: test accuracy, $\\lambda=1$", loc="left", fontsize=7.5)
    for a in ax[1]:
        a.set(xlabel="components $n$", xticks=range(2, 17, 2))
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=7, handlelength=1.6, columnspacing=1.2)
    fig.tight_layout(pad=.3, h_pad=.6, w_pad=1, rect=(0, 0, 1, .95))
    fig.savefig(HERE / "figures" / "lambda1.pdf")


def fig_bandwidth(plt):
    """Variance and accuracy of the same model against lambda at n = 16."""
    fig, ax = plt.subplots(2, 2, figsize=(7.16, 4.3), sharex=True)
    for r, model in enumerate(("IQP", "Hamiltonian")):
        for d, label in DATA:
            c = load(d, "concentration")
            c = c[(c.model == model) & (c.n == 16)].sort_values("scale")
            g = load(d, "grid_test")
            ge = g[(g.model == model) & (g.n == 16) & (g.condition == "exact")].sort_values("scale")
            ax[r, 0].plot(c.scale, c.off_var, marker=MARK[d], color=COLOR[d], label=label)
            ax[r, 1].plot(ge.scale, 100 * ge.test_accuracy, marker=MARK[d], color=COLOR[d], label=label)
        ax[r, 0].set(xscale="log", yscale="log", ylabel=r"Var$(K)$, off-diagonal")
        ax[r, 1].set(xscale="log", ylabel="Test accuracy (%)", ylim=(40, 100))
        ax[r, 1].axhline(50, color=MUTED, lw=.8, ls=":")
        q = 16 + (model == "Hamiltonian")
        ax[r, 0].axhline((2.0**q - 1) / (4.0**q * (2.0**q + 1)), color=INK, ls="--", lw=1, label="Haar limit")
        ax[r, 0].set_title(f"({'ac'[r]}) {model}: kernel variance, $n=16$", loc="left", fontsize=7.5)
        ax[r, 1].set_title(f"({'bd'[r]}) {model}: test accuracy, $n=16$", loc="left", fontsize=7.5)
    for a in ax[1]:
        a.set(xlabel=r"bandwidth $\lambda$")
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=7, handlelength=1.6, columnspacing=1.2)
    fig.tight_layout(pad=.3, h_pad=.6, w_pad=1, rect=(0, 0, 1, .95))
    fig.savefig(HERE / "figures" / "bandwidth.pdf")


def fig_formula(plt):
    """Week 2 (standardized) features: mean IQP kernel at lambda = 1 against Theorem 3."""
    d = pd.read_csv(HERE.parent / "week2_notebook" / "dataset_lambda1.csv")
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    for key, label in (("fmnist", "Fashion-MNIST"), ("agnews", "AG News"), ("speech", "Speech (no dupl.)")):
        q = d[d.data == key]
        ax.plot(q.n, q.formula_mean, color=COLOR[key])
        ax.plot(q.n, q["mean"], MARK[key], color=COLOR[key], label=label, mec="white", mew=.4, ms=4.4)
    t = np.linspace(2, 16, 50)
    ax.plot(t, 2.0**-t, color=INK, ls="--", lw=1, label=r"$2^{-n}$ (Lemma 1)")
    ax.set(yscale="log", xlabel="components $n$", ylabel="mean off-diagonal $K$", xticks=range(2, 17, 2))
    ax.legend(loc="lower left", handlelength=1.6, labelspacing=.2)
    fig.tight_layout(pad=.3)
    fig.savefig(HERE / "figures" / "formula.pdf")


def pct(x):
    return f"{100 * x:.1f}"


def lam(x):
    return f"{x:.2g}"


def table_selected():
    """Accuracy of each CV-selected model with its qubits and bandwidth, n = 4, 8, 12, 16."""
    lines = []
    for d, label in DATA:
        s = load(d, "selected")
        for i, n in enumerate((4, 8, 12, 16)):
            row = s[s.n == n]
            get = lambda m, c="exact": row[(row.model == m) & (row.condition == c)].iloc[0]
            cells = []
            for m, c in (("IQP", "exact"), ("IQP", "5000"), ("Hamiltonian", "exact"), ("Hamiltonian", "5000")):
                r = get(m, c)
                cells.append(f"{pct(r.test_accuracy)} ({lam(r.scale)})")
            for m in ("RBF", "Laplacian"):
                r = get(m)
                cells.append(f"{pct(r.test_accuracy)} ({lam(r.scale)})")
            cells.append(pct(get("Linear").test_accuracy))
            head = (f"\\multirow{{4}}{{*}}{{{label}}}" if i == 0 else "")
            lines.append(f"{head} & {n} / {n + 1} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    (HERE / "tables").mkdir(exist_ok=True)
    (HERE / "tables" / "selected.tex").write_text("\n".join(lines[:-1]) + "\n")


def table_formal():
    lines = []
    for d, label in DATA:
        f = load(d, "formal_tests")
        f = f[f.condition == "5000"]
        for i, r in enumerate(f.sort_values("model", ascending=False).itertuples()):
            verdict = []
            if r.spread_over_floor < 1:
                verdict.append("a")
            if r.p_chance >= .05:
                verdict.append("b")
            if r.RBF_p < .05 and r.RBF_only_classical > r.RBF_only_quantum:
                verdict.append("c")
            head = label if i == 0 else ""
            fmt = lambda p: f"{p:.3f}" if p >= .001 else "$<$0.001"
            lines.append(f"{head} & {r.model[:3] if r.model == 'Hamiltonian' else r.model} & {lam(r.scale)} & "
                         f"{pct(r.test_accuracy)} & {r.spread_over_floor:,.0f} & "
                         f"{fmt(r.RBF_p)} & {fmt(r.Laplacian_p)} & {fmt(r.Linear_p)} & "
                         f"{'rejected (' + ','.join(verdict) + ')' if verdict else 'not rejected'} \\\\")
    (HERE / "tables" / "formal.tex").write_text("\n".join(lines) + "\n")


def sci(v):
    m, e = f"{v:.1e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def table_slopes(sl):
    lines = []
    for label in [l for _, l in DATA]:
        part = sl[sl.data == label]
        for i, r in enumerate(part.itertuples()):
            head = label if i == 0 else ""
            lines.append(f"{head} & {r.model[:3] if r.model == 'Hamiltonian' else r.model} & "
                         f"${r.slope:.2f}$ [${r.lo:.2f}, {r.hi:.2f}$] & {r.r2_exp:.3f} & {r.r2_pow:.3f} & "
                         f"{sci(r.var_last)} \\\\")
    (HERE / "tables" / "slopes.tex").write_text("\n".join(lines) + "\n")


def table_hardware():
    h = pd.read_csv(HERE / "hardware_summary.csv")
    e = lambda x: f"{1e3 * x:.2f}"
    lines = []
    for label, part in h.groupby("data", sort=False):
        for i, r in enumerate(part.itertuples()):
            head = label if i == 0 else ""
            lines.append(f"{head} & {r.n} & {e(r.exact_var)} & {e(r.noise_model_excess_var)} & "
                         f"{e(r.hardware_excess_var)} [{e(r.hardware_lo)}, {e(r.hardware_hi)}] & {e(r.depol_pred_var)} & "
                         f"{r.noise_model_diag:.2f} & {r.hardware_diag:.2f} \\\\")
    (HERE / "tables" / "hardware.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    plt = setup_mpl()
    (HERE / "figures").mkdir(exist_ok=True)
    (HERE / "tables").mkdir(exist_ok=True)
    sl = slopes()
    print(sl.round(3).to_string())
    fig_lambda1(plt)
    fig_bandwidth(plt)
    fig_formula(plt)
    table_selected()
    table_formal()
    table_slopes(sl)
    table_hardware()
