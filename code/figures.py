"""All figures for the presentation (PNG, 16:9-friendly)."""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import problems as P
import optimizers as O
import experiments as E
import verify as V

FIG = "../figures"
# identity: baselines = greys + dashed, LLM methods = colour + solid. Same everywhere.
STYLE = {
    "GD":               dict(color="#b0b0b0", ls=(0, (2, 2))),
    "Momentum":         dict(color="#7a7a7a", ls=(0, (6, 2))),
    "Nesterov":         dict(color="#3d3d3d", ls=(0, (6, 2, 1, 2))),
    "AAM (LLM)":        dict(color="#257de0", ls="-"),
    "SEC (LLM)":        dict(color="#f47230", ls="-"),
    "SAPS (LLM)":       dict(color="#00b894", ls="-"),
    "SEC-AAM (LLM r2)": dict(color="#6a4ce2", ls="-"),
}
TXT, TXT2 = "#191919", "#666666"
plt.rcParams.update({
    "font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13,
    "axes.edgecolor": "#cccccc", "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#ececec", "grid.linewidth": 0.8, "legend.frameon": False,
    "lines.linewidth": 2, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def save(fig, name):
    fig.savefig(f"{FIG}/{name}.png")
    plt.close(fig)
    print("wrote", name)


def _run_hist(name, b, p, X0, max_it=E.MAX_IT):
    r = O.run(E.get_factory(name, b["kw"])(), p, X0, b["c"] / p.L, max_it, E.TOL, record=True)
    return r["hist"]


# ---------------------------------------------------------------- 1. convergence curves on test set
def convergence(best):
    probs = P.test_problems()
    fig, axs = plt.subplots(1, 4, figsize=(19, 4.6))
    lim = {"Rotated Quadratic-10D (k=1000)": 1500, "Rosenbrock-6D": 3000, "Himmelblau-2D": 120,
           "Logistic-Reg-10D": 400}
    for ax, p in zip(axs, probs):
        X0 = p.sample_x0(np.random.default_rng(1000), 30)
        for name, b in best.items():
            h = _run_hist(name, b, p, X0, lim[p.name])
            h = np.where(np.isnan(h), 1e10, h)
            # rows that already finished keep their last value -> carry forward
            med = np.median(np.maximum(h, 1e-16), axis=1)
            ax.semilogy(med, label=name, **STYLE[name])
        ax.set_title(p.name, color=TXT)
        ax.set_xlabel("iteration")
        ax.set_ylim(1e-9, 10)
        ax.axhline(E.TOL, color="#999999", lw=1, ls=":")
    axs[0].set_ylabel("median relative gap  (f - f*)/(f0 - f*)")
    axs[-1].legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    save(fig, "convergence_test")


# ---------------------------------------------------------------- 2. Rosenbrock trajectories
def trajectories(best):
    p = P.make_rosenbrock(2)
    x0 = np.array([[-1.5, 2.0]])
    xs = np.linspace(-2, 2, 400); ys = np.linspace(-1, 3, 400)
    XX, YY = np.meshgrid(xs, ys)
    Z = p.f(np.stack([XX.ravel(), YY.ravel()], 1)).reshape(XX.shape)
    names = ["GD", "Nesterov", "AAM (LLM)", "SEC-AAM (LLM r2)"]
    fig, axs = plt.subplots(1, 4, figsize=(19, 4.8), sharey=True)
    for ax, name in zip(axs, names):
        b = best[name]
        o = E.get_factory(name, b["kw"])(); s = o.init(x0); X = x0.copy(); eta = b["c"] / p.L
        path = [X[0].copy()]; F = p.f(X); n = 0
        for n in range(1, 3001):
            G = p.grad(X)
            X = o.step(X, G, s, eta, F=F) if getattr(o, "needs_f", False) else o.step(X, G, s, eta)
            F = p.f(X); path.append(X[0].copy())
            if F[0] <= 1e-8 * (p.f(x0)[0]):
                break
        path = np.array(path)
        ax.contour(XX, YY, np.log10(Z + 1e-3), levels=25, colors="#d6d6d6", linewidths=0.8)
        ax.plot(path[:, 0], path[:, 1], lw=1.5, color=STYLE[name]["color"])
        ax.plot(*path[0], "o", ms=9, color=TXT, mec="white", mew=2)
        ax.plot(1, 1, "*", ms=16, color="#ec4647", mec="white", mew=1.5)
        done = F[0] <= 1e-8 * p.f(x0)[0]
        ax.set_title(f"{name}\n{'converged in ' + str(n) if done else 'not converged after 3000'} it.", color=TXT)
        ax.set_xlim(-2, 2); ax.set_ylim(-1, 3); ax.grid(False)
    save(fig, "rosenbrock_paths")


# ---------------------------------------------------------------- 3. LR sensitivity
def sensitivity(sweep):
    keys = ["Ill-cond Quadratic-2D (k=100)", "Rosenbrock-2D", "Rotated Quadratic-10D (k=1000)", "Rosenbrock-6D"]
    fig, axs = plt.subplots(1, 4, figsize=(19, 4.4), sharey=True)
    for ax, k in zip(axs, keys):
        for name, r in sweep[k].items():
            ax.semilogx(E.C_GRID, np.array(r["success"]) * 100, marker="o", ms=5, label=name, **STYLE[name])
        ax.set_title(k + ("  [test]" if k in [p.name for p in P.test_problems()] else "  [tuning]"), color=TXT)
        ax.set_xlabel("learning-rate constant c   (eta = c / L)")
    axs[0].set_ylabel("% of starts solved")
    axs[-1].legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    save(fig, "lr_sensitivity")


def robustness_table(sweep):
    """# of c values (out of 13) with >= 90% success, per problem."""
    out = {}
    for k, d in sweep.items():
        out[k] = {n: int(np.sum(np.array(r["success"]) >= 0.9)) for n, r in d.items()}
    return out


# ---------------------------------------------------------------- 4. summary heat-table
def summary_table(test):
    probs = list(test.keys())
    names = list(STYLE.keys())
    succ = np.array([[test[p][n]["success"] for p in probs] for n in names])
    med = np.array([[test[p][n]["median_iters"] for p in probs] for n in names])
    # speed relative to the best BASELINE on that problem (lower = faster)
    base = np.array([min(test[p][b]["median_iters"] for b in ["GD", "Momentum", "Nesterov"]) for p in probs])
    rel = med / base
    fig, ax = plt.subplots(figsize=(13, 5.2))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq", ["#e8f1fc", "#257de0", "#0d3f7a"])
    ax.imshow(-np.log2(np.clip(rel, 1 / 16, 16)), cmap=cmap, vmin=-2, vmax=4, aspect="auto")
    for i in range(len(names)):
        for j in range(len(probs)):
            lab = f"{succ[i, j]:.0%} solved\n{med[i, j]:.0f} it." if med[i, j] < 2 * E.MAX_IT else f"{succ[i, j]:.0%} solved\n>10k it."
            val = -np.log2(np.clip(rel[i, j], 1 / 16, 16))
            ax.text(j, i, lab, ha="center", va="center", fontsize=10.5, color="white" if val > 1.6 else TXT)
    ax.set_xticks(range(len(probs)), [p.replace(" (", "\n(") for p in probs])
    ax.set_yticks(range(len(names)), names)
    ax.grid(False)
    ax.set_title("Held-out test functions, 30 new starts each  (darker = faster than best baseline)", color=TXT)
    for sp in ax.spines.values():
        sp.set_visible(False)
    save(fig, "test_summary")


# ---------------------------------------------------------------- 5. ablation
def ablation(abl):
    probs = list(abl.keys())
    a = [abl[p]["adaptive beta"]["median"] for p in probs]
    f = [abl[p]["fixed beta"]["median"] for p in probs]
    x = np.arange(len(probs))
    fig, ax = plt.subplots(figsize=(13, 4.6))
    ax.bar(x - 0.2, f, 0.38, color="#9c9c9c", label="same rule, beta fixed at beta_max", edgecolor="white", lw=2)
    ax.bar(x + 0.2, a, 0.38, color="#257de0", label="AAM: beta adapts to gradient agreement", edgecolor="white", lw=2)
    ax.set_yscale("log")
    ax.set_xticks(x, [p.replace(" (", "\n(").replace("Ill-cond ", "Ill-cond\n").replace("Rotated ", "Rotated\n") for p in probs], fontsize=10.5)
    ax.set_ylabel("median iterations to 1e-8\n(20,000 = did not converge)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax.grid(axis="x")
    save(fig, "ablation")


# ---------------------------------------------------------------- 6. theory check
def theory():
    rows = V.theory_check()
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for meth, col, mk in [("GD", "#7a7a7a", "o"), ("Momentum", "#257de0", "s")]:
        ks = [r[0] for r in rows if r[1] == meth]
        ax.semilogx(ks, [1 - r[2] for r in rows if r[1] == meth], color=col, lw=2, label=f"{meth}: theory")
        ax.semilogx(ks, [1 - r[3] for r in rows if r[1] == meth], mk, ms=10, color=col, mec="white", mew=2,
                    label=f"{meth}: measured")
    ax.set_yscale("log")
    ax.set_xlabel("condition number  kappa = L / mu")
    ax.set_ylabel("1 - rho   (higher = faster)")
    ax.legend()
    save(fig, "theory_check")
    return rows


# ---------------------------------------------------------------- 7. Rosenbrock-6D outcomes
def rosen_outcomes(best):
    p = P.make_rosenbrock(6)
    X0 = p.sample_x0(np.random.default_rng(1000), 30)
    names = list(STYLE.keys())
    res = {}
    for name in names:
        b = best[name]
        o = E.get_factory(name, b["kw"])(); X = X0.copy(); s = o.init(X); eta = b["c"] / p.L; F = p.f(X)
        with np.errstate(all="ignore"):
            for _ in range(E.MAX_IT):
                G = p.grad(X)
                X = o.step(X, G, s, eta, F=F) if getattr(o, "needs_f", False) else o.step(X, G, s, eta)
                F = p.f(X)
        glob = np.abs(X - 1).max(1) < 1e-3
        loc = (np.abs(X[:, 0] + 1) < 0.1) & (np.abs(X[:, 1:] - 1).max(1) < 0.2)
        div = ~np.isfinite(F) | (F > 1e6)
        res[name] = [int(glob.sum()), int(loc.sum()), int(div.sum()), int(30 - glob.sum() - loc.sum() - div.sum())]
    fig, ax = plt.subplots(figsize=(13, 4.6))
    cols = ["#257de0", "#9cc3ef", "#ec4647", "#d6d6d6"]
    labs = ["global min (1,...,1)", "true local min (-1,1,...,1)", "diverged", "still moving after 10k it."]
    left = np.zeros(len(names))
    for k in range(4):
        v = np.array([res[n][k] for n in names])
        ax.barh(names, v, left=left, color=cols[k], label=labs[k], edgecolor="white", lw=2)
        left += v
    ax.invert_yaxis(); ax.set_xlabel("number of the 30 held-out starting points"); ax.grid(axis="y")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4)
    save(fig, "rosen6_outcomes")
    return res


# ---------------------------------------------------------------- statistics
def paired_stats(test, B=5000):
    """Paired bootstrap: ratio of median iterations, candidate vs best baseline, same starts."""
    rng = np.random.default_rng(0)
    out = {}
    for p, d in test.items():
        bname = min(["GD", "Momentum", "Nesterov"], key=lambda n: d[n]["median_iters"])
        b = np.array(d[bname]["iters"]); b = np.where(np.isfinite(b), b, 2 * E.MAX_IT)
        out[p] = {"best_baseline": bname}
        for c in ["AAM (LLM)", "SEC (LLM)", "SAPS (LLM)", "SEC-AAM (LLM r2)"]:
            a = np.array(d[c]["iters"]); a = np.where(np.isfinite(a), a, 2 * E.MAX_IT)
            idx = rng.integers(0, len(a), size=(B, len(a)))
            ratios = np.median(a[idx], 1) / np.median(b[idx], 1)
            out[p][c] = {"ratio": float(np.median(a) / np.median(b)),
                         "ci95": [float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5))],
                         "win_rate": float(np.mean(a < b))}
    return out


def main():
    os.makedirs(FIG, exist_ok=True)
    best, test, sweep, abl = (E.load(f) for f in
                              ["tuning_best.json", "test_results.json", "sweep_results.json", "ablation_results.json"])
    convergence(best)
    trajectories(best)
    sensitivity(sweep)
    summary_table(test)
    ablation(abl)
    rows = theory()
    ros = rosen_outcomes(best)
    stats = paired_stats(test)
    rob = robustness_table(sweep)
    E.save({"theory": rows, "rosen6": ros, "paired": stats, "robust_c_count": rob}, "analysis.json")
    print(json.dumps({"rosen6": ros, "paired": stats, "robust": rob}, indent=1))


if __name__ == "__main__":
    main()
