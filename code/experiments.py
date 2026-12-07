"""Experiment pipeline.

  python experiments.py tune       # stage A: tune every method on the TUNING functions only
  python experiments.py test       # stage B: frozen configs -> held-out TEST functions + new start points
  python experiments.py sweep      # stage C: learning-rate sensitivity on the test functions
  python experiments.py ablation   # stage D: AAM with adaptive beta vs. the same rule with fixed beta
  python experiments.py figures    # all plots into ../figures

Protocol (fixed before running):
  * learning rate eta = c / L, L = largest Hessian eigenvalue at the minimiser
  * c grid: 13 log-spaced values 1e-3 ... 1e1 ; beta grid {0.5, 0.9, 0.99} for momentum-type methods
  * success: (f - f*) / (f(x0) - f*) <= 1e-8 within 10,000 iterations
  * tuning score: mean log10(iterations), failures counted as 2 x 10,000
  * tuning uses 5 start points (seed 0); testing uses 30 new start points (seed 1000)
"""
import json
import sys
import itertools
import numpy as np
import problems as P
import optimizers as O

C_GRID = np.logspace(-3, 1, 13)
BETAS = [0.5, 0.9, 0.99]
MAX_IT = 10000
TOL = 1e-8
FAIL = np.log10(2 * MAX_IT)
RES = "../results"


def method_space(include_round2=True):
    """name -> list of (constructor-kwargs-label, factory)"""
    sp = {
        "GD": [({}, lambda: O.GD())],
        "Momentum": [({"beta": b}, (lambda b=b: O.HeavyBall(b))) for b in BETAS],
        "Nesterov": [({"beta": b}, (lambda b=b: O.Nesterov(b))) for b in BETAS],
        "AAM (LLM)": [({"beta_max": b}, (lambda b=b: O.AAM(b))) for b in BETAS],
        "SEC (LLM)": [({}, lambda: O.SEC())],
        "SAPS (LLM)": [({}, lambda: O.SAPS())],
    }
    if include_round2:
        sp["SEC-AAM (LLM r2)"] = [({"beta_max": b}, (lambda b=b: O.SECAAM(b))) for b in BETAS]
    return sp


def log_iters(iters):
    return np.where(np.isfinite(iters), np.log10(np.maximum(iters, 1)), FAIL)


def tune(names=None):
    rng_starts = {p.name: p.sample_x0(np.random.default_rng(0), 5) for p in P.tuning_problems()}
    probs = P.tuning_problems()
    best = {}
    table = {}
    for name, configs in method_space().items():
        if names and name not in names:
            continue
        rows = []
        for (kw, make), c in itertools.product(configs, C_GRID):
            scores, succ = [], []
            for p in probs:
                r = O.run(make(), p, rng_starts[p.name], c / p.L, MAX_IT, TOL)
                scores.append(log_iters(r["iters"]).mean())
                succ.append(np.isfinite(r["iters"]).mean())
            rows.append({"kw": kw, "c": float(c), "score": float(np.mean(scores)),
                         "per_problem": [float(s) for s in scores], "success": [float(s) for s in succ]})
        rows.sort(key=lambda r: r["score"])
        best[name] = rows[0]
        table[name] = rows
        b = rows[0]
        print(f"{name:18s} best c={b['c']:.4g} {b['kw']}  score={b['score']:.3f}  "
              f"per-problem log10(it)={np.round(b['per_problem'], 2).tolist()} success={b['success']}")
    return best, table


def get_factory(name, kw):
    for k, make in method_space()[name]:
        if k == kw:
            return make
    raise KeyError(name, kw)


def test(best):
    probs = P.test_problems()
    out = {}
    for p in probs:
        X0 = p.sample_x0(np.random.default_rng(1000), 30)
        out[p.name] = {}
        for name, b in best.items():
            r = O.run(get_factory(name, b["kw"])(), p, X0, b["c"] / p.L, MAX_IT, TOL)
            it = r["iters"]
            out[p.name][name] = {"iters": [float(x) for x in it],
                                 "success": float(np.isfinite(it).mean()),
                                 "diverged": float(r["diverged"].mean()),
                                 "median_iters": float(np.median(np.where(np.isfinite(it), it, 2 * MAX_IT)))}
            print(f"{p.name:32s} {name:18s} success={np.isfinite(it).mean():5.0%} "
                  f"diverged={r['diverged'].mean():4.0%} median it={out[p.name][name]['median_iters']:.0f}")
    return out


def sweep(best):
    probs = P.tuning_problems() + P.test_problems()
    out = {}
    for p in probs:
        X0 = p.sample_x0(np.random.default_rng(2000), 10)
        out[p.name] = {}
        for name, b in best.items():
            succ, med = [], []
            for c in C_GRID:
                it = O.run(get_factory(name, b["kw"])(), p, X0, c / p.L, MAX_IT, TOL)["iters"]
                succ.append(float(np.isfinite(it).mean()))
                med.append(float(np.median(np.where(np.isfinite(it), it, 2 * MAX_IT))))
            out[p.name][name] = {"success": succ, "median": med}
        print("swept", p.name)
    return out


def ablation(best):
    """Is the adaptive beta in AAM what helps, or just momentum?  Same beta_max and c, adaptive off."""
    b = best["AAM (LLM)"]
    out = {}
    for p in P.tuning_problems() + P.test_problems():
        X0 = p.sample_x0(np.random.default_rng(1000), 30)
        row = {}
        for label, adapt in [("adaptive beta", True), ("fixed beta", False)]:
            it = O.run(O.AAM(b["kw"]["beta_max"], adaptive=adapt), p, X0, b["c"] / p.L, MAX_IT, TOL)["iters"]
            row[label] = {"success": float(np.isfinite(it).mean()),
                          "median": float(np.median(np.where(np.isfinite(it), it, 2 * MAX_IT)))}
        out[p.name] = row
        print(f"{p.name:32s} {row}")
    return out


def save(obj, fn):
    with open(f"{RES}/{fn}", "w") as f:
        json.dump(obj, f, indent=1)


def load(fn):
    with open(f"{RES}/{fn}") as f:
        return json.load(f)


if __name__ == "__main__":
    import os
    os.makedirs(RES, exist_ok=True)
    stage = sys.argv[1]
    if stage == "tune":
        names = sys.argv[2:] or None
        best, table = tune(names)
        if names:  # merge into existing results
            try:
                old_b, old_t = load("tuning_best.json"), load("tuning_table.json")
            except FileNotFoundError:
                old_b, old_t = {}, {}
            old_b.update(best); old_t.update(table); best, table = old_b, old_t
        save(best, "tuning_best.json"); save(table, "tuning_table.json")
    elif stage == "test":
        save(test(load("tuning_best.json")), "test_results.json")
    elif stage == "sweep":
        save(sweep(load("tuning_best.json")), "sweep_results.json")
    elif stage == "ablation":
        save(ablation(load("tuning_best.json")), "ablation_results.json")
    elif stage == "figures":
        import figures
        figures.main()
