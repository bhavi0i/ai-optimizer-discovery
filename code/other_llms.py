"""Rules proposed by two other LLMs (ChatGPT, Gemini) for the same round-1 prompt.

Replies are in llm_log_other_models.md. Each rule is implemented as written in the reply,
then put through the SAME protocol as the Claude rules (experiments.py):
  * tuned on the 3 tuning functions only: 13 c values, + 3 beta values where the rule has a beta
  * frozen, then run once on the 4 held-out functions from the same 30 start points (seed 1000)
  * paired bootstrap of median iterations vs. the best classical baseline on each function

Units note: two rules (RMSProp-style scaling, diagonal secant scaling) divide the gradient by a
gradient or curvature size, so eta = c / L has the wrong units for them. To be generous, those two
get both grids: eta = c / L and eta = c (26 settings instead of 13).

ChatGPT's rule 1 (Barzilai-Borwein) is the same formula as Claude's SEC, so it is not re-run;
SEC's results stand for it.

    python other_llms.py        # tune + test + stats -> ../results/other_llms.json
"""
import itertools
import json
import numpy as np
import optimizers as O
import problems as P
import experiments as E

EPS = 1e-12
_rowdot = O._rowdot


def _cos(a, b):
    return _rowdot(a, b) / (np.linalg.norm(a, axis=1, keepdims=True) * np.linalg.norm(b, axis=1, keepdims=True) + EPS)


# ================================================================ ChatGPT
class NesterovRestartGPT:
    """ChatGPT rule 2: Nesterov with beta_t = (t-1)/(t+2) and adaptive restart.

    The runner's X is the extrapolated point z (the gradient is taken there):
        x_{t+1} = z_t - eta g_t,    z_{t+1} = x_{t+1} + beta (x_{t+1} - x_t)
    Restart (counter back to 1, so beta = 0) when
        as proposed:  (z_t - x_{t+1})^T (x_{t+1} - x_t) < 0
        sign fixed :  (z_t - x_{t+1})^T (x_{t+1} - x_t) > 0   (O'Donoghue & Candes 2015)
    """

    def __init__(self, fixed_sign=False):
        self.fixed = fixed_sign
        self.name = "ChatGPT: Nesterov + restart" + (" (sign fixed)" if fixed_sign else "")

    def init(self, X):
        return {"xprev": X.copy(), "k": np.ones((X.shape[0], 1))}

    def step(self, X, G, s, eta):
        xn = X - eta * G
        test = _rowdot(X - xn, xn - s["xprev"])
        restart = (test > 0) if self.fixed else (test < 0)
        s["k"] = np.where(restart, 1.0, s["k"] + 1.0)
        beta = (s["k"] - 1.0) / (s["k"] + 2.0)
        z = xn + beta * (xn - s["xprev"])
        s["xprev"] = xn
        return z


class RMSPropGPT:
    """ChatGPT rule 3: m = rho m + (1-rho) g^2 ;  x <- x - eta g / (sqrt(m) + eps).  rho = 0.9, eps = 1e-8."""
    name = "ChatGPT: RMSProp-style scaling"

    def init(self, X):
        return {"m": np.zeros_like(X)}

    def step(self, X, G, s, eta):
        s["m"] = 0.9 * s["m"] + 0.1 * G * G
        return X - eta * G / (np.sqrt(s["m"]) + 1e-8)


# ================================================================ Gemini
class BBMomentumGemini:
    """Gemini rule 1: alternate BB1 = s^T s / max(s^T y, eps) and BB2 = s^T y / max(y^T y, eps),
    clamp to [eta/1e3, 1e3 eta] (same clip as SEC), then heavy ball  v = beta v + g, x <- x - alpha v."""
    name = "Gemini: BB step + momentum"

    def __init__(self, beta=0.9):
        self.beta = beta

    def init(self, X):
        return {"v": np.zeros_like(X), "xprev": None, "gprev": None, "t": 0}

    def step(self, X, G, s, eta):
        if s["xprev"] is None:
            a = eta
        else:
            dx, dg = X - s["xprev"], G - s["gprev"]
            sy = _rowdot(dx, dg)
            a = (_rowdot(dx, dx) / np.maximum(sy, 1e-12)) if s["t"] % 2 == 1 else (sy / np.maximum(_rowdot(dg, dg), 1e-12))
            a = np.clip(a, eta / 1e3, eta * 1e3)
        s["t"] += 1
        s["v"] = self.beta * s["v"] + G
        s["xprev"], s["gprev"] = X.copy(), G.copy()
        return X - a * s["v"]


class CosineGatedGemini:
    """Gemini rule 2: c = cos(g_t, v_t);  beta~ = beta if c >= 0 else beta * max(0, 1 + gamma c), gamma = 1;
    v = beta~ v + g ;  x <- x - eta v."""
    name = "Gemini: cosine-gated momentum"

    def __init__(self, beta=0.9):
        self.beta = beta

    def init(self, X):
        return {"v": np.zeros_like(X)}

    def step(self, X, G, s, eta):
        c = _cos(G, s["v"])
        b = np.where(c >= 0, self.beta, self.beta * np.maximum(0.0, 1.0 + c))
        s["v"] = b * s["v"] + G
        return X - eta * s["v"]


class DiagSecantGemini:
    """Gemini rule 3: per-coordinate curvature d = EMA of clip(|dg| / (|dx| + eps), 1e-6, 1e6), d0 = 1, rho = 0.9;
    m = beta m + g / (d + delta)^p ;  x <- x - eta (g / (d + delta)^p + beta m),  p = 1, delta = 1e-8."""
    name = "Gemini: diagonal secant scaling"

    def __init__(self, beta=0.9):
        self.beta = beta

    def init(self, X):
        return {"m": np.zeros_like(X), "d": np.ones_like(X), "xprev": None, "gprev": None}

    def step(self, X, G, s, eta):
        if s["xprev"] is not None:
            sh = np.clip(np.abs(G - s["gprev"]) / (np.abs(X - s["xprev"]) + 1e-12), 1e-6, 1e6)
            s["d"] = 0.9 * s["d"] + 0.1 * sh
        pg = G / (s["d"] + 1e-8)
        s["m"] = self.beta * s["m"] + pg
        s["xprev"], s["gprev"] = X.copy(), G.copy()
        return X - eta * (pg + self.beta * s["m"])


# ================================================================ protocol
def space():
    """name -> list of (kw, factory, unit_free)"""
    sp = {
        "ChatGPT: Nesterov + restart": [({}, lambda: NesterovRestartGPT(False), False)],
        "ChatGPT: Nesterov + restart (sign fixed)": [({}, lambda: NesterovRestartGPT(True), False)],
        "ChatGPT: RMSProp-style scaling": [({}, RMSPropGPT, False), ({"eta": "c"}, RMSPropGPT, True)],
    }
    for nm, cls, units in [("Gemini: BB step + momentum", BBMomentumGemini, False),
                           ("Gemini: cosine-gated momentum", CosineGatedGemini, False)]:
        sp[nm] = [({"beta": b}, (lambda b=b, cls=cls: cls(b)), units) for b in E.BETAS]
    sp["Gemini: diagonal secant scaling"] = [({"beta": b, **u}, (lambda b=b: DiagSecantGemini(b)), uf)
                                             for b in E.BETAS for u, uf in [({}, False), ({"eta": "c"}, True)]]
    return sp


def lr(c, p, unit_free):
    return c if unit_free else c / p.L


def main():
    probs = P.tuning_problems()
    starts = {p.name: p.sample_x0(np.random.default_rng(0), 5) for p in probs}
    best = {}
    for name, cfgs in space().items():
        rows = []
        for (kw, make, uf), c in itertools.product(cfgs, E.C_GRID):
            sc, su = [], []
            for p in probs:
                r = O.run(make(), p, starts[p.name], lr(c, p, uf), E.MAX_IT, E.TOL)
                sc.append(E.log_iters(r["iters"]).mean()); su.append(float(np.isfinite(r["iters"]).mean()))
            rows.append({"kw": kw, "c": float(c), "score": float(np.mean(sc)), "success": su, "make": make, "uf": uf})
        b = min(rows, key=lambda r: r["score"])
        best[name] = b
        print(f"TUNE {name:42s} c={b['c']:.3g} {b['kw']} score={b['score']:.2f} success={b['success']}")

    ref = E.load("test_results.json")
    out = {"tuning": {n: {k: v for k, v in b.items() if k not in ("make",)} for n, b in best.items()}, "test": {}}
    rng = np.random.default_rng(0)
    for p in P.test_problems():
        X0 = p.sample_x0(np.random.default_rng(1000), 30)
        d = ref[p.name]
        bname = min(["GD", "Momentum", "Nesterov"], key=lambda n: d[n]["median_iters"])
        bb = np.array(d[bname]["iters"]); bb = np.where(np.isfinite(bb), bb, 2 * E.MAX_IT)
        res = {"best_baseline": bname, "baseline_median": float(np.median(bb)),
               "SEC-AAM (Claude)": {"success": d["SEC-AAM (LLM r2)"]["success"], "median_iters": d["SEC-AAM (LLM r2)"]["median_iters"]}}
        for name, b in best.items():
            r = O.run(b["make"](), p, X0, lr(b["c"], p, b["uf"]), E.MAX_IT, E.TOL)
            a = np.where(np.isfinite(r["iters"]), r["iters"], 2 * E.MAX_IT)
            idx = rng.integers(0, 30, size=(5000, 30))
            ratios = np.median(a[idx], 1) / np.median(bb[idx], 1)
            res[name] = {"success": float(np.isfinite(r["iters"]).mean()), "diverged": float(r["diverged"].mean()),
                         "median_iters": float(np.median(a)), "ratio": float(np.median(a) / np.median(bb)),
                         "ci95": [float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5))]}
            print(f"TEST {p.name:30s} {name:42s} success={res[name]['success']:4.0%} "
                  f"div={res[name]['diverged']:4.0%} median={res[name]['median_iters']:.0f} "
                  f"ratio={res[name]['ratio']:.2f} {np.round(res[name]['ci95'], 2).tolist()}")
        print(f"     best baseline {bname}: median {np.median(bb):.0f}; SEC-AAM median {d['SEC-AAM (LLM r2)']['median_iters']:.0f}")
        out["test"][p.name] = res
    E.save(out, "other_llms.json")


if __name__ == "__main__":
    main()
