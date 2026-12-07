"""Optimisers, all written in the same form so they can be compared fairly.

Every optimiser is a class with
  init(X)                        -> state dict          (X: (B, d) batch of points)
  step(X, G, state, eta)         -> new X               (G: gradient at X)
Hyper-parameters are fixed in the constructor; the learning rate eta is passed
per step (eta = c / L, see problems.py).

Baselines  : GD, Heavy-ball momentum, Nesterov accelerated gradient
LLM round 1: AAM  (Agreement-Adaptive Momentum)
             SEC  (Secant step size)
             SAPS (Sign-Agreement Per-coordinate Steps)
LLM round 2: SEC-AAM (proposed after the LLM saw round-1 tuning results)
The exact prompts and replies are in llm_log.md.
"""
import numpy as np

EPS = 1e-12


def _rowdot(A, B):
    return np.sum(A * B, axis=1, keepdims=True)


# =============================================================== baselines
class GD:
    name = "GD"

    def __init__(self):
        pass

    def init(self, X):
        return {}

    def step(self, X, G, s, eta):
        return X - eta * G


class HeavyBall:
    """Polyak momentum:  v <- beta v + g ;  x <- x - eta v"""
    name = "Momentum"

    def __init__(self, beta=0.9):
        self.beta = beta

    def init(self, X):
        return {"v": np.zeros_like(X)}

    def step(self, X, G, s, eta):
        s["v"] = self.beta * s["v"] + G
        return X - eta * s["v"]


class Nesterov:
    """Nesterov momentum in the 'look-ahead' form used by most ML libraries."""
    name = "Nesterov"

    def __init__(self, beta=0.9):
        self.beta = beta

    def init(self, X):
        return {"v": np.zeros_like(X)}

    def step(self, X, G, s, eta):
        s["v"] = self.beta * s["v"] + G
        return X - eta * (G + self.beta * s["v"])


# =============================================================== LLM round 1
class AAM:
    """Agreement-Adaptive Momentum (LLM candidate 1).

    cos_t  = <g_t, g_{t-1}> / (|g_t| |g_{t-1}|)
    beta_t = beta_max * (1 + cos_t) / 2         (beta -> beta_max when gradients agree,
                                                 beta -> 0 when they point opposite ways)
    v <- beta_t v + g ;  x <- x - eta v
    """
    name = "AAM (LLM)"

    def __init__(self, beta_max=0.9, adaptive=True):
        self.beta_max, self.adaptive = beta_max, adaptive

    def init(self, X):
        return {"v": np.zeros_like(X), "gprev": None}

    def step(self, X, G, s, eta):
        if s["gprev"] is None or not self.adaptive:
            beta = self.beta_max
        else:
            cos = _rowdot(G, s["gprev"]) / (np.linalg.norm(G, axis=1, keepdims=True)
                                             * np.linalg.norm(s["gprev"], axis=1, keepdims=True) + EPS)
            beta = self.beta_max * 0.5 * (1 + cos)
        s["v"] = beta * s["v"] + G
        s["gprev"] = G.copy()
        return X - eta * s["v"]


class SEC:
    """Secant step size (LLM candidate 2).

    s_t = x_t - x_{t-1},  y_t = g_t - g_{t-1}
    eta_t = (s^T s) / (s^T y)   if s^T y > 0, else fall back to eta_0
    clipped to [1e-3 eta_0, 1e3 eta_0];  x <- x - eta_t g
    (The LLM did not name it, but this is the Barzilai-Borwein (1988) step.)
    """
    name = "SEC (LLM)"

    def __init__(self, clip=1e3):
        self.clip = clip

    def init(self, X):
        return {"xprev": None, "gprev": None}

    def _eta(self, X, G, s, eta0):
        if s["xprev"] is None:
            return np.full((X.shape[0], 1), eta0)
        dx, dg = X - s["xprev"], G - s["gprev"]
        sy, ss = _rowdot(dx, dg), _rowdot(dx, dx)
        e = np.where(sy > EPS, ss / np.maximum(sy, EPS), eta0)
        return np.clip(e, eta0 / self.clip, eta0 * self.clip)

    def step(self, X, G, s, eta):
        e = self._eta(X, G, s, eta)
        s["xprev"], s["gprev"] = X.copy(), G.copy()
        return X - e * G


class SAPS:
    """Sign-Agreement Per-coordinate Steps (LLM candidate 3).

    every coordinate i keeps its own step eta_i:
      eta_i <- eta_i * up    if sign(g_i) == sign(g_prev_i)
      eta_i <- eta_i * down  otherwise
    clipped to [1e-3 eta_0, 50 eta_0];  x_i <- x_i - eta_i g_i
    (Closely related to Jacobs' delta-bar-delta (1988) and Rprop (1993).)
    """
    name = "SAPS (LLM)"

    def __init__(self, up=1.2, down=0.5):
        self.up, self.down = up, down

    def init(self, X):
        return {"e": None, "gprev": None}

    def step(self, X, G, s, eta):
        if s["e"] is None:
            s["e"] = np.full_like(X, eta)
        else:
            agree = np.sign(G) * np.sign(s["gprev"]) > 0
            s["e"] = np.clip(s["e"] * np.where(agree, self.up, self.down), eta * 1e-3, eta * 50)
        s["gprev"] = G.copy()
        return X - s["e"] * G


# =============================================================== LLM round 2
class SECAAM:
    """Secant-scaled Agreement-Adaptive Momentum (LLM round-2 candidate).

    Proposed after the LLM was shown round-1 tuning results (SEC fast on quadratics but erratic
    on Rosenbrock; AAM robust but slow on ill-conditioned problems).
      eta_t  = secant step from SEC (clipped), then damped by a monotone safeguard:
               if f went up last step, the step multiplier is halved, else it recovers by x1.1 (max 1)
      beta_t = beta_max * max(cos_t, 0)        (hard restart when gradients disagree)
      v <- beta_t v + g ;  x <- x - eta_t * mult * v
    (mult is the safeguard's step multiplier.)  Needs f-values, so step() receives F as well.
    """
    name = "SEC-AAM (LLM r2)"
    needs_f = True

    def __init__(self, beta_max=0.9, clip=1e3):
        self.beta_max, self.sec = beta_max, SEC(clip)

    def init(self, X):
        return {"v": np.zeros_like(X), "gprev": None, "xprev": None, "fprev": None, "mult": None}

    def step(self, X, G, s, eta, F=None):
        e = self.sec._eta(X, G, s, eta)
        if s["mult"] is None:
            s["mult"] = np.ones((X.shape[0], 1))
        if s["fprev"] is not None:
            went_up = (F > s["fprev"])[:, None]
            s["mult"] = np.where(went_up, s["mult"] * 0.5, np.minimum(1.0, s["mult"] * 1.1))
            # restart momentum when f went up
            s["v"] = np.where(went_up, 0.0, s["v"])
        if s["gprev"] is None:
            beta = 0.0
        else:
            cos = _rowdot(G, s["gprev"]) / (np.linalg.norm(G, axis=1, keepdims=True)
                                             * np.linalg.norm(s["gprev"], axis=1, keepdims=True) + EPS)
            beta = self.beta_max * np.maximum(cos, 0.0)
        s["v"] = beta * s["v"] + G
        s["xprev"], s["gprev"], s["fprev"] = X.copy(), G.copy(), F.copy()
        return X - e * s["mult"] * s["v"]


# =============================================================== runner
def run(opt, prob, X0, eta, max_iter=10000, tol=1e-8, record=False):
    """Run `opt` from every row of X0.

    Success = relative optimality gap (f - f*) / (f(x0) - f*) <= tol.
    Returns iterations-to-success (np.inf if not reached), final gap, diverged flag,
    and optionally the gap history (B, T).
    """
    X = X0.copy()
    B = X.shape[0]
    s = opt.init(X)
    f0 = prob.f(X) - prob.fstar
    f0 = np.maximum(f0, 1e-300)
    iters = np.full(B, np.inf)
    active = np.ones(B, bool)
    diverged = np.zeros(B, bool)
    hist = [] if record else None
    F = prob.f(X)
    for t in range(max_iter + 1):
        gap = (F - prob.fstar) / f0
        bad = ~np.isfinite(gap) | (gap > 1e10)
        diverged |= bad & active
        done = (gap <= tol) & active & ~bad
        iters[done] = t
        active &= ~done & ~bad
        if record:
            hist.append(np.where(np.isfinite(gap), gap, np.nan))
        if not active.any() or t == max_iter:
            break
        G = prob.grad(X)
        if getattr(opt, "needs_f", False):
            Xn = opt.step(X, G, s, eta, F=F)
        else:
            Xn = opt.step(X, G, s, eta)
        # freeze finished / diverged rows so they cannot produce overflow warnings
        X = np.where(active[:, None], Xn, X)
        with np.errstate(all="ignore"):
            F = prob.f(X)
    with np.errstate(all="ignore"):
        final_gap = (prob.f(X) - prob.fstar) / f0
    out = {"iters": iters, "final_gap": final_gap, "diverged": diverged}
    if record:
        out["hist"] = np.array(hist)
    return out
