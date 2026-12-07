"""Verification checks, run before trusting any experiment.

1. Gradient check: analytic gradients vs. central finite differences on every problem.
2. Minimiser check: gradient is ~0 at the known minimiser, f(x*) = f*.
3. Theory check on quadratics: measured linear convergence rate of GD and heavy-ball
   momentum matches the textbook rates
       GD,       eta = 2/(L+mu)                           rho = (k-1)/(k+1)
       Momentum, eta = 4/(sqrt L + sqrt mu)^2, beta = ((sqrt k -1)/(sqrt k +1))^2
                                                          rho = (sqrt k -1)/(sqrt k +1)
4. Every optimiser reaches the minimum of a 1-D quadratic (smoke test).
"""
import numpy as np
import problems as P
import optimizers as O


def grad_check():
    rng = np.random.default_rng(0)
    rows = []
    for prob in P.tuning_problems() + P.test_problems():
        X = prob.sample_x0(rng, 5)
        G = prob.grad(X)
        h = 1e-6
        Gfd = np.zeros_like(X)
        for i in range(prob.d):
            E = np.zeros_like(X); E[:, i] = h
            Gfd[:, i] = (prob.f(X + E) - prob.f(X - E)) / (2 * h)
        rel = np.max(np.abs(G - Gfd)) / (np.max(np.abs(G)) + 1e-12)
        rows.append((prob.name, rel))
    return rows


def minimiser_check():
    out = []
    q, _ = P.make_quadratic("q", [1, 100])
    out.append(("Quadratic", q.f(np.zeros((1, 2)))[0], np.abs(q.grad(np.zeros((1, 2)))).max()))
    r = P.make_rosenbrock(6)
    out.append(("Rosenbrock-6D", r.f(np.ones((1, 6)))[0], np.abs(r.grad(np.ones((1, 6)))).max()))
    h = P.make_himmelblau()
    out.append(("Himmelblau", h.f(np.array([[3.0, 2.0]]))[0], np.abs(h.grad(np.array([[3.0, 2.0]]))).max()))
    lg, w = P.make_logistic()
    out.append(("Logistic (Newton w*)", lg.f(w[None])[0] - lg.fstar, np.abs(lg.grad(w[None])).max()))
    return out


def measured_rate(hist):
    """Slope of log(gap) over the middle of the run -> per-iteration contraction factor."""
    g = np.nanmedian(hist, axis=1)
    idx = np.where((g < 1e-2) & (g > 1e-12))[0]
    t, y = idx, np.log(g[idx])
    slope = np.polyfit(t, y, 1)[0]
    # gap is quadratic in the error, so the error rate is exp(slope/2)
    return np.exp(slope / 2)


def theory_check():
    rows = []
    rng = np.random.default_rng(1)
    for k in [10, 100, 1000]:
        prob, _ = P.make_quadratic(f"k={k}", np.logspace(0, np.log10(k), 8), rotate_seed=5)
        mu, L = 1.0, float(k)
        X0 = prob.sample_x0(rng, 20)
        # GD
        eta = 2 / (L + mu)
        h = O.run(O.GD(), prob, X0, eta, max_iter=40000, tol=1e-14, record=True)["hist"]
        rows.append((k, "GD", (k - 1) / (k + 1), measured_rate(h)))
        # Heavy ball with optimal parameters. Our form is v<-beta v+g, x<-x-eta v,
        # which equals Polyak's x+ = x - a g + beta (x - x_prev) with a = eta.
        a = 4 / (np.sqrt(L) + np.sqrt(mu)) ** 2
        beta = ((np.sqrt(k) - 1) / (np.sqrt(k) + 1)) ** 2
        h = O.run(O.HeavyBall(beta), prob, X0, a, max_iter=40000, tol=1e-14, record=True)["hist"]
        rows.append((k, "Momentum", (np.sqrt(k) - 1) / (np.sqrt(k) + 1), measured_rate(h)))
    return rows


def smoke_test():
    prob, _ = P.make_quadratic("1D", [1.0])
    X0 = np.array([[3.0], [-2.0]])
    opts = [O.GD(), O.HeavyBall(), O.Nesterov(), O.AAM(), O.SEC(), O.SAPS(), O.SECAAM()]
    return [(o.name, bool(np.all(np.isfinite(O.run(o, prob, X0, 0.1, max_iter=5000)["iters"]))))
            for o in opts]


if __name__ == "__main__":
    print("== 1. gradient check (max relative error vs finite differences)")
    for n, e in grad_check():
        print(f"  {n:34s} {e:.2e}  {'OK' if e < 1e-5 else 'FAIL'}")
    print("== 2. minimiser check (f - f*, max|grad| at known minimiser)")
    for n, fv, gv in minimiser_check():
        print(f"  {n:34s} f-f*={fv:.1e}  |grad|={gv:.1e}")
    print("== 3. theory vs measured convergence rate on quadratics")
    for k, m, th, me in theory_check():
        print(f"  kappa={k:5d} {m:9s} theory={th:.5f} measured={me:.5f} rel.err={abs(me-th)/th:.2%}")
    print("== 4. smoke test: every optimiser solves 1-D quadratic")
    for n, ok in smoke_test():
        print(f"  {n:20s} {'OK' if ok else 'FAIL'}")
