"""Test functions. Every problem is vectorised: X has shape (B, d) so a whole
batch of starting points is optimised at once.

Each Problem carries
  f(X)  -> (B,)        objective
  grad(X) -> (B, d)    gradient
  fstar                known (or numerically computed) minimum value
  L                    curvature scale = largest Hessian eigenvalue at the minimiser;
                       learning rates are given as eta = c / L so one constant c
                       can transfer between problems of different scale.
  sample_x0(rng, n)    random starting points
"""
import numpy as np
from dataclasses import dataclass
from typing import Callable


@dataclass
class Problem:
    name: str
    f: Callable
    grad: Callable
    fstar: float
    L: float
    sample_x0: Callable
    d: int


# ---------------------------------------------------------------- quadratics
def make_quadratic(name, eigs, rotate_seed=None, box=5.0):
    eigs = np.asarray(eigs, float)
    d = len(eigs)
    if rotate_seed is None:
        Q = np.eye(d)
    else:
        Q, _ = np.linalg.qr(np.random.default_rng(rotate_seed).normal(size=(d, d)))
    A = Q @ np.diag(eigs) @ Q.T

    def f(X):
        return 0.5 * np.einsum("bi,ij,bj->b", X, A, X)

    def grad(X):
        return X @ A  # A symmetric

    return Problem(name, f, grad, 0.0, eigs.max(),
                   lambda rng, n: rng.uniform(-box, box, size=(n, d)), d), A


# ---------------------------------------------------------------- Rosenbrock
def make_rosenbrock(d=2, box=2.0):
    def f(X):
        return np.sum(100.0 * (X[:, 1:] - X[:, :-1] ** 2) ** 2 + (1 - X[:, :-1]) ** 2, axis=1)

    def grad(X):
        G = np.zeros_like(X)
        a = X[:, 1:] - X[:, :-1] ** 2
        G[:, :-1] += -400.0 * X[:, :-1] * a - 2.0 * (1 - X[:, :-1])
        G[:, 1:] += 200.0 * a
        return G

    # Hessian at the minimiser (all ones) -> largest eigenvalue
    H = rosen_hessian(np.ones(d))
    return Problem(f"Rosenbrock-{d}D", f, grad, 0.0, np.linalg.eigvalsh(H).max(),
                   lambda rng, n: rng.uniform(-box, box, size=(n, d)), d)


def rosen_hessian(x):
    d = len(x)
    H = np.zeros((d, d))
    for i in range(d - 1):
        H[i, i] += 1200 * x[i] ** 2 - 400 * x[i + 1] + 2
        H[i, i + 1] += -400 * x[i]
        H[i + 1, i] += -400 * x[i]
        H[i + 1, i + 1] += 200
    return H


# ---------------------------------------------------------------- Himmelblau (non-convex, 4 global minima, f*=0)
def make_himmelblau():
    def f(X):
        x, y = X[:, 0], X[:, 1]
        return (x ** 2 + y - 11) ** 2 + (x + y ** 2 - 7) ** 2

    def grad(X):
        x, y = X[:, 0], X[:, 1]
        a, b = x ** 2 + y - 11, x + y ** 2 - 7
        return np.stack([4 * x * a + 2 * b, 2 * a + 4 * y * b], axis=1)

    # largest Hessian eigenvalue over the four minima (~ 80)
    mins = np.array([[3, 2], [-2.805118, 3.131312], [-3.779310, -3.283186], [3.584428, -1.848126]])
    Ls = []
    for x, y in mins:
        H = np.array([[12 * x ** 2 + 4 * y - 42, 4 * x + 4 * y], [4 * x + 4 * y, 12 * y ** 2 + 4 * x - 26]])
        Ls.append(np.linalg.eigvalsh(H).max())
    return Problem("Himmelblau-2D", f, grad, 0.0, max(Ls),
                   lambda rng, n: rng.uniform(-5, 5, size=(n, 2)), 2)


# ---------------------------------------------------------------- L2-regularised logistic regression (an ML loss)
def make_logistic(n=200, d=10, lam=1e-2, seed=7):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, d)) * np.linspace(0.3, 3.0, d)  # uneven feature scales -> ill-conditioned
    w_true = rng.normal(size=d)
    y = np.where(rng.uniform(size=n) < 1 / (1 + np.exp(-Z @ w_true)), 1.0, -1.0)
    M = y[:, None] * Z  # margins m_i = y_i z_i^T w

    def f(W):
        m = W @ M.T  # (B, n)
        return np.mean(np.logaddexp(0, -m), axis=1) + 0.5 * lam * np.sum(W ** 2, axis=1)

    def grad(W):
        m = W @ M.T
        s = -0.5 * (1 - np.tanh(m / 2))  # = -sigmoid(-m), numerically stable
        return s @ M / n + lam * W

    # f* by Newton's method (strongly convex, so this is exact to machine precision)
    w = np.zeros(d)
    for _ in range(50):
        m = M @ w
        sig = 1 / (1 + np.exp(m))
        g = -(sig @ M) / n + lam * w
        H = (M.T * (sig * (1 - sig))) @ M / n + lam * np.eye(d)
        w -= np.linalg.solve(H, g)
    fstar = f(w[None])[0]
    L = np.linalg.eigvalsh(H).max()
    return Problem(f"Logistic-Reg-{d}D", f, grad, fstar, L,
                   lambda r, k: r.normal(scale=3.0, size=(k, d)), d), w


def tuning_problems():
    """Functions the methods (and the LLM) are allowed to see while designing / tuning."""
    return [make_quadratic("Quadratic-2D (k=4)", [1.0, 4.0])[0],
            make_quadratic("Ill-cond Quadratic-2D (k=100)", [1.0, 100.0])[0],
            make_rosenbrock(2)]


def test_problems():
    """Held-out functions, only touched once for the final evaluation."""
    return [make_quadratic("Rotated Quadratic-10D (k=1000)", np.logspace(0, 3, 10), rotate_seed=3)[0],
            make_rosenbrock(6),
            make_himmelblau(),
            make_logistic()[0]]
