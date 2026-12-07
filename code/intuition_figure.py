"""Intuition figure for a non-expert audience: ../figures/intuition.png

A stretched bowl f(x, y) = (x^2 + 25 y^2) / 2 (condition number 25), seen from above as contour lines.
Left: gradient descent with a fairly large step zig-zags across the narrow direction and crawls along the long one.
Right: momentum (a rolling ball) moves along the valley much faster, but overshoots and swings past the bottom.
"""
import numpy as np
import matplotlib.pyplot as plt

A = np.array([1.0, 25.0])
x0 = np.array([-9.0, 1.5])


def grad(x):
    return A * x


def path_gd(eta, n):
    xs = [x0.copy()]
    for _ in range(n):
        xs.append(xs[-1] - eta * grad(xs[-1]))
    return np.array(xs)


def path_mom(eta, beta, n):
    x, v, xs = x0.copy(), np.zeros(2), [x0.copy()]
    for _ in range(n):
        v = beta * v + grad(x)
        x = x - eta * v
        xs.append(x.copy())
    return np.array(xs)


plt.rcParams.update({"font.family": "Arial", "font.size": 13, "savefig.dpi": 200, "savefig.bbox": "tight"})
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
xx, yy = np.meshgrid(np.linspace(-10, 10, 400), np.linspace(-2.2, 2.2, 400))
Z = 0.5 * (xx ** 2 + 25 * yy ** 2)
for ax, (P, col, title) in zip(axes, [
        (path_gd(0.072, 25), "#7a7a7a", "Gradient descent: zig-zags, crawls along the valley"),
        (path_mom(0.03, 0.8, 25), "#257de0", "Momentum: rolls faster, but overshoots the bottom")]):
    ax.contour(xx, yy, Z, levels=np.geomspace(0.3, 80, 12), colors="#d0d0d0", linewidths=0.9)
    ax.plot(P[:, 0], P[:, 1], "-o", color=col, ms=4, lw=1.8)
    ax.plot(*x0, "o", color="black", ms=8)
    ax.annotate("start", x0, xytext=(-9.3, 1.85), fontsize=12)
    ax.plot(0, 0, "*", color="#e0a800", ms=18, mec="black", mew=0.6)
    ax.annotate("lowest point", (0, 0), xytext=(0.6, -1.6), fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#cccccc")
    ax.set_xlim(-10, 10); ax.set_ylim(-2.2, 2.2)
fig.text(0.5, -0.02, "Contour lines of a stretched bowl seen from above: each ring is one height. "
         "Same number of steps (25) in both panels.", ha="center", fontsize=12, color="#555555")
fig.savefig("../figures/intuition.png")
print("saved ../figures/intuition.png")
