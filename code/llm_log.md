# LLM generation log

Model: Claude Opus 5.5 (Anthropic), used through Claude Code on 2026-12-06.
The LLM was given only the tuning functions (2-D quadratic, ill-conditioned 2-D quadratic,
2-D Rosenbrock). The held-out test functions were never shown to it.

---

## Round 1 — prompt

> You are helping design gradient-based optimisation update rules.
> Baselines: gradient descent x_{t+1} = x_t − η∇f(x_t), and heavy-ball momentum
> v_{t+1} = βv_t + ∇f(x_t), x_{t+1} = x_t − ηv_{t+1}.
> Allowed inputs: the current gradient g_t, previous gradients/iterates, and scalars computed from them.
> No Hessians, no line searches with extra function evaluations.
> The rules will be tested on a simple quadratic, an ill-conditioned quadratic (κ = 100) and the 2-D
> Rosenbrock function. Propose 3 candidate update rules that could converge faster or more reliably
> than GD and momentum. For each give: the exact update equations, the intuition, which failure
> mode of the baselines it targets, and any hyper-parameters.

## Round 1 — response (summarised, equations verbatim)

1. **AAM – Agreement-Adaptive Momentum.**
   cosₜ = ⟨gₜ, gₜ₋₁⟩ / (‖gₜ‖‖gₜ₋₁‖),  βₜ = β_max(1 + cosₜ)/2,  v ← βₜv + g,  x ← x − ηv.
   *Intuition:* fixed momentum overshoots in narrow valleys (gradients flip sign → zig-zag). When
   consecutive gradients disagree, momentum is switched off automatically; when they agree (long
   gentle valley, e.g. Rosenbrock's banana) momentum builds up to β_max.
2. **SEC – Secant step size.**
   sₜ = xₜ − xₜ₋₁, yₜ = gₜ − gₜ₋₁, ηₜ = sᵀs / sᵀy (fallback η₀ if sᵀy ≤ 0, clipped), x ← x − ηₜg.
   *Intuition:* sᵀy/sᵀs is a 1-D estimate of the curvature along the last step, so ηₜ ≈ 1/curvature
   adapts automatically; targets ill-conditioning without tuning η.
3. **SAPS – Sign-Agreement Per-coordinate Steps.**
   ηᵢ ← 1.2 ηᵢ if sign(gᵢ) = sign(gᵢ,prev) else 0.5 ηᵢ; x ← x − η ⊙ g.
   *Intuition:* a per-coordinate learning rate fixes axis-aligned ill-conditioning.

**Novelty check (done by us, not the LLM):** SEC is exactly the Barzilai–Borwein (1988) step;
SAPS is essentially delta-bar-delta (Jacobs 1988) / Rprop (Riedmiller & Braun 1993); AAM is
related to, but not the same as, gradient-based adaptive restart (O'Donoghue & Candès 2015),
which resets momentum to 0 when ⟨g, v⟩ > 0 instead of scaling β continuously.
The LLM did not cite any of these when proposing the rules.

---

## Round 2 — prompt (after tuning only)

> Here are the tuning results (best learning-rate constant c, eta = c/L, mean log10 iterations,
> success over 5 starts per function):
> GD 2.79 (Rosenbrock 20%); Momentum 2.42 (Rosenbrock 80%); Nesterov 2.19 (Rosenbrock 80%);
> AAM 1.82 (100% everywhere, slowest of the LLM rules on the quadratics);
> SEC 1.61 (fastest on quadratics: 6 and 5 iterations, but Rosenbrock 80%, erratic, non-monotone);
> SAPS 1.94 (Rosenbrock 80%).
> Propose ONE improved rule that combines the strengths and fixes the weaknesses. Keep it simple.

## Round 2 — response (summarised)

**SEC-AAM – Secant-scaled Agreement-Adaptive Momentum.**
* step size ηₜ from SEC (curvature-adaptive);
* βₜ = β_max · max(cosₜ, 0) (hard switch-off when gradients disagree);
* a monotone safeguard: if f increased on the last step, halve a step multiplier and zero the
  momentum; otherwise let the multiplier recover by ×1.1 (capped at 1);
* v ← βₜv + g,  x ← x − ηₜ·mult·v.
*Intuition:* SEC gives the right scale on quadratics, AAM's agreement test and the safeguard
stop SEC's non-monotone jumps on Rosenbrock.

---

## What the LLM got wrong / what needed human checking
* It presented SEC and SAPS as new; both are 35+ year-old methods (found by literature search).
* It predicted SAPS would help on Rosenbrock; in testing SAPS diverged on 27/30 Rosenbrock-6D starts.
* SEC-AAM uses f-values (one extra quantity beyond the prompt's "gradients only" rule).
  We allowed it because f(x) is already computed to monitor convergence, but it is a rule bend.
