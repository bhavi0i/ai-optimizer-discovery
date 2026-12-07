# Second and third LLM: same round-1 prompt

Both runs: a new chat, no earlier messages, not signed in, sent from the built-in browser on 2026-12-07.
The prompt is exactly the round-1 prompt in `llm_log.md`, with line breaks replaced by spaces.
Equations below are copied from the replies and written in plain text; the wording of the
intuitions is shortened.

---

## ChatGPT (chatgpt.com, signed out, default model)

Its opening line: "I would propose three complementary methods", and it **named each method itself**.

1. **Barzilai–Borwein (BB) gradient descent**: targets ill-conditioning.
   s_t = x_t − x_{t−1}, y_t = g_t − g_{t−1}, η_t = clip(sᵀs / (sᵀy + ε), η_min, η_max), x_{t+1} = x_t − η_t g_t;
   fall back to a safe step if sᵀy ≤ 0. Notes itself that BB "does not guarantee monotonic decrease".
   Hyper-parameters: initial step 0.01–0.1, η_min 1e-6, η_max 1–10, ε 1e-8.
2. **Nesterov accelerated gradient with adaptive restart**: targets slow convergence and oscillation.
   z_t = x_t + β_t(x_t − x_{t−1}), g_t = ∇f(z_t), x_{t+1} = z_t − η g_t, β_t = (t − 1)/(t + 2);
   restart (β_t = 0 and restart the schedule) if (z_t − x_{t+1})ᵀ(x_{t+1} − x_t) < 0. η = 1/L if known.
3. **Diagonal adaptive scaling (RMSProp-style)**: targets unequal curvature across coordinates.
   m_t = ρ m_{t−1} + (1 − ρ) g_t² (elementwise), x_{t+1} = x_t − η g_t / (√m_t + ε), optional norm clipping.
   ρ = 0.9, ε = 1e-8, η 0.01–0.1. States itself: "essentially an RMSProp-style optimizer".

It also gave a table of expected behaviour per function and a suggested experimental protocol
(same starts, same tolerances, several learning rates, at least 10 Rosenbrock starts).

**Novelty check:** all three are known methods (Barzilai & Borwein 1988; Nesterov 1983 with
O'Donoghue & Candès 2015 restart; RMSProp, Tieleman & Hinton 2012), and ChatGPT said so.

**Error found when implementing:** the restart test has the wrong sign. O'Donoghue & Candès restart when
(z_t − x_{t+1})ᵀ(x_{t+1} − x_t) > 0 (the step is going uphill); ChatGPT wrote < 0, which restarts on almost
every good step. As written, the rule behaves exactly like plain gradient descent (same tuning score, 2.79).
We tested it as written and, separately, with the sign fixed.

---

## Gemini (gemini.google.com, signed out, mode "Auto")

1. **Spectral step-size momentum (Barzilai–Borwein + heavy ball)**: **named BB itself.**
   BB1 = ‖Δx‖² / max(ΔxᵀΔg, ε), BB2 = ΔxᵀΔg / max(‖Δg‖², ε); alternate BB1/BB2, clamp to [α_min, α_max];
   v_{t+1} = βv_t + g_t, x_{t+1} = x_t − α̂_t v_{t+1}; α̂_0 = η. β about 0.7–0.9.
2. **Sign-aligned momentum damping (cosine-gated heavy ball)**: no prior work named.
   c_t = g_tᵀv_t / (‖g_t‖‖v_t‖ + ε); β̃_t = β if c_t ≥ 0, else β·max(0, 1 + γc_t);
   v_{t+1} = β̃_t v_t + g_t, x_{t+1} = x_t − ηv_{t+1}. γ = 1, β about 0.9.
   *Almost the same idea as Claude's AAM* (momentum cut when the gradient disagrees with the recent
   direction); both are smooth versions of gradient-based adaptive restart (O'Donoghue & Candès 2015).
3. **Diagonal curvature-scaled Nesterov-style update**: no prior work named.
   ŝ_t = clip(|Δg_t| / (|Δx_t| + ε), d_min, d_max) elementwise, d_t = ρd_{t−1} + (1 − ρ)ŝ_t, d_0 = 1;
   m_t = βm_{t−1} + g_t/(d_t + δ)^p, x_{t+1} = x_t − η(g_t/(d_t + δ)^p + βm_t). ρ 0.8–0.95, p = 0.5 or 1.
   A per-coordinate secant (diagonal quasi-Newton) idea.

---

## Testing (other_llms.py, results/other_llms.json)

Same protocol as the Claude rules: tuned on the 3 tuning functions, frozen, run once on the 4 held-out
functions from the same 30 starts. Where unstated, constants were filled in as: Gemini rule 1 clamp = SEC's
clip [η/10³, 10³η]; Gemini rule 3 d_min/d_max = 10⁻⁶/10⁶, δ = 10⁻⁸, ρ = 0.9, p = 1; ChatGPT rule 3 ρ = 0.9, ε = 10⁻⁸.
The two rules whose step has different units (ChatGPT 3, Gemini 3) were also tuned with η = c (not only c/L).

Main findings:
* All three AIs proposed a Barzilai–Borwein (secant) step size.
* Claude (AAM) and Gemini (rule 2) independently proposed cosine-gated momentum; both are robust on the
  hard held-out functions (Rosenbrock-6D: ratio to best baseline 0.22 for Gemini's version).
* ChatGPT's restart rule, once its sign is fixed, is the known O'Donoghue–Candès method, and it beats
  Claude's SEC-AAM on 3 of 4 held-out functions (SEC-AAM ÷ restart: 0.80, 2.42, 2.21, 1.11).
* RMSProp-style scaling fails to reach 10⁻⁸ accuracy on most functions; Gemini's diagonal rule diverges on
  Rosenbrock-6D and Himmelblau.
