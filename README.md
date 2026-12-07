# Can AI Discover a Better Gradient-Based Optimization Algorithm?

Final project for 01:640:495:01 Selected Topics in Math (Rutgers), by Bhavisha Alwani.

An LLM (Claude) proposed new gradient-based update rules. They were tested against gradient descent,
momentum and Nesterov, using convergence theory and held-out test functions the LLM never saw. The same
prompt was then sent to ChatGPT and Gemini, and their rules went through the same tests.

**Slides:** [AI_Optimizer_Discovery.pptx](AI_Optimizer_Discovery.pptx) ([PDF](AI_Optimizer_Discovery.pdf))

## Main findings

- The best LLM rule, SEC-AAM (secant step size + agreement-adaptive momentum), was 2.3× and about 4× faster
  than the best classic method on the two hard held-out functions, and tied on the two easy ones
  (paired bootstrap over 30 starting points).
- Two of the LLM's three first-round rules were decades-old methods presented as new (Barzilai–Borwein, Rprop).
- All three AIs proposed a Barzilai–Borwein step. Claude and Gemini independently proposed cosine-gated momentum.
- ChatGPT's adaptive-restart rule had a sign error. Corrected, it is Nesterov with adaptive restart
  (O'Donoghue & Candès 2015), and it beats SEC-AAM on 3 of 4 held-out functions.

## Layout

| Path | Contents |
|---|---|
| `code/` | optimizers, test problems, experiment pipeline, verification, figure and slide builders ([code/README.md](code/README.md)) |
| `code/llm_log.md` | prompts and replies for the LLM (Claude) |
| `code/llm_log_other_models.md` | the same prompt sent to ChatGPT and Gemini, their replies and test results |
| `figures/` | all plots used in the slides |
| `results/` | raw results as JSON |

## Reproduce

Python 3 with NumPy and Matplotlib (python-pptx and Pillow to rebuild the slides).

```bash
cd code
python verify.py                 # gradient and convergence-rate checks
python experiments.py tune       # tune every method on the tuning functions
python experiments.py test       # frozen settings on the held-out functions
python experiments.py sweep      # learning-rate sensitivity
python experiments.py ablation
python experiments.py figures
python other_llms.py             # ChatGPT and Gemini rules, same protocol
python intuition_figure.py
python build_deck.py             # rebuilds the .pptx
```
