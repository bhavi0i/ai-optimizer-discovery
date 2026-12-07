# Can AI discover a better gradient-based optimiser?

Code for the AI Math final project. Python 3 + NumPy + Matplotlib.

```
pip install numpy matplotlib
python verify.py                 # gradient checks, theory-vs-measured rates, smoke tests
python experiments.py tune       # tune all methods on the tuning functions  (~1 min)
python experiments.py test       # frozen configs on held-out functions
python experiments.py ablation
python experiments.py sweep      # learning-rate sensitivity (~2 min)
python experiments.py figures    # ../figures/*.png and ../results/analysis.json
python other_llms.py             # ChatGPT and Gemini rules, same protocol -> ../results/other_llms.json (~1 min)
```

| file | contents |
|---|---|
| `problems.py` | test functions (quadratics, Rosenbrock, Himmelblau, logistic regression) |
| `optimizers.py` | GD, Momentum, Nesterov + LLM rules AAM, SEC, SAPS, SEC-AAM; batched runner |
| `verify.py` | verification checks |
| `experiments.py` | tuning / test / sweep / ablation protocol |
| `figures.py` | plots and paired bootstrap statistics |
| `llm_log.md` | prompts given to the LLM and its proposals |
| `llm_log_other_models.md` | the same round-1 prompt sent to ChatGPT and Gemini, their replies and test results |
| `other_llms.py` | implementations and tests of the ChatGPT and Gemini rules |
| `intuition_figure.py` | the stretched-bowl picture on the intuition slide |
| `build_deck.py` | builds the slides (`../AI_Optimizer_Discovery.pptx`); speaker notes are kept private and are not in this repository |
