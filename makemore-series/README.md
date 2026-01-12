# makemore-series 🧠

**Minimal, educational reimplementation of Andrej Karpathy's "makemore" notebooks from the "Neural Networks: Zero to Hero" series.**

This folder contains a step-by-step set of notebooks that build intuition for neural networks, from simple bigrams through MLPs and training dynamics, up to more advanced topics like Wavenet-style convolutions and optimization techniques. The materials are intended for hands-on learning and experimentation with small, interpretable models trained on the `names.txt` dataset (baby names).

---

## 📁 Contents

- `makemore-part1-bigrams.ipynb` — Start: simple bigram model and the intuition behind modeling local dependencies.
- `makemore-part2-mlp.ipynb` — Multilayer Perceptrons for character-level modeling; training loop and loss curves.
- `makemore-part3-batch-norm.ipynb` — Batch normalization and its effect on training stability and speed.
- `makemore-part4-backprop-ninja.ipynb` — A deeper look at backpropagation, gradients, and numerical checks.
- `makemore-part5-wavenet.ipynb` — Wavenet-like dilated convolutions for sequence modeling (advanced experiments).
- `micrograd.ipynb` — Minimal autodiff engine (inspired by micrograd) for didactic backprop experiments.
- `weight-init-techniques.ipynb` — Experiments with different weight initialization schemes and their impact.
- `names.txt` — Dataset: a newline-separated list of baby names used as the training set.

---

## 🚀 Quickstart

1. Install the basics (Python 3.8+ recommended):

```bash
pip install jupyter numpy matplotlib
# optional: torch if you plan to run GPU-enabled experiments
```

2. Start Jupyter and open the notebooks:

```bash
jupyter notebook
# then open the notebooks in this folder and run cells interactively
```

3. Explore:
- Run `makemore-part1-bigrams.ipynb` first to understand the dataset & baseline.
- Move through the notebooks sequentially to gradually increase complexity and intuition.

---

## 🔬 What to look for

- How model capacity (layers, hidden sizes) affects generation quality and overfitting.
- Training dynamics: loss curves, batch size effects, and how batch norm or init schemes change behavior.
- Small, interpretable experiments: sampling from trained models to inspect generated names.
- The `micrograd` notebook for learning how autodiff and backprop work under the hood.

---

## ➕ Suggested next steps

- Add a `train.py`/`evaluate.py` script to reproduce notebook experiments from the command line.
- Add utilities for checkpointing and sampling (temperature, top-k).
- Add visualization scripts to plot attention / receptive fields for the Wavenet experiments.

---

## 📚 References

- Andrej Karpathy — "Neural Networks: Zero to Hero" (YouTube) and the original "makemore" walkthroughs.
- micrograd (for minimal autodiff inspiration).

---