# NN_Zero_to_Hero — Educational implementations (Karpathy-inspired) 🎓

**A collection of compact, from-scratch implementations and notebooks that follow Andrej Karpathy's [Neural Networks: Zero to Hero](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ) youtube series and related mini-projects.**

---

## Overview

This repository is a hands-on learning playground for neural networks and small language models. Each folder focuses on a single concept or short project (bigrams, MLPs, BPE tokenization, minimal GPT training, etc.) with readable code and notebooks designed for learning and experimentation.

---

## Project structure

- `gpt-from-scratch/` — Minimal decoder-only Transformer (character-level). See `gpt-from-scratch.py` and `gpt-from-scratch.ipynb` for a highly readable attention walkthrough. 🔧
- `makemore-series/` — Step-by-step notebooks recreating the "makemore" series (bigrams → MLP → batch norm → Wavenet-style experiments) trained on `names.txt`. 🧠
- `tokenization/` — From-scratch BPE and tokenization experiments, supporting artifacts (`vocab.bpe`, `tok400.*`) and `tokenization.ipynb`. ✂️
- `nano-gpt/` — Compact GPT-2 style training and evaluation scripts for pretraining (FineWeb-edu style) and HellaSwag evaluation. 🚀
- `minbpe/` — Small BPE helper scripts and tests for learning the algorithm.
- Misc: `explainer.excalidraw` (diagram), other small notebooks and demos.

---

## Quickstart

1. Install basics (recommended Python 3.8+):

```bash
pip install jupyter numpy matplotlib torch transformers tiktoken sentencepiece tqdm
```

2. Open notebooks for guided experimentation:

```bash
jupyter notebook
# then open any notebook like makemore-part1-bigrams.ipynb
```

3. Run simple scripts:

- Train the toy character transformer: `python gpt-from-scratch/gpt-from-scratch.py`
- Quick nano-GPT demo: `python nano-gpt/train_gpt2.ipynb`
- Tokenization experiments: open `tokenization/tokenization.ipynb`

Notes:
> For large pretraining experiments use `torchrun --standalone --nproc_per_node=<gpus> nano-gpt/train_gpt2.py` and GPU resources.