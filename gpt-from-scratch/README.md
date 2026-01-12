# GPT From Scratch 🔧

**A compact, educational implementation of a decoder-only Transformer (character-level)**

This folder contains a minimal-from-scratch implementation of a decoder-only Transformer (GPT-style) with character-level tokenization. The goal is to make the attention mechanism and the transformer building blocks (self-attention, multi-head attention, residual connections, LayerNorm, feed-forward) easy to read and experiment with.

---

## 📁 Files

- `gpt-from-scratch.py` — Main PyTorch implementation. Trainable transformer model, sampling code, and all hyperparameters at the top of the file.
- `bigram.py` — Extremely small baseline (bigram) model for contrast / first-step intuition.
- `gpt-from-scratch.ipynb` — Notebook with explanations, walkthroughs, and interactive experiments.
- `input.txt` — Example training text (character-level dataset). The main script uses `nano-gpt/input.txt` by default; adjust the path in the script if you want to use the local `input.txt`.

---

## 🚀 Quickstart

1. Install requirements (Python 3.8+):

```bash
pip install torch
# optional: jupyter, matplotlib for the notebook
```

2. Train the model (simple):

```bash
python gpt-from-scratch.py
```

3. Generate text after training:

- The script prints generated text at the end using the model's `generate()` method.
- To save or reuse models, add `torch.save(model.state_dict(), 'model.pt')` and later `model.load_state_dict(torch.load('model.pt'))`.

---

## 🧠 What to look at (core ideas)

- Attention head (`Head`): computes keys, queries, values, then scaled dot-product attention, applies causal masking (lower-triangular mask) so tokens can't attend to future tokens, applies softmax and dropout, and produces weighted sums of values.

- MultiHeadAttention (`MultiHeadAttention`): runs several attention heads in parallel, concatenates their outputs and projects them back to the model dimension.

- Transformer Block (`Block`): self-attention + residual connection + LayerNorm followed by a feed-forward layer and another residual connection.

- Token + Positional embeddings: characters are embedded into vectors and positional embeddings are added to give the model a sense of token order.

- Training loop: standard token-level language modeling using `CrossEntropyLoss` over the predicted logits.

- Sampling (`generate()`): autoregressive sampling by repeatedly predicting the next token from the last timestep's logits and appending the sampled token to the sequence.

---

## ⚙️ Hyperparameters & Tuning

Top of `gpt-from-scratch.py` contains commonly-tuned hyperparameters (batch_size, block_size, max_iters, learning_rate, n_embd, n_head, n_layer, dropout). For fast experiments, reduce `n_layer`, `n_embd`, and `max_iters`.

Tips:
- Use smaller `block_size` and `n_embd` for quick debugging.
- Set `device` to `cuda` if you have a GPU.