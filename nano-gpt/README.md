# nano-gpt — Pretraining GPT-2 (124M) 🚀

**From-scratch pretraining and evaluation scripts for GPT-2 (124M) — designed for pretraining on FineWeb-edu (or any large text corpus).**

This folder contains a compact, readable implementation of a GPT-2 style model and training loop (inspired by Andrej Karparthy's [nanoGPT](https://github.com/karpathy/nanoGPT)). The code is geared toward experimentation and pretraining: it includes a model definition, a lightweight data loader that uses `tiktoken` for GPT-2 tokenization, training with gradient accumulation, optional DDP, mixed precision, and an evaluation script for HellaSwag.

---

## 📁 Key files

- `train_gpt2.ipynb` — Main training script with model implementation (`GPT`, `Block`, `CausalSelfAttention`), data loader (`DataLoaderLite`) along with Fineweb-edu (10B sample) data sharding, learning rate schedule, DDP support (`torchrun`), and sampling.
- `input.txt` — A tiny shakespeare dataset.
- `hellaswag.py` — Download and evaluate HellaSwag validation set to measure multiple-choice style performance of a pretrained/fine-tuned GPT model.
- `play.ipynb` — Interactive notebook for experimenting and quick demos.
- `hellaswag/` — Cached HellaSwag jsonl files when downloaded by `hellaswag.py`.

---

## 🚀 Quickstart

1. Install essentials (Python 3.8+ recommended):

```bash
pip install torch transformers tiktoken tqdm requests
```

2. Single-GPU / CPU run (small quick run):

```bash
python train_gpt2.py
```

3. Multi-GPU DDP run (recommended for large pretraining):

```bash
# Example: 8 GPUs on a single node
torchrun --standalone --nproc_per_node=8 train_gpt2.py
```
---

## 🧩 Training details & notable features

- Tokenization: uses `tiktoken.get_encoding('gpt2')` for GPT-2 byte-level BPE tokenization.
- Data loader: `DataLoaderLite` loads tokenized data shards of Fineweb-edu (10B sample) dataset and serves sequential batches with configurable micro-batch (`B`) and context length (`T`).
- Gradient accumulation: uses a `total_batch_size` defined in tokens to compute `grad_accum_steps` to emulate large batch sizes on limited GPU memory.
- Optimizer: custom `configure_optimizers()` creates AdamW param groups (weight decay for 2D tensors only) and supports fused AdamW when available.
- LR schedule: linear warmup followed by cosine decay.
- Mixed precision: script uses `torch.autocast(..., dtype=torch.bfloat16)` for speed and memory efficiency when supported.
- DDP: script supports `torchrun` multi-process launch with `nccl` backend and per-rank devices.
- Model loading: `GPT.from_pretrained('gpt2')` allows importing HuggingFace GPT-2 checkpoint weights into the local model implementation.
- Checkpointing
- Sampling
---

## 🔬 Evaluation & generation

- Generation example: a short top-k sampling loop is included at the bottom of `train_gpt2.py` (demonstrates how to sample autoregressively with top-k=50).
- HellaSwag evaluation: run `python hellaswag.py -m gpt2 -d cuda` to evaluate a HuggingFace GPT-2 model on the HellaSwag validation set (script downloads the dataset automatically).

---

## ⚙️ Tips for pretraining at scale

- Use DDP + gradient accumulation and a large `total_batch_size` (as configured in `train_gpt2.py`) to match effective batch sizes used in real pretraining.
- Keep checkpoints and logging (add `torch.save()` checkpoints per N steps) so you can resume training and analyze progress.
- Consider using `torch.compile()` (PyTorch 2.0) and optimized kernels (Apex/fused optimizers) if available.