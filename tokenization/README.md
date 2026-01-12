# Tokenization & BPE ✂️

**From-scratch exploration of tokenization and byte-pair encoding (BPE), inspired by Andrej Karpathy's "Neural Networks: Zero to Hero" series.**

This folder contains notebooks and model files that implement and demonstrate subword tokenization (BPE / SentencePiece-style ideas). The goal is to understand how tokenization affects model inputs, vocabulary size trade-offs, and how BPE merges are learned and applied.

---

## 📁 Files

- `tokenization.ipynb` — Notebook that walks through tokenization concepts, implements BPE / subword merging from scratch, and contains experiments with vocab sizes and merge steps.
- `toy.txt` — Small example text used in the notebook for demonstrations and unit tests.
- `vocab.bpe` — BPE vocabulary file (merge operations / learned merges) used by the notebook.
- `tok400.model`, `tok400.vocab`, `encoder.json` — Pretrained tokenizer artifacts (e.g., SentencePiece or similar) saved for quick loading and comparison.

---

## 🚀 Quickstart

1. Recommended packages:

```bash
pip install sentencepiece tokenizers jupyter
```

2. Open and run the interactive notebook:

```bash
jupyter notebook tokenization.ipynb
```

3. Typical workflow in the notebook:
- Inspect `toy.txt` as a simple corpus.
- Run the from-scratch BPE merge learning routine to produce `vocab.bpe`.
- Compare results to a pretrained tokenizer (`tok400.*`) and inspect tokenization statistics.

---

## 🔬 Key concepts covered

- Character-level vs subword-level tokenization
- Byte-Pair Encoding (BPE): counting the most frequent symbol pairs and merging them iteratively
- Vocabulary size trade-offs and how BPE reduces sequence length compared to character tokenization
- Using/inspecting `encoder.json` and SentencePiece-like artifacts to see final token ↔ string mappings