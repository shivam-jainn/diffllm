# DiffLLM

> Building a tiny diffusion-based language model from scratch using PyTorch.

This project is an educational implementation of a **Diffusion Language Model (Diffusion-LM)**. The goal is to understand every component of a modern diffusion model by implementing it ourselves instead of relying on high-level libraries.

Unlike GPT-style autoregressive models that predict the next token, this project explores **denoising diffusion** for text generation.

> **Status:** Work in Progress 🚧

<p align="center">
  <img src="assets/DiffLLM.png" alt="DiffLLM Architecture" width="1000">
</p>

# Features

* Byte-level tokenizer (UTF-8)
* Custom Transformer implementation
* DDPM forward diffusion
* Learned sinusoidal timestep embeddings
* Multi-head self-attention
* Feed-forward transformer blocks
* AdamW optimizer
* Cosine learning rate scheduler
* Automatic checkpointing
* Resume training support
* Apple Silicon (MPS) support
* CPU fallback

---

# Project Structure

```text
diffllm/

├── checkpoints/
│
├── data/
│   ├── cache/
│   ├── processed/
│   └── raw/
│
├── src/
│   ├── config.py
│   ├── dataset.py
│   ├── diffusion.py
│   ├── model.py
│   ├── train.py
│   ├── sample.py
│   └── main.py
│
├── pyproject.toml
└── README.md
```

---

# Model

Current architecture:

```text
UTF-8 Bytes
        │
        ▼
Embedding
        │
        ▼
Position Embedding
        │
        ▼
Time Embedding
        │
        ▼
Transformer Blocks
        │
        ▼
Predict Noise ε
```

Current configuration:

| Parameter       | Value     |
| --------------- | --------- |
| Vocabulary      | 256 bytes |
| Sequence Length | 512       |
| Embedding Size  | 128       |
| Heads           | 4         |
| Layers          | 2         |
| Diffusion Steps | 1000      |

---

# Dataset

The model currently trains on **Simple English Wikipedia**.

Dataset:

* Downloads automatically on first run
* Cached locally
* Encoded into UTF-8 bytes
* Stored as a PyTorch tensor for faster subsequent runs

---

# Training

Train the model:

```bash
uv run src/main.py
```

Training automatically:

* downloads the dataset (first run only)
* caches encoded data
* saves checkpoints
* resumes from the latest checkpoint if available

---

# Sampling

Generate text using the latest checkpoint:

```bash
uv run src/sample.py
```

Current sampling performs:

* Reverse DDPM diffusion
* Embedding reconstruction
* Nearest-neighbor decoding

---

# Current Results

The model successfully learns the diffusion objective:

```
Train Loss ≈ 0.026
Validation Loss ≈ 0.028
```

Reverse diffusion executes successfully.

Current text generation produces mostly repeated symbols and partial byte patterns rather than coherent language. This is expected because the current implementation predicts noise in **embedding space**, while decoding is performed via nearest-neighbor lookup against the embedding matrix.

This repository is therefore best viewed as an educational implementation of a diffusion language model rather than a production-quality text generator.

---

# What I Learned

While building this project I implemented:

* Byte-level tokenization
* Transformer blocks from scratch
* Multi-head attention
* Positional embeddings
* Sinusoidal timestep embeddings
* DDPM forward diffusion
* Reverse diffusion sampling
* PyTorch training loop
* Checkpoint management
* Dataset preprocessing
* Learning rate scheduling

More importantly, this project highlighted one of the key challenges in diffusion language modeling:

> Denoising embeddings alone does not guarantee that the recovered vectors lie on the embedding manifold, making text decoding significantly harder than image diffusion.

---

# Future Work

* Better timestep conditioning (AdaLN)
* DDIM sampler
* DPM-Solver++
* Flash Attention
* Larger transformer
* Better datasets
* Discrete diffusion
* Token-level diffusion
* Latent diffusion
* Classifier-Free Guidance
* Mixed precision training
* RoPE positional embeddings

---

# Installation

Clone the repository:

```bash
git clone https://github.com/<your-username>/diffllm.git

cd diffllm
```

Install dependencies:

```bash
uv sync
```

Train:

```bash
uv run src/main.py
```

Generate:

```bash
uv run src/sample.py
```

---

# References

* Denoising Diffusion Probabilistic Models (DDPM)
* Improved DDPM
* Diffusion-LM
* Attention Is All You Need
* PyTorch

---

# License

MIT
