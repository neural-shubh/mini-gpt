# MiniGPT

A small decoder-only GPT implementation built from scratch using PyTorch.

This project started as an exploration of how GPT-style language models work internally — from token embeddings and causal self-attention to transformer decoder blocks and autoregressive text generation.

Nothing fancy. Just understanding the machinery behind a language model by building one.

## What’s Inside?

- **Character Tokenizer** – Converts text into character-level token IDs and back.
- **Token & Positional Embeddings** – Represents tokens and their positions in an embedding space.
- **Multi-Head Self-Attention** – Implements scaled dot-product attention with causal masking.
- **Feed-Forward Network** – Uses linear layers and GELU activation.
- **Transformer Decoder Blocks** – Combines attention, residual connections and layer normalization.
- **GPT Model** – Stacks multiple decoder blocks.
- **Language Model Head** – Projects hidden representations into vocabulary-sized logits.
- **Cross-Entropy Loss** – Measures next-token prediction error.
- **Autoregressive Generation** – Generates text one token at a time.

## Architecture

```text
Input Token IDs
      |
      v
Token + Positional Embeddings
      |
      v
Transformer Decoder Blocks
      |
      +-- Causal Multi-Head Attention
      |
      +-- Residual Connection + LayerNorm
      |
      +-- Feed-Forward Network (GELU)
      |
      +-- Residual Connection + LayerNorm
      |
      v
Language Model Head
      |
      v
Vocabulary Logits
      |
      v
Next Token Prediction
```

## Project Structure

```text
MiniGPT/
|
├── src/
│   ├── tokenizer.py
│   ├── embeddings.py
│   ├── attention.py
│   ├── feed_forward.py
│   ├── transformer_block.py
│   ├── model.py
│   ├── loss.py
│   └── generation.py
|
├── training/
│   └── train.py
|
├── tests/
├── examples/
├── scripts/
├── notebooks/
|
├── requirements.txt
├── .gitignore
└── README.md
```

## Getting Started

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/MiniGPT.git
cd MiniGPT
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Configuration

The initial model configuration used during development:

| Parameter | Value |
|---|---:|
| Vocabulary Size | 65 |
| Maximum Sequence Length | 256 |
| Embedding Dimension | 128 |
| Attention Heads | 4 |
| Hidden Dimension | 512 |
| Decoder Layers | 4 |
| Optimizer | AdamW |
| Learning Rate | 3e-4 |

## Current Status

The core model components, forward pass, cross-entropy loss and autoregressive generation have been implemented.

The initial training pipeline currently uses randomly generated token sequences for testing. A Project Gutenberg text download experiment is also included; connecting real corpus data to the training pipeline remains a separate step.

This is an ongoing learning project, so the implementation is intentionally kept small and understandable.

## Tech Stack

- Python
- PyTorch
- Requests

---

*Built to understand transformers by implementing one piece at a time.*