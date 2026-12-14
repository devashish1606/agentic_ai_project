# Module 01: LLM Foundations, Tokenization & Transformer Internals

Welcome to **Module 01** — the bedrock of modern AI Engineering. Before building autonomous agents, RAG pipelines, or MCP servers, you need crystal-clear mental models and mathematical fluency for **what happens inside an LLM** from the moment raw text enters a tokenizer to the moment a GPU samples the next token ID from a vocabulary distribution.

---

## 🗺️ Module Mindmap

```mermaid
flowchart TB
    M01["Module 01: LLM Foundations & Transformers"]

    M01 --> L1["01. LLM & GPT Architecture"]
    M01 --> L2["02. Tokenization & Custom BPE"]
    M01 --> L3["03. Transformers, Embeddings & Attention"]
    M01 --> CODE["Runnable Pure-Python Labs"]

    L1 --> L1A["What LLMs Actually Compute"]
    L1 --> L1B["Decoder-Only GPT Block (Pre-Norm, SwiGLU, Weight Tying)"]
    L1 --> L1C["Training & Inference (SFT, RLHF/DPO, Prefill/Decode, KV-Cache, Sampling)"]

    L2 --> L2A["Char vs Word vs Subword (BPE, WordPiece, Unigram)"]
    L2 --> L2B["Byte-Level BPE, Fertility & Failure Modes"]
    L2 --> L2C["Regex Pre-Tokenization, Rank-Order Merges & Special Tokens"]

    L3 --> L3A["Why RNN/LSTM Failed & 2017 Attention Paper"]
    L3 --> L3B["Embedding Geometry, Anisotropy & Matryoshka"]
    L3 --> L3C["Positional Encodings (Sinusoidal, Learned, RoPE, ALiBi)"]
    L3 --> L3D["Scaled Dot-Product, Causal Mask, MHA vs MQA vs GQA"]

    CODE --> C1["code/custom_bpe_tokenizer.py"]
    CODE --> C2["code/attention_and_rope_from_scratch.py"]
```

---

## 📚 Lesson Navigation & Complete Topic Map

| File | Topics Covered (100% Coverage) | Depth Progression |
|---|---|---|
| **[01_llm_and_gpt_architecture.md](01_llm_and_gpt_architecture.md)** | • Understanding Large Language Models (LLMs)<br>• Deep Dive into the GPT Architecture (Decoder-only, pre-norm vs post-norm, MLP/SwiGLU, residual streams, vocab projection, weight tying)<br>• How LLMs Work under the Hood? (Pre-training next-token prediction, SFT, RLHF/DPO, prefill vs decode phases, KV-cache memory math, sampling: temperature, top-k, top-p, logit bias) | Mental models → Tensor shapes & block equations → Chinchilla laws, SwiGLU gating, DPO derivation, Arithmetic Intensity & PagedAttention |
| **[02_tokenization_and_custom_bpe.md](02_tokenization_and_custom_bpe.md)** | • Fundamentals of Tokenization in NLP (char vs word vs subword: BPE, WordPiece, Unigram/SentencePiece, byte-level BPE, special tokens, vocabulary trade-offs, multilingual & arithmetic failure modes)<br>• Implementing a Custom Tokenizer in Python (regex pre-tokenization, pair frequency counting, iterative merges, encoding, decoding, special tokens, saving/loading vocab) | Word-splitting pitfalls → UTF-8 byte bijection & rank-order merging → `O(N log N)` heap optimization, glitch tokens, and security injection via special tokens |
| **[03_transformers_embeddings_and_attention.md](03_transformers_embeddings_and_attention.md)** | • The Transformer Breakthrough: Google's Paper on Attention ("Attention Is All You Need" — why RNN/LSTM failed, Encoder-Decoder vs Decoder-only)<br>• Deep Diving into Vector Embeddings (lookup matrix, semantic geometry, cosine similarity, anisotropy, Matryoshka embeddings)<br>• Role of Positional Encodings in Transformers (Sinusoidal PE math, Learned PE, RoPE Rotary Position Embeddings, ALiBi, context length extrapolation)<br>• Understanding Multi-Head Attention for Rich Context (Q, K, V projections, scaled dot-product, `sqrt(d_k)` proof, causal masking, MHA vs MQA vs GQA) | Sequential bottleneck intuition → Matrix shapes & rotation geometry → Variance proof, complex RoPE theorem, FlashAttention SRAM tiling & GQA/MLA |
| **[code/custom_bpe_tokenizer.py](code/custom_bpe_tokenizer.py)** | Pure-Python stdlib Byte-Level BPE Tokenizer (`ByteLevelBPETokenizer`) with `train()`, `encode()`, `decode()`, `save()`, `load()`, `register_special_tokens()`, and built-in self-tests | Fully runnable, zero dependencies |
| **[code/attention_and_rope_from_scratch.py](code/attention_and_rope_from_scratch.py)** | Pure-Python stdlib `EmbeddingTable`, `sinusoidal_positional_encoding`, `apply_rope`, `scaled_dot_product_attention`, `MultiHeadAttention`, `GroupedQueryAttention`, visual heatmaps & self-tests | Fully runnable, zero dependencies |

---

## 🎯 Learning Objectives

By the end of this module, you will be able to:
1. Trace the exact tensor transformations `[B, T] -> [B, T, d_model] -> [B, T, V]` through a modern GPT/LLaMA Transformer layer.
2. Calculate exact **KV-cache memory consumption** for any model configuration (e.g., Llama-3 8B or 70B with GQA) and explain why **prefill is compute-bound** while **decode is memory-bandwidth-bound**.
3. Build a **Byte-Level BPE tokenizer** from scratch in pure Python, and diagnose why LLMs struggle with multi-digit arithmetic, trailing whitespace, and non-English token inflation.
4. Prove mathematically why **RoPE** encodes relative distance `(m - n)` inside dot products, and why dividing attention scores by $\sqrt{d_k}$ prevents softmax gradient collapse.
5. Contrast **MHA, MQA, and GQA** and explain how modern inference engines (vLLM, TensorRT-LLM) optimize attention at scale.

---

## 🧪 Running the Pure-Python Labs

Both scripts in `code/` use **only the Python standard library** — no NumPy, PyTorch, or GPU required:

```bash
# 1. Train & test your custom Byte-Level BPE Tokenizer
python3 modules/01_llm_foundations_and_transformers/code/custom_bpe_tokenizer.py

# 2. Run Embeddings, Sinusoidal PE, RoPE, Causal Attention, MHA & GQA from scratch
python3 modules/01_llm_foundations_and_transformers/code/attention_and_rope_from_scratch.py
```

> [!TIP]
> **Study Order:** Read `01` → `02` (and run `custom_bpe_tokenizer.py`) → `03` (and run `attention_and_rope_from_scratch.py`). Pay special attention to the `> [!WARNING]` and `> [!IMPORTANT]` boxes — they highlight production failure modes that directly impact agent reliability and API costs in Modules 02–16.
