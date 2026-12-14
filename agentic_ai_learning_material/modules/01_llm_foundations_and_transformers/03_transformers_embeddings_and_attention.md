# 03. Transformers, Vector Embeddings, Positional Encodings & Multi-Head Attention

> **Module 01 — Lesson 3** | Companion Code: [`code/attention_and_rope_from_scratch.py`](code/attention_and_rope_from_scratch.py)

---

## Table of Contents
1. [The Transformer Breakthrough: "Attention Is All You Need"](#1-the-transformer-breakthrough-attention-is-all-you-need)
2. [Deep Diving into Vector Embeddings](#2-deep-diving-into-vector-embeddings)
3. [Role of Positional Encodings in Transformers](#3-role-of-positional-encodings-in-transformers)
4. [Understanding Multi-Head Attention for Rich Context](#4-understanding-multi-head-attention-for-rich-context)

---

## 1. The Transformer Breakthrough: "Attention Is All You Need"

### 🟢 Beginner Intuition: Passing Notes in a Whisper Chain vs. a Town Hall Meeting
Before 2017, NLP relied on **Recurrent Neural Networks (RNNs)** and **LSTMs**.
- An **RNN** reads a sentence one word at a time from left to right, compressing *everything it has read so far* into a single fixed-size vector $h_t$ (like playing a game of "Telephone" down a line of 1,000 people). By word 1,000, memories of word 1 have faded or been overwritten. Worse, person 500 **cannot start thinking until person 499 finishes** — GPUs with 10,000 parallel cores sit mostly idle!
- **Vaswani et al. (2017)** threw away recurrence completely. Instead of passing a whisper down a chain, **Self-Attention** lets *every token look directly at every other token in a single parallel step* — a direct $O(1)$ hop between any two words regardless of whether they are 2 tokens apart or 100,000 tokens apart!

```mermaid
flowchart LR
    subgraph RNN["RNN / LSTM (Sequential O(T) Path)"]
        direction LR
        R1["h_1"] --> R2["h_2"] --> R3["h_3"] --> R4["h_4"]
    end

    subgraph TR["Transformer Self-Attention (Parallel O(1) Direct Paths)"]
        direction TB
        T1["Token 1"] --- T2["Token 2"]
        T1 --- T3["Token 3"]
        T1 --- T4["Token 4"]
        T2 --- T3
        T2 --- T4
        T3 --- T4
    end
```

---

### 🟡 Intermediate Mechanics: Why RNN/LSTM Failed & Encoder-Decoder vs. Decoder-Only

#### Two Fatal Bottlenecks of RNNs / LSTMs
1. **Sequential Training Bottleneck ($O(T)$ Wall-Clock Dependency)**:
   Because $h_t = \tanh(W_h h_{t-1} + W_x x_t)$, computing $h_t$ strictly depends on $h_{t-1}$. You cannot parallelize across the sequence dimension $T$ during training, making trillion-token pre-training impossible.
2. **Information Bottleneck & Vanishing/Exploding Gradients**:
   Even with LSTM forget gates ($c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$), backpropagating through $T$ time steps multiplies the recurrent Jacobian $\prod_{k=t}^T \frac{\partial h_k}{\partial h_{k-1}}$. Singular values $< 1$ decay exponentially (**vanishing gradients** — forgets early context); singular values $> 1$ explode (**gradient clipping** required). Plus, forcing an entire 10-page document into one fixed vector $h_T$ creates a severe capacity bottleneck.

#### Encoder-Decoder (2017 Paper) vs. Decoder-Only (Modern LLMs)
The original 2017 paper (*"Attention Is All You Need"*) targeted machine translation (English $\to$ German) and used **two stacks**:

```mermaid
flowchart LR
    subgraph ENC["Encoder (Bidirectional)"]
        E_IN["Source Tokens: 'I love AI'"] --> E_SA["Bidirectional Self-Attention"]
        E_SA --> E_FFN["FFN"]
    end

    subgraph DEC["Decoder (Autoregressive)"]
        D_IN["Target Tokens: 'Ich liebe'"] --> D_CSA["Causal Masked Self-Attention"]
        D_CSA --> D_XATTN["Cross-Attention (Q from Dec, K/V from Enc)"]
        E_FFN --> D_XATTN
        D_XATTN --> D_FFN["FFN -> Next Token 'KI'"]
    end
```

- **Cross-Attention** lets the Decoder query the Encoder's final representations ($Q$ from Decoder, $K, V$ from Encoder).
- Modern general-purpose LLMs (GPT, Llama-3, Claude, Qwen) dropped the Encoder and Cross-Attention entirely: in a **Decoder-Only** architecture, you simply concatenate `[Prompt | Response]` into one unified sequence with **Causal Self-Attention**!

### 🔴 Very Advanced / Production Internals: Complexity Scaling $O(T^2 d)$ vs. $O(T d^2)$
Self-Attention solved parallelization, **at a quadratic memory & compute price**:
- **Self-Attention**: Computing $QK^\top$ for sequence length $T$ and dimension $d$ costs **$O(T^2 d)$ FLOPs** and **$O(T^2)$ attention matrix memory** (before FlashAttention).
- **Linear Projections & MLP**: Cost **$O(T d^2)$ FLOPs**.
- **Crossover Point**: When $T < d$ (e.g., $T = 1,024, d = 4,096$), MLP & projections dominate compute. When $T \gg d$ (e.g., $T = 128,000, d = 4,096$), **quadratic $T^2$ attention dominates** both latency and memory — motivating FlashAttention, GQA, Sliding Window Attention, and Ring Attention.

---

## 2. Deep Diving into Vector Embeddings

### 🟢 Beginner Intuition: Coordinates in Meaning-Space
If Token IDs (`cat` = `42`, `kitten` = `9103`, `refrigerator` = `182`) are just arbitrary library catalog numbers, how does a neural network know that `cat` and `kitten` are closely related?

It maps each token ID to a **dense vector of floating-point numbers** (e.g., $d_{\text{model}} = 4096$ dimensions) — a point in a high-dimensional "meaning space." Words used in similar contexts get pushed into nearby neighborhoods during training:
$$\vec{\text{king}} - \vec{\text{man}} + \vec{\text{woman}} \approx \vec{\text{queen}}$$

---

### 🟡 Intermediate Mechanics: Lookup Matrix, Geometry & Similarity Metrics

#### 1. The Token Embedding Matrix $E \in \mathbb{R}^{V \times d_{\text{model}}}$
Mathematically, embedding a token ID $i$ is identical to multiplying a one-hot vector $\mathbf{e}_i \in \{0, 1\}^V$ by matrix $E$:
$$\mathbf{x} = \mathbf{e}_i^\top E = E[i, :] \in \mathbb{R}^{d_{\text{model}}}$$
In practice (see `EmbeddingTable.forward()` in `code/attention_and_rope_from_scratch.py`), we never construct the huge sparse one-hot vector — we simply perform an **$O(1)$ array row lookup** `E[token_id]`.

#### 2. Similarity Metrics in Embedding Space
Given two embedding vectors $\mathbf{u}, \mathbf{v} \in \mathbb{R}^d$:

| Metric | Formula | Sensitive to Vector Magnitude $\|\mathbf{u}\|$? | When Used |
|---|---|---|---|
| **Dot Product** | $\mathbf{u} \cdot \mathbf{v} = \sum_i u_i v_i = \|\mathbf{u}\|\|\mathbf{v}\|\cos\theta$ | **Yes** | Attention logits ($QK^\top$), MIPS retrieval, normalized embeddings |
| **Cosine Similarity** | $\frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|_2 \|\mathbf{v}\|_2} = \cos\theta \in [-1, 1]$ | **No** (angle only) | Semantic search, RAG retrieval, clustering |
| **Euclidean ($L_2$)** | $\|\mathbf{u} - \mathbf{v}\|_2 = \sqrt{\sum_i (u_i - v_i)^2}$ | **Yes** | Vector quantization, k-NN; equivalent to cosine when $\|\mathbf{u}\|=\|\mathbf{v}\|=1$: $\|\mathbf{u}-\mathbf{v}\|_2^2 = 2(1 - \cos\theta)$ |

---

### 🔴 Very Advanced / Production Internals: Anisotropy, Superposition & Matryoshka Embeddings

#### 1. The Anisotropy ("Narrow Cone") Problem
If you inspect raw embeddings from GPT-2 or BERT, you'll discover a shocking geometric pathology: **almost all token vectors point inside a narrow cone** (average cosine similarity between two *unrelated* random words can be $+0.5$ to $+0.8$ instead of $0.0$)!
- **Why does this happen?** Rare tokens receive gradients mostly pushing them *away* from frequent tokens in the `lm_head` softmax denominator, drifting all rare tokens into one shared corner of space; additionally, high-norm tokens dominate inner products.
- **Fixes**: Contrastive fine-tuning (InfoNCE loss used in `text-embedding-3`, `BGE`, `E5`), **mean-centering + whitening** (All-but-the-Top), and **RMSNorm** before projection.

#### 2. Superposition Hypothesis (Why $d = 4096$ Holds Millions of Concepts)
A vector space of dimension $d = 4096$ only has $4096$ orthogonal axes — yet an LLM knows millions of distinct concepts! Via the **Johnson-Lindenstrauss Lemma**, in $d$ dimensions you can pack $\exp(\mathcal{O}(d \epsilon^2))$ **almost-orthogonal** vectors (pairwise $|\cos\theta| < \epsilon$). Neural networks exploit **superposition** by storing sparse features along nearly orthogonal directions, tolerating tiny interference cleaned up later by ReLU/SwiGLU nonlinearities.

#### 3. Matryoshka Representation Learning (MRL) — Kusupati et al., 2022
Used in OpenAI `text-embedding-3-large` and `nomic-embed-text`:
During training, the contrastive loss is computed simultaneously on **nested prefixes** of the embedding vector: $d \in \{64, 128, 256, 512, 1536\}$!
```
Full 1536-dim Vector: [ 64-dim core | 128-dim | 256-dim | 512-dim | ... 1536-dim fine detail ]
                      |<-- Coarse semantic gist        -->|<-- Fine-grained nuance --------->|
```
**Production impact**: You can store 1536-dim vectors on disk, run ultra-fast HNSW search on just the first **256 dims** ($6\times$ smaller RAM footprint & faster SIMD dot products!), and re-rank the top-50 candidates using the full 1536 dims with almost zero recall loss!

---

## 3. Role of Positional Encodings in Transformers

### 🟢 Beginner Intuition: "Dog Bites Man" vs. "Man Bites Dog"
Self-Attention treats its input like a **bag of vectors**! If you take `"Dog bites man"` and shuffle the rows to `"Man bites dog"`, an attention layer *without* positional information produces the **exact same output vectors** (just shuffled in the same order — mathematically called **permutation equivariance**).

To know word order, Transformers inject a **positional signature** so the model knows token $i$'s absolute index or relative distance $(i - j)$ to token $j$.

---

### 🟡 Intermediate Mechanics: Sinusoidal, Learned, RoPE & ALiBi

#### 1. Sinusoidal Positional Encoding (Vaswani et al., 2017)
Adds a deterministic wave vector $PE(\text{pos}) \in \mathbb{R}^{d_{\text{model}}}$ directly to the token embedding ($x_0 = E[\text{id}] + PE(\text{pos})$):
$$PE_{(\text{pos}, 2i)} = \sin\left(\frac{\text{pos}}{10000^{2i / d_{\text{model}}}}\right), \qquad PE_{(\text{pos}, 2i+1)} = \cos\left(\frac{\text{pos}}{10000^{2i / d_{\text{model}}}}\right)$$
Think of it as a **continuous binary clock**:
- Dimension pair $i = 0$ oscillates rapidly (wavelength $2\pi$, tracks local adjacent offsets).
- Dimension pair $i = d/2 - 1$ oscillates glacially (wavelength $2\pi \cdot 10000 \approx 62,832$, tracks document-scale position).
- **Beautiful property**: For any fixed offset $k$, $PE(\text{pos} + k)$ is a **linear rotation** of $PE(\text{pos})$ (via $\sin(\alpha+\beta)$ trig identities), allowing attention weights to theoretically learn relative offsets.

#### 2. Learned Absolute Positional Embeddings (GPT-2, BERT)
Instead of fixed sine waves, allocate a trainable lookup matrix $P \in \mathbb{R}^{T_{\max} \times d_{\text{model}}}$ and learn $P[\text{pos}]$.
- **Fatal flaw**: Hard-capped at $T_{\max}$ (e.g., 1024 in GPT-2, 512 in BERT). If you pass token #1025, `P[1024]` doesn't even exist in the lookup table!

#### 3. Rotary Position Embeddings / RoPE (Su et al., 2021) — The Modern Standard
Used by **Llama-2/3, Mistral, Qwen, Gemma, DeepSeek**.
Instead of *adding* position to the embedding at layer 0 (where position signal gets diluted by residual noise), RoPE **rotates the Query $Q$ and Key $K$ vectors inside every attention layer**:

Split each head vector $x \in \mathbb{R}^{d_{\text{head}}}$ into $d_{\text{head}}/2$ consecutive 2D pairs $(x_{2i}, x_{2i+1})$, and rotate pair $i$ at token position $m$ by angle $m \theta_i$ where $\theta_i = \theta_{\text{base}}^{-2i / d_{\text{head}}}$ ($\theta_{\text{base}} = 10,000$ or $500,000$):

$$\begin{pmatrix} x'_{2i} \\ x'_{2i+1} \end{pmatrix} = \begin{pmatrix} \cos(m\theta_i) & -\sin(m\theta_i) \\ \sin(m\theta_i) & \cos(m\theta_i) \end{pmatrix} \begin{pmatrix} x_{2i} \\ x_{2i+1} \end{pmatrix}$$

```mermaid
flowchart LR
    Q["Query Vector q_m (2D pairs)"] --> RQ["Rotate by angle +m * theta_i"]
    K["Key Vector k_n (2D pairs)"] --> RK["Rotate by angle +n * theta_i"]
    RQ --> DOT["Dot Product: (R_m q) . (R_n k)"]
    RK --> DOT
    DOT --> REL["Depends ONLY on relative distance (m - n)!"]
```

**Mathematical Proof of Relative Position Invariance (Complex Representation):**
Represent each 2D pair as a complex number $q = q_0 + i q_1$. Rotating by $m\theta$ multiplies by $e^{im\theta}$:
$$\langle R_m q, R_n k \rangle = \operatorname{Re}\!\left[(q e^{im\theta})(k e^{in\theta})^*\right] = \operatorname{Re}\!\left[q k^* e^{i(m - n)\theta}\right]$$
Notice that $m$ and $n$ vanish individually — **the attention score depends strictly on $(m - n)$!**
*(Verify this numerically to $10^{-16}$ precision by running `apply_rope()` in `code/attention_and_rope_from_scratch.py`!)*

#### 4. ALiBi — Attention with Linear Biases (Press et al., 2022)
Used in MPT, BLOOM, and some long-context variants. Adds **zero** positional vectors to embeddings, $Q$, or $K$! Instead, it subtracts a fixed linear distance penalty directly from attention logits before softmax:
$$\text{score}(q_i, k_j) = q_i \cdot k_j - m_h \cdot |i - j|$$
where each head $h$ gets a geometric slope $m_h$ (e.g., $2^{-1}, 2^{-2}, \dots, 2^{-8}$). Forces local heads to focus on nearby tokens while gentle-slope heads attend globally.

---

### 🔴 Very Advanced / Production Internals: Context Length Extrapolation (PI, NTK, YaRN)
Suppose you pre-trained Llama-2 on $T_{\text{train}} = 4,096$ tokens with $\theta_{\text{base}} = 10,000$. What happens if you feed 16,384 tokens at inference?
The high-index dimensions experience rotation angles $m \theta_i$ never seen during training → **perplexity explodes into gibberish**!

How do production engineers extend a 4K or 8K model to **128K–1M tokens**?
1. **Linear Position Interpolation (PI)**: Divide all positions by scale $s = T_{\text{target}} / T_{\text{train}}$ ($m \mapsto m/s$). *Problem*: squishes adjacent tokens too close together, blurring fine-grained local high-frequency resolution!
2. **NTK-Aware Scaling & Increasing `rope_theta`**: Instead of scaling $m$, increase the RoPE base frequency $\theta_{\text{base}}$ (e.g., Llama-3 raised `rope_theta` from `10,000` to **`500,000`**; Qwen-2.5 uses `1,000,000`). Slows down low-frequency dimensions so long-range waves don't wrap around, while preserving crisp high-frequency local distinction.
3. **YaRN (Yet another RoPE extensioN, Peng et al., 2023)**: Divides RoPE dimensions into 3 wavelength bands — leaves high-frequency dimensions untouched (keeps local grammar sharp), interpolates low-frequency dimensions, blends the middle band smoothly, and applies an attention temperature factor $\sqrt{1/t}$ to restore entropy!

---

## 4. Understanding Multi-Head Attention for Rich Context

### 🟢 Beginner Intuition: A Fuzzy Key-Value Database with Multiple Specialists
Imagine searching a library of documents:
- **Query ($Q$)**: *"What are you currently looking for?"* (e.g., token `"it"` asks *"Who is the singular noun subject before me?"*)
- **Key ($K$)**: *"What label/tag does each past token advertise?"* (e.g., token `"server"` advertises *"I am a singular inanimate noun!"*)
- **Value ($V$)**: *"What actual semantic payload do I hand over if selected?"* (e.g., `"server"` hands over its meaning vector).

Why **Multi-Head** instead of one giant attention? Because at the same word `"bank"`, **Head 1** tracks syntactic subject-verb agreement, **Head 2** tracks `"river"` vs `"money"` word-sense disambiguation, **Head 3** copies quotes/code identifiers verbatim (**Induction Heads**!), and **Head 4** attends to the immediately preceding token. Splitting into $H$ smaller heads lets the model attend to **multiple subspaces simultaneously**.

---

### 🟡 Intermediate Mechanics: Scaled Dot-Product Attention & Causal Masking

#### 1. Exact Matrix Dimensions & Equations
Given input hidden states $X \in \mathbb{R}^{T \times d_{\text{model}}}$, split across $H$ heads with $d_k = d_v = d_{\text{head}} = d_{\text{model}} / H$:
1. **Projections** (per head $h \in \{1, \dots, H\}$):
   $$Q_h = X W_Q^{(h)}, \quad K_h = X W_K^{(h)}, \quad V_h = X W_V^{(h)} \qquad \in \mathbb{R}^{T \times d_{\text{head}}}$$
2. **Scaled Dot-Product Attention**:
   $$\text{Attention}(Q_h, K_h, V_h) = \text{softmax}\!\left(\frac{Q_h K_h^\top}{\sqrt{d_k}} + M_{\text{causal}}\right) V_h \qquad \in \mathbb{R}^{T \times d_{\text{head}}}$$
3. **Concatenate & Output Projection**:
   $$\text{MHA}(X) = \text{Concat}(\text{head}_1, \dots, \text{head}_H) W_O \qquad \in \mathbb{R}^{T \times d_{\text{model}}}$$

```mermaid
flowchart TB
    X["Input X (T, d_model)"] --> WQ["W_Q -> Q (T, d_model)"]
    X --> WK["W_K -> K (T, d_model)"]
    X --> WV["W_V -> V (T, d_model)"]

    WQ --> SPLIT["Split into H heads: (H, T, d_head)"]
    WK --> SPLIT
    WV --> SPLIT

    SPLIT --> ROPE["Apply RoPE to Q_h and K_h"]
    ROPE --> SCORE["Scores = (Q_h @ K_h^T) / sqrt(d_k)"]
    SCORE --> MASK["Add Causal Mask M (0 lower, -inf upper)"]
    MASK --> SM["Row-wise Softmax -> Weights (T, T)"]
    SM --> AV["Multiply by V_h -> (T, d_head)"]
    AV --> CAT["Concat H heads -> (T, d_model)"]
    CAT --> WO["Output Projection W_O -> (T, d_model)"]
```

#### 2. Mathematical Proof: Why Divide by $\sqrt{d_k}$?
Suppose the entries of vectors $\mathbf{q}, \mathbf{k} \in \mathbb{R}^{d_k}$ are independent random variables with mean $0$ and variance $1$:
$$\mathbb{E}[q_i k_i] = 0, \qquad \text{Var}(q_i k_i) = \mathbb{E}[q_i^2]\mathbb{E}[k_i^2] - (\mathbb{E}[q_i]\mathbb{E}[k_i])^2 = 1 \cdot 1 - 0 = 1$$
Summing over $d_k$ independent terms in the dot product $\mathbf{q} \cdot \mathbf{k} = \sum_{i=1}^{d_k} q_i k_i$:
$$\text{Var}(\mathbf{q} \cdot \mathbf{k}) = \sum_{i=1}^{d_k} \text{Var}(q_i k_i) = d_k \implies \text{StdDev}(\mathbf{q} \cdot \mathbf{k}) = \sqrt{d_k}$$
When $d_k = 512$, raw dot products swing wildly around $\pm 22.6$. Passing values like $[+25, -18, +3]$ into $\text{softmax}$ pushes the output to a near one-hot spike `[0.999999, 0.0, 0.0]`. Remember the Jacobian of softmax:
$$\frac{\partial \text{softmax}(z)_i}{\partial z_j} = p_i(\delta_{ij} - p_j)$$
When $p_i \to 1$ and $p_{j\ne i} \to 0$, **every partial derivative $p_i(1-p_i) \to 0$** — gradients vanish completely and learning halts! Dividing by $\sqrt{d_k}$ restores unit variance ($\text{Var} = 1$), keeping softmax in its healthy, differentiable regime.

#### 3. Causal Masking (Preventing Time-Travel Cheating)
During autoregressive training, all $T$ tokens are passed in simultaneously. Token at position $i=1$ (`"cat"`) must **never** peek at token $j=2$ (`"sat"`). We construct an upper-triangular mask $M$:
$$M_{ij} = \begin{cases} 0 & \text{if } j \le i \\ -\infty & \text{if } j > i \end{cases}$$
Adding $-\infty$ *before* $\text{softmax}$ ensures $\exp(-\infty) = 0$, strictly zeroing future attention weights while guaranteeing each row still sums to $1.0$. (Notice why adding $0$ *after* softmax would break normalization!)

---

### 🔴 Very Advanced / Production Internals: MHA vs. MQA vs. GQA vs. FlashAttention

#### 1. Evolution of KV-Head Sharing (Solving the KV-Cache Bottleneck)
As we proved in Lesson 1, during decode, loading the KV-cache from GPU HBM is the primary bottleneck. Modern LLMs compress KV heads across query heads:

```
MHA (Multi-Head, GPT-3)       MQA (Multi-Query, PaLM)      GQA (Grouped-Query, Llama-3 / Qwen)
Q0 Q1 Q2 Q3 Q4 Q5 Q6 Q7       Q0 Q1 Q2 Q3 Q4 Q5 Q6 Q7       Q0 Q1 Q2 Q3   Q4 Q5 Q6 Q7
│  │  │  │  │  │  │  │         \  \  \  │  │  /  /  /         \  \ /  /     \  \ /  /
K0 K1 K2 K3 K4 K5 K6 K7                 K0                     KV_Group0     KV_Group1
V0 V1 V2 V3 V4 V5 V6 V7                 V0                     (Shared KV)   (Shared KV)
[8 KV Heads = 100% Cache]     [1 KV Head = 12.5% Cache]    [2 KV Heads = 25% Cache]
```

| Attention Variant | Query Heads | KV Heads | KV-Cache Memory | Quality vs. MHA | Used In |
|---|---|---|---|---|---|
| **MHA** (Multi-Head) | $H$ | $H$ | $100\%$ (Baseline) | Baseline | GPT-2/3, Llama-1/2 7B |
| **MQA** (Multi-Query, Shazeer 2019) | $H$ | $1$ | $1/H$ (huge savings) | Slight quality drop on complex tasks | PaLM, Falcon, StarCoder |
| **GQA** (Grouped-Query, Ainslie et al. 2023) | $H$ | $G$ ($1 < G < H$) | $G/H$ (e.g., $4\times–8\times$ smaller) | **Matches MHA quality!** | **Llama-3, Mistral, Qwen-2.5, Gemma-2** |
| **MLA** (Multi-Head Latent, DeepSeek-V2/V3) | $H$ | Low-rank latent $c_{KV}$ | ~5–10% of MHA | Surpasses MHA with tiny cache | DeepSeek-V2 / V3 / R1 |

#### 2. FlashAttention (Dao et al., 2022/2023) — Exact Attention Without $O(T^2)$ HBM Reads
Standard attention materializes the huge $T \times T$ score matrix $S = QK^\top$ and probability matrix $P = \text{softmax}(S)$ in slow GPU **HBM** (global VRAM, ~2–3 TB/s), reading/writing $O(T^2)$ bytes multiple times.
**FlashAttention** computes the **exact same mathematical output** without ever writing the $T \times T$ matrix to HBM:
1. Tiles $Q, K, V$ into small blocks that fit inside ultra-fast GPU **SRAM** (on-chip shared memory, ~19+ TB/s, ~20 MB per chip).
2. Uses **Online Softmax** (maintaining running row-max $m(x)$ and running normalizer $\ell(x)$ across key blocks) to fuse $QK^\top \to \text{mask} \to \text{softmax} \to PV$ inside **one single CUDA kernel**.
3. **Result**: Memory drops from $O(T^2)$ to **$O(T)$**, and wall-clock speed jumps **$2–4\times$** with zero approximation!

#### 3. Run the Verified Pure-Python Lab
Run [`code/attention_and_rope_from_scratch.py`](code/attention_and_rope_from_scratch.py) to observe live proofs of:
- RoPE relative-position invariance ($\langle R_m q, R_n k \rangle = \langle R_{m+\Delta} q, R_{n+\Delta} k \rangle$ down to `1e-16`),
- Softmax entropy collapse when $d_k = 512$ without $1/\sqrt{d_k}$ scaling (`H = 0.000` vs `H = 1.509`),
- Side-by-side Causal vs. Bidirectional attention weight matrices,
- MHA vs. GQA KV-cache reduction:
```bash
python3 modules/01_llm_foundations_and_transformers/code/attention_and_rope_from_scratch.py
```

> [!IMPORTANT]
> **Bridging to Module 02:** Now that you understand tokenization, embeddings, RoPE, causal attention, KV-cache math, and sampling (`temperature`, `top_p`, `logit_bias`), you are ready to call production LLM APIs (OpenAI & Gemini) as an informed systems engineer rather than a black-box prompt user!

---

## ✅ Mastery Checklist
- [ ] Can you explain the two reasons RNNs/LSTMs failed to scale compared to Transformers?
- [ ] Can you explain why `anisotropy` occurs in raw embeddings and how Matryoshka embeddings accelerate vector search?
- [ ] Can you prove why RoPE dot products depend strictly on relative offset $(m - n)$?
- [ ] Can you prove mathematically why dividing $QK^\top$ by $\sqrt{d_k}$ prevents softmax gradient vanishing?
- [ ] Can you compare MHA, MQA, GQA, and FlashAttention in terms of KV-cache size and GPU memory bandwidth?
