# 01. Understanding LLMs & Deep Dive into the GPT Architecture

> **Module 01 — Lesson 1** | Prerequisites: Basic Python & linear algebra intuition (vectors, dot products, matrix multiplication).

---

## Table of Contents
1. [Understanding Large Language Models (LLMs)](#1-understanding-large-language-models-llms)
2. [Deep Dive into the GPT Architecture](#2-deep-dive-into-the-gpt-architecture)
3. [How LLMs Work Under the Hood?](#3-how-llms-work-under-the-hood)

---

## 1. Understanding Large Language Models (LLMs)

### 🟢 Beginner Intuition: The World's Most Context-Aware Autocomplete
Imagine reading the sentence:
> *"The database migration failed because the foreign key constraint was..."*

Without thinking hard, your brain assigns high probability to words like `"violated"`, `"missing"`, or `"dropped"`, and near-zero probability to `"banana"` or `"bicycle"`.

A **Large Language Model (LLM)** is a neural network trained on trillions of words of human text, code, and reasoning traces to perform **one deceptively simple mathematical task**:
> Given a sequence of tokens $(x_1, x_2, \dots, x_{t-1})$, output a probability distribution $P(x_t \mid x_1, \dots, x_{t-1})$ over every token in its vocabulary for what comes next.

Why does "mere next-token prediction" produce models that write Python, pass medical exams, and orchestrate API tools? Because **predicting the next token accurately across diverse domains forces the network to build compressed internal world models**:
- To predict the next token in `def binary_search(arr, target):`, the model must internalize algorithmic invariants.
- To predict the next token in a Sherlock Holmes mystery, it must track who was in which room at what time.
- To predict the output of a failing SQL query, it must simulate relational algebra.

### 🟡 Intermediate Mechanics: Tokens, Parameters, Context Windows & Probabilities
An LLM is a **stateless pure function** $f_\theta$ parameterized by learned floating-point weights $\theta$ (typically 1B to 1T+ parameters):

1. **Input**: A sequence of integer token IDs $\mathbf{x} = [x_1, x_2, \dots, x_T]$ where $x_i \in \{0, \dots, V-1\}$ and $T \le T_{\max}$ (the **context window**, e.g., 8K, 128K, or 1M tokens).
2. **Forward Pass**: $f_\theta(\mathbf{x})$ produces a matrix of raw unnormalized scores (**logits**) $\mathbf{Z} \in \mathbb{R}^{T \times V}$.
3. **Probability Distribution**: Applying $\text{softmax}$ to the last row $\mathbf{z}_T \in \mathbb{R}^V$ yields the next-token probabilities:
   $$P(x_{T+1} = v \mid x_{\le T}) = \frac{\exp(z_{T, v})}{\sum_{j=0}^{V-1} \exp(z_{T, j})}$$
4. **Autoregressive Loop**: One token ID $x_{T+1}$ is sampled, appended to the prompt, and the process repeats until an End-of-Sequence (`EOS`) token or `max_tokens` limit is reached.

```mermaid
flowchart LR
    RAW["Raw Prompt Text"] --> TOK["Tokenizer (Text -> Token IDs)"]
    TOK --> IDS["Token IDs: [15496, 995]"]
    IDS --> MODEL["Transformer Decoder f_theta"]
    MODEL --> LOGITS["Logits Vector (Size V = 128,256)"]
    LOGITS --> SAMP["Sampler (Temp / Top-K / Top-P)"]
    SAMP --> NEXT["Next Token ID: 318"]
    NEXT -->|"Append & Repeat (Autoregressive Loop)"| IDS
    NEXT -->|"If token == EOS"| OUT["Detokenize -> Final Response"]
```

### 🔴 Very Advanced / Production Internals: Scaling Laws, Chinchilla Optimality & MoE
Why did "Large" unlock capabilities absent in 10M-parameter models?

1. **Kaplan & Chinchilla Scaling Laws (Hoffmann et al., 2022)**:
   Cross-entropy test loss $L(N, D)$ follows a remarkably predictable power law in model parameters $N$ and training tokens $D$:
   $$L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}$$
   where $E \approx 1.69$ is the irreducible entropy of natural language, $\alpha \approx 0.34$, and $\beta \approx 0.28$.
   - Under a fixed compute budget $C \approx 6 N D$ FLOPs (each token requires ~2 FLOPs per parameter in forward pass and ~4 in backward pass), **Chinchilla-optimal training** scales $N$ and $D$ equally (~20 tokens per parameter: e.g., 70B model trained on 1.4T tokens).
   - **Inference-optimal over-training**: Modern open-weight models like **Llama-3 8B** intentionally *violate* Chinchilla training optimality by training an 8B model on **15 trillion tokens** (~1,875 tokens/param!). Training costs more once, but inference is vastly cheaper for millions of downstream queries.

2. **Dense vs. Mixture-of-Experts (MoE)**:
   - **Dense LLM** (e.g., Llama-3 70B): Every token activates all 70B parameters ($2N$ FLOPs/token).
   - **Sparse MoE LLM** (e.g., Mixtral 8x22B, DeepSeek-V3 671B): Each FFN layer contains $E$ expert networks, and a learned router $G(x) = \text{TopK}(\text{softmax}(x W_r))$ sends each token to only $k=2$ or $k=8$ experts. Memory footprint scales with *total* parameters $N_{\text{total}}$, while latency/FLOPs scale with *active* parameters $N_{\text{active}}$.

> [!IMPORTANT]
> **Crucial Mental Model for Agent Builders:** An LLM has **zero persistent internal state** between API calls. Every "turn" in a multi-turn conversation or agent loop re-feeds (or reuses cached activations of) the entire conversation history. Memory in agents (covered in Modules 09–11) is an *external systems abstraction*, not a weight update!

---

## 2. Deep Dive into the GPT Architecture

GPT (**Generative Pre-trained Transformer**) popularized the **Decoder-Only Transformer** architecture. Modern LLMs (GPT-4, Claude, Llama-3, Qwen-2.5, Mistral, Gemma) all share this same core blueprint with specific refinements.

### 🟢 Beginner Intuition: An Assembly Line of $L$ Refinement Stations
Think of a Transformer with $L$ layers (e.g., $L = 32$ in Llama-3 8B, $L = 80$ in Llama-3 70B) as a **32-story assembly line**:
- Each token enters on the ground floor as a numeric vector (e.g., 4,096 numbers) encoding *what word it is* and *where it sits*.
- On every floor, two specialists inspect the vector:
  1. **Self-Attention ("Look Around")**: Reads notes from earlier tokens in the sequence and gathers relevant context (e.g., resolving that `"it"` refers to `"the server"` 12 words back).
  2. **MLP / Feed-Forward Network ("Think & Recall")**: Independently processes each token's updated vector, acting like a key-value factual memory bank (e.g., recalling `"Paris"` when seeing `"capital of France"`).
- Crucially, **neither specialist overwrites the conveyor belt** — they *add* their deltas onto a running highway called the **Residual Stream**.

```mermaid
flowchart TB
    IN["Input Token IDs (B, T)"] --> EMB["Token Embedding Table E: (V, d_model)"]
    EMB --> X0["Residual Stream x_0 (B, T, d_model)"]

    subgraph BLOCK["Transformer Decoder Block x L Layers"]
        direction TB
        X0 --> RN1["Pre-Norm (RMSNorm / LayerNorm)"]
        RN1 --> ATTN["Causal Multi-Head / GQA Attention + RoPE"]
        ATTN --> ADD1["Residual Add: h = x + Attn(Norm(x))"]
        X0 --> ADD1
        ADD1 --> RN2["Pre-Norm (RMSNorm / LayerNorm)"]
        RN2 --> MLP["Feed-Forward Network (SwiGLU / GELU MLP)"]
        MLP --> ADD2["Residual Add: x_next = h + MLP(Norm(h))"]
        ADD1 --> ADD2
    end

    ADD2 --> F_NORM["Final RMSNorm / LayerNorm"]
    F_NORM --> HEAD["LM Head Linear Projection W_lm: (d_model, V)"]
    HEAD --> LOGITS["Output Logits (B, T, V)"]
```

---

### 🟡 Intermediate Mechanics: Every Component Inside a GPT Block

Let $\mathbf{X}^{(l)} \in \mathbb{R}^{T \times d_{\text{model}}}$ be the hidden states entering layer $l$ (for a single sequence of length $T$).

#### A. Decoder-Only vs. Encoder-Decoder vs. Encoder-Only
| Architecture | Attention Mask | Objective | Best At | Examples |
|---|---|---|---|---|
| **Encoder-Only** | Bidirectional (full matrix) | Masked Language Modeling (MLM) | Embeddings, classification, NER | BERT, RoBERTa, BGE-M3 |
| **Encoder-Decoder** | Bidirectional Enc + Causal Dec + Cross-Attn | Seq2Seq denoising / translation | Translation, classic T5 tasks | T5, BART, Original 2017 Transformer |
| **Decoder-Only** | Strictly Causal (lower-triangular) | Next-token prediction (CLM) | General reasoning, code, chat, agents | GPT-2/3/4, Llama-3, Claude, Qwen, Gemma |

Why did **Decoder-Only** win?
1. **100% of tokens contribute training signal**: Every token $t \in [1, T]$ produces a loss term (vs. 15% masked tokens in BERT).
2. **Unified prompt-completion interface**: In-context learning (few-shot prompting) and KV-cache reuse work naturally because past tokens never depend on future tokens.
3. **Full-rank representation**: Bidirectional attention can suffer from rank collapse across deep layers without careful bottlenecks; causal masks naturally preserve distinct positional representations.

#### B. Pre-Norm vs. Post-Norm
Where do we place normalization (`LayerNorm` or `RMSNorm`) relative to the residual connection?

```mermaid
flowchart LR
    subgraph POST["Post-Norm (Original 2017 Transformer / BERT)"]
        direction TB
        P_IN["x"] --> P_SUB["Sublayer(x)"]
        P_IN --> P_ADD["+"]
        P_SUB --> P_ADD
        P_ADD --> P_NORM["LayerNorm(x + Sublayer(x))"]
    end

    subgraph PRE["Pre-Norm (GPT-2 / GPT-3 / LLaMA / Modern LLMs)"]
        direction TB
        R_IN["x"] --> R_NORM["RMSNorm(x)"]
        R_NORM --> R_SUB["Sublayer(RMSNorm(x))"]
        R_IN --> R_ADD["+"]
        R_SUB --> R_ADD
        R_ADD --> R_OUT["x + Sublayer(RMSNorm(x))"]
    end
```

- **Post-Norm**: $x_{l+1} = \text{Norm}(x_l + F_l(x_l))$. Normalization sits *on the main highway*, which scales down gradients flowing backward from layer $L$ to layer $1$. Requires fragile learning-rate warmup and often diverges at scale ($L > 24$).
- **Pre-Norm**: $x_{l+1} = x_l + F_l(\text{Norm}(x_l))$. Normalization only touches the *branch input*, leaving an **unobstructed identity gradient path** from loss straight to layer $1$:
  $$\frac{\partial x_L}{\partial x_0} = I + \sum_{l=0}^{L-1} \frac{\partial F_l(\text{Norm}(x_l))}{\partial x_0}$$
  This enables stable training of 80+ layer models without gradient explosions.

**LayerNorm vs. RMSNorm** (used in Llama, Gemma, Qwen, Mistral):
- **LayerNorm**: Centers *and* scales: $\text{LN}(x) = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} \odot \gamma + \beta$ (requires two reduction passes: mean $\mu$ and variance $\sigma^2$).
- **RMSNorm** (Zhang & Sennrich, 2019): Drops mean-centering and bias $\beta$:
  $$\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2 + \epsilon}} \odot \gamma$$
  Saves ~10–15% normalization wall-clock time on GPUs (fewer global memory/warp reductions) with identical convergence.

#### C. MLP vs. SwiGLU (Gated Linear Units)
After attention mixes information *across tokens*, the MLP mixes information *across feature channels* for each token independently:

1. **Classic GPT-2 / GPT-3 MLP** (2 matrices, expansion factor $4\times$):
   $$\text{MLP}(x) = \text{GELU}(x W_1 + b_1) W_2 + b_2$$
   where $W_1 \in \mathbb{R}^{d \times 4d}$ and $W_2 \in \mathbb{R}^{4d \times d}$. Total parameters: $8d^2$.

2. **Modern SwiGLU FFN** (Shazeer, 2020 — used in Llama, Mistral, Qwen, Gemma):
   $$\text{SwiGLU}(x) = \left(\text{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})\right) W_{\text{down}}$$
   where $\text{SiLU}(z) = z \cdot \sigma(z) = \frac{z}{1 + e^{-z}}$, and $\odot$ is element-wise multiplication.
   - Because SwiGLU uses **three** matrices ($W_{\text{gate}}, W_{\text{up}} \in \mathbb{R}^{d \times d_{\text{ff}}}$ and $W_{\text{down}} \in \mathbb{R}^{d_{\text{ff}} \times d}$), keeping parameter count equal to $8d^2$ sets the hidden dimension to:
     $$d_{\text{ff}} = \frac{2}{3} \cdot 4d = \frac{8}{3} d \quad (\text{often rounded to a multiple of 256 for Tensor Core alignment})$$
   - For example, in Llama-3 8B: $d_{\text{model}} = 4096$, $d_{\text{ff}} = 14336$ ($3.5\times$ expansion).
   - **Why does gating help?** Element-wise multiplication acts as a *dynamic, input-dependent feature filter* — one projection decides *which* neurons fire (`gate`), while the other computes *what* values pass (`up`).

#### D. Residual Streams, Vocabulary Projection & Weight Tying
- **Residual Stream View** (Anthropic's *Mathematical Framework for Transformer Circuits*):
  Rather than thinking of layers as sequentially overwriting features, treat $\mathbf{x} \in \mathbb{R}^{T \times d}$ as a **shared communication bus** of width $d_{\text{model}}$. Early layers write syntactic tags into specific subspaces; middle layers read those subspaces via $W_Q, W_K$ and write semantic features into orthogonal subspaces; final layers write predictions aligned with output token vectors.
  - Because every layer only *adds* to the stream, you can apply the final `RMSNorm + LM Head` to *any intermediate layer* $x_l$ (the **Logit Lens** technique) and literally watch the model's guess sharpen layer by layer!
- **Vocabulary Projection (`lm_head`)**:
  Maps the final normalized residual vector $\mathbf{h}_T \in \mathbb{R}^{d_{\text{model}}}$ to vocabulary logits $\mathbf{z}_T = \mathbf{h}_T W_{\text{lm}} \in \mathbb{R}^V$.
- **Weight Tying**:
  Notice that Token Embedding $E$ has shape $(V, d_{\text{model}})$ and `lm_head` $W_{\text{lm}}$ has shape $(d_{\text{model}}, V)$ — exact transposes!
  - **Tied Weights** ($W_{\text{lm}} = E^\top$, used in GPT-2, Gemma, Qwen-2.5 0.5B/1.5B/3B): Saves $V \cdot d_{\text{model}}$ parameters (huge for small models where $V = 151\text{K}$ or $256\text{K}$ can be 30%+ of total weights!) and couples input/output geometry so rare tokens receive gradient updates via both paths.
  - **Untied Weights** (used in Llama-3 8B/70B, GPT-3 175B): Adds a separate $W_{\text{lm}}$ matrix. At 8B+ scale, $V \cdot d_{\text{model}}$ is a small fraction of weights (~5–12%), and untying gives the model extra freedom to avoid input/output interference (in tied models, pushing two tokens apart at output also pushes their input representations apart).

### 🔴 Very Advanced / Production Internals: Tensor Cores, Residual Scaling & Precision
1. **Residual Variance Growth & Initialization Scaling**:
   If each of $L$ layers adds variance $\approx 1$ to the residual stream, the stream's norm grows as $\sqrt{L}$. GPT-2 solves this by scaling the output projection weights ($W_O$ and $W_{\text{down}}$) by $\frac{1}{\sqrt{2L}}$ at initialization, preventing early-training activation blowup.
2. **Mixed Precision (BF16 vs. FP16 vs. FP8)**:
   - `FP16` has 5 exponent bits (max value 65,504) — gradients or attention logits easily overflow (`NaN`), requiring dynamic loss scaling.
   - `BF16` (**Brain Float 16**) has 8 exponent bits (same dynamic range as `FP32`, up to $3.4 \times 10^{38}$) with 7 mantissa bits. Modern LLM training and inference run almost exclusively in `BF16` (or `FP8` on NVIDIA H100/B200 Tensor Cores), keeping master weights and `RMSNorm`/`softmax` accumulations in `FP32` for numerical stability.

---

## 3. How LLMs Work Under the Hood?

### 🟢 Beginner Intuition: From "Raw Bookworm" to "Helpful Assistant"
A freshly pre-trained LLM is **not** a chatbot! If you ask a raw pre-trained base model `"What is the capital of France?"`, it might continue with:
> `"What is the capital of Germany? What is the capital of Spain? Answer Key: 1. Paris..."`

Why? Because it learned to *complete documents on the internet*, not *answer a user inside a conversation*. Turning a base model into ChatGPT or Claude takes a **3-stage training pipeline**, followed by an **optimized inference runtime**:

```mermaid
flowchart LR
    DATA["Web / Code / Books (15T Tokens)"] --> PRE["Stage 1: Pre-Training (Next-Token Prediction)"]
    PRE --> BASE["Base Model (Document Completer)"]
    BASE --> SFT["Stage 2: Supervised Fine-Tuning (Chat Pairs)"]
    SFT --> SFTM["SFT Model (Follows Instructions)"]
    SFTM --> ALIGN["Stage 3: Preference Alignment (RLHF / DPO)"]
    ALIGN --> CHAT["Production Assistant Model"]
```

---

### 🟡 Intermediate Mechanics: The Three Training Stages

#### Stage 1: Pre-Training (Self-Supervised Causal Language Modeling)
Given a sequence $\mathbf{x} = (x_1, x_2, \dots, x_T)$ packed into fixed context chunks:
- **Causal Shift & Teacher Forcing**: In a single forward pass, position $t$ predicts $x_{t+1}$ simultaneously for all $t \in \{1, \dots, T-1\}$ (using causal masking so position $t$ never sees $x_{>t}$).
- **Cross-Entropy Loss**:
  $$\mathcal{L}_{\text{CLM}}(\theta) = -\frac{1}{T-1} \sum_{t=1}^{T-1} \log P_\theta(x_{t+1} \mid x_1, \dots, x_t)$$
- **Perplexity** is $\exp(\mathcal{L}_{\text{CLM}})$ — intuitively, the effective "branching factor" or average number of equally likely choices the model is confused between at each token.

#### Stage 2: Supervised Fine-Tuning (SFT)
We curate high-quality `(system, user, assistant)` conversations formatted with special delimiter tokens (e.g., ChatML `<|im_start|>user ... <|im_end|>`).
- **Critical detail — Loss Masking**: During SFT, we compute cross-entropy loss **only on the assistant's response tokens**, masking out user prompt tokens (`loss_mask = 0` for system/user, `1` for assistant). Otherwise, the model wastes capacity memorizing how users phrase questions instead of learning how to answer them.

#### Stage 3: Preference Alignment — RLHF (PPO) vs. DPO
SFT models still hallucinate, ramble, or refuse inconsistently because cross-entropy treats every incorrect token identically. Alignment teaches *relative human preferences* using datasets of triples $(x, y_w, y_l)$ where response $y_w$ ("winner") is preferred over $y_l$ ("loser"):

1. **RLHF with PPO (InstructGPT / ChatGPT)**:
   - Train a separate **Reward Model** $r_\phi(x, y)$ using Bradley-Terry ranking loss:
     $$\mathcal{L}_{\text{RM}} = -\mathbb{E}\left[\log \sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big)\right]$$
   - Optimize the policy $\pi_\theta$ using **PPO** to maximize reward while staying close to the SFT reference $\pi_{\text{ref}}$ via a **KL-divergence penalty** (preventing reward hacking / gibberish):
     $$\max_{\pi_\theta} \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\big[r_\phi(x, y)\big] - \beta \, D_{\text{KL}}\big(\pi_\theta(\cdot \mid x) \,\|\, \pi_{\text{ref}}(\cdot \mid x)\big)$$
   - *Downside*: Must hold 4 models in GPU VRAM simultaneously (Policy, Reference, Reward, Critic/Value)!

2. **DPO — Direct Preference Optimization (Rafailov et al., 2023)**:
   Proves algebraically that the optimal RLHF policy has a closed-form relationship to the reward function:
   $$r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$$
   Substituting this directly into the Bradley-Terry objective eliminates the Reward Model and RL loop entirely! We train directly with a supervised binary-like loss:
   $$\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l)}\left[\log \sigma\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)\right]$$
   Intuitively: push up the log-probability ratio of $y_w$ relative to $\pi_{\text{ref}}$, and push down the ratio of $y_l$.

---

### 🔴 Very Advanced / Production Internals: Inference Phases, KV-Cache Math & Sampling

Understanding **LLM inference performance** is mandatory for designing low-latency agents. Inference splits into two radically different hardware regimes:

```mermaid
sequenceDiagram
    participant U as Client Prompt (2,000 tokens)
    participant P as Phase 1: Prefill (Compute-Bound)
    participant KV as GPU HBM KV-Cache
    participant D as Phase 2: Decode (Memory-BW-Bound)

    U->>P: Send all 2,000 tokens at once
    Note over P: Parallel GEMM - Determines TTFT (Time to First Token)
    P->>KV: Store K, V tensors for tokens 1..2000 across all L layers
    P->>D: Emit Token #2001 logits
    loop For each generated token t = 2002..2200
        KV->>D: Read ALL cached K, V tensors from HBM
        Note over D: Matrix-Vector Multiply (GEMV) - Determines ITL (Inter-Token Latency)
        D->>KV: Append K_t, V_t for new token
    end
```

#### 1. Prefill vs. Decode: Why Hardware Bottlenecks Flip
- **Prefill Phase** (processes the prompt of length $T_p$ in parallel):
  - Multiplies matrices of size $(T_p, d) \times (d, d)$.
  - **Arithmetic Intensity** (FLOPs per byte loaded from GPU HBM) is high ($\propto T_p$).
  - **Bottleneck**: GPU Tensor Core compute (**Compute-Bound**). Determines **TTFT** (Time To First Token).
- **Decode Phase** (generates 1 token at a time):
  - Multiplies a single vector $(1, d)$ against huge weight matrices $(d, d)$ and streams the entire KV-cache from HBM.
  - Arithmetic Intensity drops to $\approx 1$ FLOP/byte! A single H100 GPU has 989 TFLOPS of BF16 compute, yet 3.35 TB/s of HBM3 memory bandwidth — meaning the Tensor Cores sit >95% idle waiting for weights and KV vectors to arrive from memory!
  - **Bottleneck**: GPU memory bandwidth (**Memory-Bandwidth-Bound**). Determines **TPOT / ITL** (Inter-Token Latency).

#### 2. Exact KV-Cache Memory Math
Without caching, generating token $t$ would recompute $K$ and $V$ projections for all $t-1$ preceding tokens ($O(T^2)$ wasted work). Instead, we cache $K^{(l)}, V^{(l)}$ for every layer $l$.

For **batch size** $B$, **sequence length** $S$, **layers** $L$, **KV heads** $n_{\text{kv}}$, **head dimension** $d_{\text{head}}$, and **bytes per element** $b_{\text{bytes}}$ (`2` for FP16/BF16, `1` for FP8):

$$\text{KV Cache Bytes} = 2 \times B \times S \times L \times n_{\text{kv}} \times d_{\text{head}} \times b_{\text{bytes}}$$

*(Factor of $2$ accounts for both Key and Value tensors.)*

**Concrete Example — Llama-3 70B (BF16, GQA with $n_q=64, n_{\text{kv}}=8, d_{\text{head}}=128, L=80$):**
- Per token: $2 \times 80 \times 8 \times 128 \times 2\text{ bytes} = 327,680\text{ bytes} \approx \mathbf{320\text{ KB/token}}$.
- At $S = 8,192$ tokens, $B = 1$: $320\text{ KB} \times 8,192 \approx \mathbf{2.5\text{ GB}}$ just for 1 user's KV cache!
- If Llama-3 70B had *not* used GQA (if $n_{\text{kv}} = 64$ MHA), it would consume $8\times$ more = **20 GB for a single 8K request**!
- At $B = 32$ concurrent requests of 8K tokens: $32 \times 2.5\text{ GB} = \mathbf{80\text{ GB}}$ (exceeding a full 80GB A100/H100 GPU on cache alone, on top of 140GB model weights).

```
HBM Memory Layout per Request (PagedAttention / vLLM):
Logical KV Sequence: [tok 0..15] [tok 16..31] [tok 32..47]
                           │           │           │
                           ▼           ▼           ▼
Physical GPU Blocks:   [Block 7]   [Block 2]   [Block 19]   (Non-contiguous 16-token pages -> <4% waste!)
```
This is why **PagedAttention** (vLLM) manages KV cache like OS virtual memory pages, eliminating external fragmentation and enabling **prefix caching** (sharing KV blocks for identical system prompts across requests).

#### 3. Decoding & Sampling Pipeline (From Logits to Token ID)
Once the model outputs raw logits $\mathbf{z} \in \mathbb{R}^V$, the inference engine transforms them in a specific order before sampling:

1. **Logit Bias & Penalties**:
   - **Logit Bias**: Add user-specified offsets $z_i \leftarrow z_i + \text{bias}_i$ (e.g., `-100` to ban a token, `+5` to force JSON/tool tokens; note OpenAI API accepts `[-100, 100]`).
   - **Repetition / Frequency / Presence Penalties**: Subtract a penalty from logits of tokens that already appeared in the context.
2. **Temperature Scaling ($T > 0$)**:
   $$P_i = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}$$
   - $T \to 0$ (Greedy): $\arg\max_i z_i$. Deterministic (modulo floating-point non-associativity in GPU reductions!).
   - $T < 1$ (e.g., `0.2`): Sharpens distribution — high-probability tokens dominate (ideal for coding/agents).
   - $T > 1$ (e.g., `1.3`): Flattens distribution — increases diversity and hallucination risk.
3. **Top-K Filtering**:
   Keep only the $K$ highest-logit tokens (e.g., $K = 40$); set all others to $-\infty$ before re-normalizing. Problem: when the model is 99% confident (`"The capital of France is"`), $K=40$ still leaves 39 bad tail tokens; when uncertain (`"Once upon a"`), $K=40$ may truncate valid continuations.
4. **Top-P (Nucleus) Sampling (Holtzman et al., 2019)**:
   Sort tokens descending by probability $p_{(1)} \ge p_{(2)} \ge \dots$, and keep the smallest prefix $S_p$ whose cumulative probability reaches threshold $p$ (e.g., `top_p = 0.9`):
   $$\sum_{i \in S_p} p_{(i)} \ge p$$
   Dynamically adapts the candidate pool size: 1–2 tokens when confident, dozens when creative.
5. **Min-P Sampling** (modern open-weight favorite):
   Instead of a cumulative sum, keep all tokens with $p_i \ge p_{\text{min}} \cdot p_{\max}$ (e.g., `min_p = 0.05` keeps tokens at least 5% as likely as the top token), proving more coherent at high temperatures than Top-P.

> [!WARNING]
> **Production Pitfall — "Temperature = 0 Is Not 100% Deterministic":** Even with `temperature=0`, API providers running sparse MoE models or dynamic batching can show tiny non-determinism across runs because GPU floating-point addition `(a + b) + c != a + (b + c)` changes across batch sizes (`cuBLAS` split-K reductions), flipping ties between near-equal top logits! Never rely on `temperature=0` alone for strict reproducibility without `seed` + schema validation.

---

## ✅ Mastery Checklist
- [ ] Can you explain why Decoder-Only transformers replaced Encoder-Decoder for general LLMs?
- [ ] Can you sketch Pre-Norm vs. Post-Norm and explain why Pre-Norm stabilizes deep gradient flow?
- [ ] Can you compute exact KV-cache memory in GB given $(B, S, L, n_{\text{kv}}, d_{\text{head}}, \text{dtype})$?
- [ ] Can you explain why Prefill is compute-bound (GEMM) while Decode is memory-bandwidth-bound (GEMV)?
- [ ] Can you explain the mathematical difference between PPO-based RLHF and DPO?
