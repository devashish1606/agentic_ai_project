# Module 05: Hugging Face Model Deployment & Open-Weight Inference

> **Phase 1 — Open-Weight Ecosystem, Security, and Production Serving**
> Master the Hugging Face Hub architecture, secure fine-grained token management, gated instruct-tuned models (Google Gemma), CLI & Rust-accelerated downloads, `safetensors` memory-mapping, `bitsandbytes` quantization, and production serving with vLLM / TGI.

---

## Table of Contents

1. [Hugging Face Model Deployment – Section Intro](#1-hugging-face-model-deployment--section-intro)
2. [Configuring and Securing Hugging Face Account](#2-configuring-and-securing-hugging-face-account)
3. [Accessing Instruct-Tuned Models (Google Gemma)](#3-accessing-instruct-tuned-models-google-gemma)
4. [Installing and Using Hugging Face CLI Tools](#4-installing-and-using-hugging-face-cli-tools)
5. [Model Downloading & Execution from HF Hub](#5-model-downloading--execution-from-hf-hub)
6. [Runnable Code & CLI Workflows](#6-runnable-code--cli-workflows)

---

## 1. Hugging Face Model Deployment – Section Intro

### Beginner Intuition

If GitHub is where developers share open-source code, **Hugging Face (HF)** is where the AI industry shares open-weight models, datasets, and demos. Instead of starting from scratch or renting a black-box API forever, Hugging Face lets you download state-of-the-art model weights (Llama, Gemma, Qwen, Mistral), inspect their exact training recipes, fine-tune them on private data, and deploy them on any hardware you control.

### Intermediate Mechanics

The Hugging Face ecosystem consists of six tightly integrated pillars:

| Pillar | Purpose | Typical Artifact / Tool |
|---|---|---|
| **Models Hub** | Git-backed repository hosting model weights, tokenizers, and model cards | `google/gemma-2-2b-it`, `meta-llama/Llama-3.1-8B-Instruct` |
| **Datasets Hub** | Versioned tabular, text, audio, and multimodal corpora | Apache Arrow / Parquet streaming (`datasets.load_dataset`) |
| **Spaces** | Managed app hosting for demos and internal tools | Gradio, Streamlit, or custom Docker containers |
| **`transformers` & `accelerate`** | Python libraries for tokenization, weight loading, and multi-GPU sharding | `AutoTokenizer`, `AutoModelForCausalLM`, `device_map="auto"` |
| **Inference Endpoints** | Fully managed, private autoscaling GPU deployments in AWS/GCP/Azure | Dedicated HTTPS endpoint backed by TGI or vLLM |
| **TGI & vLLM** | High-throughput open-source LLM inference servers | Continuous batching, PagedAttention, OpenAI-compatible HTTP |

### Very Advanced / Production Internals

#### How Model Repositories Work Under the Hood
A Hugging Face model repository is a **Git repository backed by large-object storage** (Git LFS / Xet storage + global CloudFront/CDN edge caching):
- Small configuration files (`config.json`, `tokenizer_config.json`, `generation_config.json`, `README.md`) live directly in Git history.
- Multi-gigabyte weight files (`model-00001-of-00004.safetensors`) are stored as **content-addressed pointers** in Git and fetched over HTTPS range requests from CDN edges.

#### Supply-Chain Pinning: Branch vs Commit SHA
In production CI/CD pipelines, **never** deploy `from_pretrained("org/model")` without pinning `revision`:
- Pulling `main` resolves a mutable ref that can change if an upstream maintainer updates weights or `tokenizer_config.json`.
- Pinning the 40-character Git commit SHA (`revision="895721a..."`) guarantees bit-for-bit reproducible artifacts across staging and production builds.

```mermaid
flowchart TB
    HFHub["Hugging Face Hub\n(Git Metadata + Xet/LFS Weight Blobs)"]

    HFHub -->|"Prototyping & Batch Jobs"| Transformers["Local Python (transformers + accelerate)"]
    HFHub -->|"Interactive Demos"| Spaces["HF Spaces (Gradio / Docker)"]
    HFHub -->|"Zero-Ops Managed Cloud"| Endpoints["HF Inference Endpoints (Dedicated VPC/GPU)"]
    HFHub -->|"Self-Hosted High Throughput"| ProdServers["Production GPU Servers (vLLM / TGI on K8s or ECS)"]

    ProdServers --> PagedAttn["PagedAttention + Continuous Batching\n(OpenAI-Compatible API)"]
```

---

## 2. Configuring and Securing Hugging Face Account

### Beginner Intuition

Public models on Hugging Face can often be browsed freely, but **real-world engineering requires an authenticated account and an API token (`hf_...`)**:
1. **Gated Models:** Top open-weight families (Google Gemma, Meta Llama) require accepting their license agreement on your account before downloading.
2. **Higher Rate Limits:** Unauthenticated downloads share strict IP rate limits and frequently receive `HTTP 429 Too Many Requests`.
3. **Private Org Repos:** Reading private fine-tuned weights or pushing LoRA adapters requires authorization.

### Intermediate Mechanics

#### Fine-Grained Access Tokens vs Legacy Tokens
Always create **Fine-Grained Access Tokens** (under *Settings → Access Tokens*) rather than broad legacy `Read`/`Write` tokens:
- **Inference / Deployment Service Token:** Grant *only* `"Read access to contents of all public gated repos you can access"` (plus read access to your specific private repo if needed). If leaked, an attacker cannot overwrite models or delete repositories.
- **CI/CD Training Pipeline Token:** Grant `Write` permission scoped strictly to the target model repository namespace.

#### Environment Variables & `git-credential-store` Caveats
- **Standard Environment Variable:** `HF_TOKEN=hf_...` (modern standard across `huggingface_hub`, `transformers`, `vLLM`, and `TGI`; `HUGGING_FACE_HUB_TOKEN` is legacy).
- **Avoid `git-credential-store` on Shared Hosts:** Running `huggingface-cli login --add-to-git-credential` writes your token in **cleartext** to `~/.git-credentials` (or `~/.cache/huggingface/token` with `0600` permissions). On multi-tenant servers, CI runners, or Docker images, inject `HF_TOKEN` at runtime via secret managers (AWS Secrets Manager, GitHub Actions Secrets, `.env` excluded by `.gitignore`)—never bake `HF_TOKEN` into a `Dockerfile` `ENV` or `ARG` layer!

#### Enterprise Hub & Organization Gating
Organizations on Hugging Face Enterprise enforce:
- **SAML SSO / SCIM** identity provisioning
- **Access Requests & Approval Queues** for gated organizational models
- **IP Allowlists** & **Audit Logs** tracking every `model.safetensors` download

### Very Advanced / Production Internals

#### Deserialization Security: `safetensors` vs `pickle` (`.bin`)
Legacy PyTorch `.bin` files use Python's `pickle` module. Unpickling an untrusted `.bin` checkpoint can execute **arbitrary OS commands** via `__reduce__` gadgets during `torch.load()`!
- **`safetensors`** stores purely a JSON header (tensor names, shapes, dtypes, byte offsets) followed by raw contiguous byte buffers. There is **zero code execution** on load.
- **Hardening Checklist for Production:**
  1. Prefer repos providing `*.safetensors` (`use_safetensors=True`).
  2. Keep `trust_remote_code=False` (default) unless you have audited every `.py` modeling file in the pinned `revision` commit.
  3. Set `HF_HUB_OFFLINE=1` inside air-gapped production inference containers after baking/mounting verified weights.
  4. Set `HF_HUB_DISABLE_TELEMETRY=1` in strict compliance environments.

```mermaid
flowchart LR
    Env["Runtime Secret: HF_TOKEN"] --> Auth["HF Hub Auth Check"]
    Auth -->|"Invalid / Missing"| E401["HTTP 401 Unauthorized"]
    Auth -->|"Valid Token"| License{"Gated Repo License\nAccepted by User/Org?"}
    License -->|"No"| E403["HTTP 403 Forbidden\n(Accept Terms on Hub UI)"]
    License -->|"Yes"| Download["CDN Signed URL Download"]
    Download --> Verify{"Format Check"}
    Verify -->|"safetensors"| SafeLoad["Zero-Code-Exec mmap() Load"]
    Verify -->|"Legacy .bin (pickle)"| Warn["Security Risk: Avoid in Untrusted Repos"]
```

---

## 3. Accessing Instruct-Tuned Models (Google Gemma)

### Beginner Intuition

When you browse Hugging Face, you will see pairs of models like:
- `google/gemma-2-2b` (**Base / Pre-trained model**)
- `google/gemma-2-2b-it` (**Instruct-Tuned model**)

A **Base model** was trained solely to predict the next token on trillions of words of web text. If you ask `"What is Kubernetes?"`, it might reply with `"What is Docker? What is Terraform?"` because it thinks it is completing a quiz webpage! An **Instruct-Tuned (`-it`) model** has undergone Supervised Fine-Tuning (SFT) and preference alignment (RLHF/DPO) to recognize conversational turns (`user`, `model`) and behave as a helpful assistant.

### Intermediate Mechanics

#### Accessing Gated Gemma Repositories
1. Log into Hugging Face and visit [`google/gemma-2-2b-it`](https://huggingface.co/google/gemma-2-2b-it) (or `google/gemma-3-4b-it`).
2. Click **"Acknowledge license"** to grant your HF account read access.
3. Ensure your `HF_TOKEN` has permission to read gated repos (`Read access to contents of all public gated repos you can access`).
4. Export `HF_TOKEN` before running Python or CLI commands.

#### Chat Templates via `tokenizer.apply_chat_template`
Every instruct model was fine-tuned with specific delimiter tokens (ChatML `<|im_start|>`, Llama-3 `<|start_header_id|>`, or Gemma `<start_of_turn>`). Hardcoding prompt strings manually is brittle and error-prone. Always delegate formatting to the model's bundled Jinja2 template via `tokenizer.apply_chat_template`:

```python
messages = [
    {"role": "user", "content": "Explain KV caching in 2 sentences."}
]
prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
)
```

For Gemma-2-IT, this renders:
```text
<bos><start_of_turn>user
Explain KV caching in 2 sentences.<end_of_turn>
<start_of_turn>model
```
Notice `add_generation_prompt=True` appends `<start_of_turn>model\n` so the model immediately generates the assistant's answer instead of continuing the user turn!

### Very Advanced / Production Internals

#### Gemma Chat Template Quirks & System Role Handling
> [!WARNING]
> **Gemma 2 System Role Gotcha:** Unlike OpenAI or Llama-3 templates, Google Gemma 2's Jinja2 `chat_template` inside `tokenizer_config.json` explicitly raises `jinja2.exceptions.TemplateError: System role not supported` if you pass `{"role": "system", ...}`!

Production adapters handle this cleanly by inspecting whether the template accepts `system`—or folding the system instruction into the first `user` message (`f"{system_prompt}\n\n{user_prompt}"`) when targeting Gemma 2 (note that Gemma 3 added richer instruction support, so checking dynamically or normalizing per model family is essential).

#### EOS vs `<end_of_turn>` Stop Token Bug
A classic local-inference bug occurs when generation doesn't stop after the assistant answers and instead hallucinates a fake next `user` turn!
- In Gemma, `<eos>` (`eos_token_id=1`) is often distinct from `<end_of_turn>` (`107`).
- Always pass **both** stop token IDs to `model.generate(..., eos_token_id=terminators)`:
```python
terminators = [
    id_ for id_ in (
        tokenizer.eos_token_id,
        tokenizer.convert_tokens_to_ids("<end_of_turn>"),
    )
    if id_ is not None and id_ != tokenizer.unk_token_id
]
```

```mermaid
flowchart LR
    Base["Base Pre-trained Weights\n(Next-Token Completion Only)"] -->|"SFT + RLHF/DPO"| Instruct["Instruct-Tuned (-it) Weights"]
    Messages["Python List[dict]\nrole: user / assistant"] --> Apply["tokenizer.apply_chat_template(\nadd_generation_prompt=True)"]
    Jinja["tokenizer_config.json\nJinja2 Chat Template"] --> Apply
    Apply --> Rendered["<bos><start_of_turn>user\n...<end_of_turn>\n<start_of_turn>model\n"]
    Rendered --> Tokens["Token IDs -> model.generate(eos_token_id=[eos, <end_of_turn>])"]
```

---

## 4. Installing and Using Hugging Face CLI Tools

### Beginner Intuition

Downloading a 15 GB model inside a Python script just to inspect its files or check how much disk space old models are consuming is clunky. The **Hugging Face CLI** (`huggingface-cli` / `hf`) lets you authenticate, download specific files, inspect your cache, delete stale weights, and create repositories directly from your terminal.

### Intermediate Mechanics

#### Installation (with Rust Accelerator)
```bash
pip install -U "huggingface_hub[cli]" hf_transfer
```
*(Note: Recent versions of `huggingface_hub` ship both `huggingface-cli` and the shorter `hf` command alias.)*

#### Core Daily Commands
```bash
# 1. Authenticate interactively (or via --token $HF_TOKEN)
huggingface-cli login
huggingface-cli whoami

# 2. Download an entire model or only specific files (e.g., only a single GGUF quant)
huggingface-cli download google/gemma-2-2b-it
huggingface-cli download bartowski/gemma-2-2b-it-GGUF \
  --include "*Q4_K_M.gguf" \
  --local-dir ./models/gemma2-gguf

# 3. Inspect disk usage across cached models and datasets
huggingface-cli scan-cache

# 4. Safely reclaim disk space (interactive TUI)
huggingface-cli delete-cache

# 5. Create a new private model repository
huggingface-cli repo create my-org/finetuned-gemma-support --type model --private
```

#### Rust-Accelerated Downloads (`hf_transfer`)
Standard Python `requests`/`urllib3` single-stream downloads often plateau at 30–80 MB/s. Setting:
```bash
export HF_HUB_ENABLE_HF_TRANSFER=1
```
delegates file transfers to **`hf_transfer`**, a Rust Tokio engine that splits large `safetensors` files into parallel HTTP range chunks, saturating 1–10 Gbps links.

### Very Advanced / Production Internals

#### Inside `~/.cache/huggingface/hub/`
Hugging Face uses a **deduplicated content-addressable cache** modeled after Git:

```text
~/.cache/huggingface/hub/
└── models--google--gemma-2-2b-it/
    ├── refs/
    │   └── main                     # Text file containing 40-char commit SHA
    ├── blobs/
    │   ├── 4a9f...c12e              # Actual 2.4GB safetensors binary (immutable SHA-256)
    │   └── 9b12...001a              # config.json blob
    └── snapshots/
        └── 299a8560.../             # Commit SHA directory
            ├── config.json -> ../../blobs/9b12...001a
            └── model-00001-of-00002.safetensors -> ../../blobs/4a9f...c12e
```

**Why this matters in Docker builds:**
If you download via the default cache and `COPY` `snapshots/` into a Docker image, symlinks pointing to `../../blobs/` break unless `blobs/` is copied too! Using `--local-dir ./weights` (in `huggingface_hub >= 0.23`) materializes regular files directly without `.cache` symlinks, making multi-stage Docker `COPY --from=downloader /weights /app/weights` clean and deterministic.

#### `hf_transfer` Operational Caveats
- `hf_transfer` trades standard progress bars and Python `HTTP_PROXY` hooks for raw Rust throughput; if you hit corporate proxy TLS errors, temporarily unset `HF_HUB_ENABLE_HF_TRANSFER`.
- Newer Hugging Face repositories also integrate **`hf_xet`**, enabling chunk-level deduplication so uploading a fine-tuned checkpoint only transmits changed tensor chunks rather than the entire multi-GB file.

```mermaid
flowchart TB
    CLI["huggingface-cli download\n(HF_HUB_ENABLE_HF_TRANSFER=1)"] -->|"Parallel HTTP Range Requests"| CDN["HF CDN / Xet Storage"]
    CDN --> Blobs["blobs/<sha256>\n(Deduplicated Immutable Bytes)"]
    Refs["refs/main -> <commit_sha>"] --> Snapshots["snapshots/<commit_sha>/\n(Symlinks to blobs/)"]
    Blobs -.->|"Symlinked"| Snapshots
    CLI -->|"--local-dir ./weights"| LocalDir["Clean Self-Contained Folder\n(Docker COPY Friendly)"]
```

---

## 5. Model Downloading & Execution from HF Hub

### Beginner Intuition

Once you have access to a model on Hugging Face, loading it in Python requires two building blocks from `transformers`:
1. **`AutoTokenizer`**: Converts human text into integer token IDs and formats chat turns.
2. **`AutoModelForCausalLM`**: Loads the neural network layers onto your GPU (NVIDIA CUDA, Apple Silicon MPS) or CPU to predict next tokens.

### Intermediate Mechanics

#### Standard `AutoTokenizer` + `AutoModelForCausalLM` Pattern
```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "google/gemma-2-2b-it"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    dtype=torch.bfloat16,
    device_map="auto",
)
```

#### Key Loading Parameters Explained
- **`safetensors` Memory-Mapping:** When `*.safetensors` files are present, `transformers` automatically uses `safetensors.torch.load_file`, avoiding pickle execution and allowing OS virtual memory paging.
- **`device_map="auto"` (`accelerate`):** Automatically inspects available GPU VRAM, CPU RAM, and disk, then shards transformer blocks across devices (`cuda:0`, `cuda:1`, or fallback `cpu`) so a model larger than one GPU can still load.
- **`torch.bfloat16` vs `float16` vs `float32`:** Cuts weight memory in half (2 bytes/param instead of 4) while preserving FP32's dynamic exponent range.
- **4-bit & 8-bit Quantization with `bitsandbytes` (CUDA):**
  ```python
  from transformers import BitsAndBytesConfig

  bnb_config = BitsAndBytesConfig(
      load_in_4bit=True,
      bnb_4bit_quant_type="nf4",
      bnb_4bit_compute_dtype=torch.bfloat16,
      bnb_4bit_use_double_quant=True,
  )
  ```
  Compresses a 7B model from ~14 GB (`bfloat16`) down to ~4.5 GB VRAM so it fits on a single 8 GB GPU! *(Note: `bitsandbytes` 4-bit primarily targets NVIDIA CUDA; on Apple Silicon MPS, use `bfloat16`/`float16` or MLX/GGUF.)*
- **Real-Time Streaming with `TextIteratorStreamer`:** `model.generate()` is blocking by default. Running `model.generate()` inside a background `threading.Thread` while iterating over a `TextIteratorStreamer` yields tokens live as they decode.

### Very Advanced / Production Internals

#### `safetensors` Zero-Copy `mmap()` & Peak RAM Reduction
Legacy `torch.load("pytorch_model.bin")` reads the pickle stream into CPU RAM, constructs tensors, and *then* moves them to GPU—causing **2x peak host RAM spikes** (e.g., 28 GB RAM just to load a 14 GB model). `safetensors` memory-maps the file directly: the OS only faults 4 KB pages from SSD when tensor slices are copied to GPU, keeping host RAM overhead near zero when paired with `low_cpu_mem_usage=True` (enabled automatically by `device_map="auto"`).

#### Why `bfloat16` Prevents NaNs in Modern LLMs
| Dtype | Sign | Exponent Bits | Mantissa Bits | Max Value | Gemma / Llama Stability |
|---|---|---|---|---|---|
| `float32` | 1 | 8 | 23 | $3.4 \times 10^{38}$ | Reference precision (2x VRAM) |
| `float16` | 1 | 5 | 10 | $65{,}504$ | **Overflows (`NaN`/`inf`)** in deep RMSNorm/attention |
| `bfloat16` | 1 | 8 | 7 | $3.4 \times 10^{38}$ | **Safe** — identical range to FP32 at half the memory |

#### `bitsandbytes` NF4 & Double Quantization Math
Neural network weights empirically follow a zero-centered normal distribution $\mathcal{N}(0, \sigma^2)$. Uniform 4-bit integers (`INT4`) waste quantization bins on rare tail values. **NF4 (4-bit NormalFloat)** places its 16 quantization levels at equal-probability quantiles of $\mathcal{N}(0, 1)$, minimizing expected quantization error. **Double Quantization** then quantizes the 32-bit block scaling constants themselves into 8-bit floats (`FP8`), saving an additional ~0.37 bits per parameter.

#### Why `transformers.generate()` Fails at High-Concurrency Serving (vLLM & TGI)
Calling `model.generate()` inside a FastAPI endpoint works for **1–2 concurrent users**, then collapses under load due to three bottlenecks:
1. **Static Batch Padding:** Batching a 50-token prompt with a 2,000-token prompt pads the short request with 1,950 dummy tokens, wasting GPU FLOPs and holding the batch hostage until the longest sequence finishes.
2. **Contiguous KV Cache Fragmentation:** Pre-allocating a contiguous `max_seq_len` KV tensor per request wastes **60%–80% of GPU VRAM** to internal/external fragmentation.
3. **Lack of Iteration-Level Scheduling:** New requests wait for the entire batch to complete rather than slotting in on the very next decode step.

**How Production Engines Solve This:**
- **vLLM (PagedAttention):** Splits each request's KV cache into non-contiguous fixed-size **KV blocks** (e.g., 16 tokens/block) tracked by a logical-to-physical **Block Table**—identical to OS virtual memory paging! Combined with **Continuous Batching** and **Prefix Caching**, vLLM achieves **10x–24x higher throughput** than naive `transformers`.
- **TGI (Text Generation Inference):** Hugging Face's production Rust + Python/CUDA server featuring FlashAttention, PagedAttention, tensor parallelism across multi-GPU nodes, token streaming SSE, and Prometheus observability out of the box.

```mermaid
flowchart TB
    subgraph Naive["Naive transformers.generate() KV Allocation"]
        N1["Req A (100 tokens): Allocated [2048 slots] -> 95% Wasted"]
        N2["Req B (300 tokens): Allocated [2048 slots] -> 85% Wasted"]
    end

    subgraph Paged["vLLM / TGI PagedAttention"]
        TableA["Req A Block Table\nLogical [0,1] -> Physical [7, 2]"]
        TableB["Req B Block Table\nLogical [0,1,2] -> Physical [0, 5, 4]"]
        Pool["Physical GPU VRAM KV-Block Pool\n[0][1][2][3][4][5][6][7]"]
        TableA --> Pool
        TableB --> Pool
    end
```

---

## 6. Runnable Code & CLI Workflows

1. **CLI Mastery Script:** [`code/hf_cli_cheatsheet.sh`](code/hf_cli_cheatsheet.sh) — Safe, documented shell reference for `huggingface-cli` auth, Rust `hf_transfer`, gated downloads, cache scanning/pruning, and repo creation.
2. **Gemma Inference Runner:** [`code/hf_gemma_inference.py`](code/hf_gemma_inference.py) — Clean Python script supporting CUDA / Apple Silicon MPS / CPU auto-detection, optional 4-bit NF4 `bitsandbytes` quantization, safe Gemma `apply_chat_template()` normalization, dual stop-token termination, and real-time `TextIteratorStreamer` output.
