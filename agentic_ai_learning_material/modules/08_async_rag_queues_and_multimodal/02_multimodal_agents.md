# 02. Multimodal Agents & Sending Multimedia (Images) to LLMs

> **Module 08 — Part 2:** Understanding how Vision-Language Models (VLMs) see pixels, how Multimodal RAG (like ColPali) replaces brittle PDF OCR pipelines, and how to engineer cost-predictable, production-grade image payloads for OpenAI and Gemini.

---

## Table of Contents
1. [What Is a Multimodal Agent?](#1-what-is-a-multimodal-agent)
2. [Multimodal Architectures: Early Fusion, Cross-Attention & ViT Patch Adapters](#2-multimodal-architectures-early-fusion-cross-attention--vit-patch-adapters)
3. [Multimodal RAG with Page-Screenshot Embeddings (ColPali)](#3-multimodal-rag-with-page-screenshot-embeddings-colpali)
4. [Sending Multimedia (Images) to LLMs: Base64 vs Pre-Signed URLs & Files API](#4-sending-multimedia-images-to-llms-base64-vs-pre-signed-urls--files-api)
5. [OpenAI Vision Token Cost Math (`detail: "low"` vs `"high"` 512×512 Tiles)](#5-openai-vision-token-cost-math-detail-low-vs-high-512x512-tiles)
6. [Gemini `inline_data`, Files API & Multi-Provider Payload Design](#6-gemini-inline_data-files-api--multi-provider-payload-design)
7. [Structured JSON Extraction from Invoices, Diagrams & UI Screenshots](#7-structured-json-extraction-from-invoices-diagrams--ui-screenshots)

---

## 1. What Is a Multimodal Agent?

### Beginner Intuition
A **text-only agent** is like a brilliant analyst locked in a room who can only read typed transcripts. If you hand them a scanned invoice, a screenshot of a broken checkout button, or a noisy Zoom audio clip, someone else first has to transcribe and describe it into text—losing layout, color, charts, and visual nuance along the way.

A **Multimodal Agent** is an AI agent that can **natively perceive** multiple sensory modalities—**images, PDF page renders, audio, and video**—alongside text, and **use tools** to act on what it perceives (zooming in, cropping a region, querying a database, calling an API, or verifying a UI bug).

### Intermediate Mechanics: The Multimodal Agent Loop

```mermaid
flowchart LR
    Input["Multimodal Input (Text + Screenshot / Invoice / Audio)"] --> Agent["VLM Reasoning Core (GPT-4o / Gemini 2.5)"]
    Agent -->|"Needs sharper crop or DB lookup"| Tool["Tool Execution (Crop Image / SQL / Vector RAG / Code)"]
    Tool -->|"Tool Output (Cropped PNG / JSON rows)"| Agent
    Agent -->|"Final Grounded Output"| Out["Structured Pydantic JSON or User Answer"]
```

Three primary families of multimodal agents appear in production:
1. **Vision + UI / QA Agents:** Inspect Playwright/Selenium browser screenshots, verify CSS layout alignment, locate buttons visually, or diagnose error banners (`"Why did checkout fail in this screenshot?"`).
2. **Document Intelligence Agents:** Extract line items, signatures, checkboxes, and multi-column financial tables from PDFs, medical forms, and engineering blueprints without brittle regex/OCR pipelines.
3. **Audio + Vision Support Agents:** Process customer voice recordings + product damage photos in an async RQ pipeline to classify warranty claims automatically.

### Very Advanced / Production Internals: Visual Grounding vs Hallucinated OCR
Why do multimodal agents sometimes misread a small number on a 4K invoice?
- **Resolution Bottleneck:** Before tokens hit the Transformer, the VLM downscales or crops images into fixed patch grids (typically `14×14` or `16×16` pixel patches). If a `10px` invoice digit shrinks below ~`8px` after resizing, the ViT patch features blur digits like `3`, `8`, and `9`.
- **Agentic Visual Zoom Pattern:** Instead of passing one huge 4000×6000 image at high cost, a production multimodal agent runs a two-pass loop:
  1. **Pass 1 (`detail="low"`):** Locate bounding-box region `[x1, y1, x2, y2]` of the totals table (costs ~85 tokens).
  2. **Tool Call (`crop_region`):** Python `Pillow` crops that exact region at native DPI.
  3. **Pass 2 (`detail="high"`):** Read the cropped table with crystal-clear native pixels.

---

## 2. Multimodal Architectures: Early Fusion, Cross-Attention & ViT Patch Adapters

### Beginner Intuition
A Transformer only understands **vectors (embeddings)** in a sequence. How do you feed an image of a cat or an architecture diagram into a Transformer trained on words? Researchers solved this in three main architectural ways.

### Intermediate & Very Advanced Mechanics

```mermaid
flowchart TB
    subgraph A["1. ViT + Patch Adapter (LLaVA / Qwen-VL Style)"]
        I1["Image"] --> ViT1["Frozen Vision Transformer (ViT)"]
        ViT1 -->|"Patch Embeddings"| MLP["Projector MLP / Q-Former"]
        T1["Text Tokens"] --> Emb1["Text Embeddings"]
        MLP --> Concat1["Concatenate into 1 Sequence"]
        Emb1 --> Concat1
        Concat1 --> LLM1["Autoregressive LLM Decoder"]
    end

    subgraph B["2. Cross-Attention Fusion (Flamingo / LLaMA 3.2 Vision)"]
        I2["Image"] --> ViT2["Vision Encoder"]
        ViT2 -->|"Keys & Values (K_v, V_v)"| XAttn["Gated Cross-Attention Layers Inside LLM"]
        T2["Text Tokens"] -->|"Queries (Q_t)"| XAttn
        XAttn --> LLM2["LLM Output"]
    end

    subgraph C["3. Native Early Fusion (Gemini / GPT-4o / Chameleon)"]
        I3["Image Patches / Audio Frames"] --> Lin["Lightweight Linear Patch Embedder"]
        T3["Text Tokens"] --> Emb3["Text Embeddings"]
        Lin --> Unified["Single Unified Multimodal Transformer"]
        Emb3 --> Unified
    end
```

#### Deep Comparison of the Three Architectures

| Architecture | How Vision Meets Text | Key Advantage | Key Trade-off / Bottleneck |
|---|---|---|---|
| **ViT + Projection Adapter** (e.g., LLaVA, InternVL) | Image is split into `14×14` patches → Vision Transformer (`CLIP`/`SigLIP`) → 2-layer MLP projects visual vectors into LLM's hidden dimension $d_{\text{model}}$, prepended before text tokens | Cheap to train; reuses strong pre-trained ViT + pre-trained LLM | Visual tokens consume the LLM's context window ($O(N^2)$ attention cost grows with image count) |
| **Gated Cross-Attention** (e.g., Flamingo, Llama-3.2-Vision) | Text tokens stay in the main sequence; frozen/gated cross-attention blocks inserted every $k$ LLM layers attend from text queries $Q_{\text{text}}$ to visual keys/values $K_{\text{vis}}, V_{\text{vis}}$ | Context window length stays small even for many high-res images; preserves 100% text-only performance when gate $= 0$ | Harder to generate native interleaved images/audio; spatial reasoning across dense text+image interleaving can lag early fusion |
| **Native Early Fusion** (e.g., Gemini 1.5/2.5, GPT-4o) | Raw image patches, audio frames, and text BPE tokens are mapped into a **single shared embedding space** and trained end-to-end jointly from scratch | Deepest cross-modal reasoning (reading tiny chart labels, counting objects, native audio/video understanding) | Enormous pre-training compute; high KV-cache memory during long video/multi-image contexts |

#### How ViT Patchification Works Mathematically
Given an image $X \in \mathbb{R}^{H \times W \times C}$ (for example $512 \times 512 \times 3$) and patch size $P = 16$:
1. The image is reshaped into $N = \frac{H \times W}{P^2} = \frac{512 \times 512}{256} = 1024$ flattened patches of dimension $P^2 C = 16 \times 16 \times 3 = 768$.
2. A linear projection maps each flattened patch to $d_{\text{vis}}$ and adds 2D positional embeddings.
3. Many modern VLMs (like Qwen2-VL / GPT-4o) apply **2×2 spatial token merging (Pixel Unshuffle)** after the ViT, compressing $1024$ patches down to $256$ visual tokens (or ~`170` tokens per `512×512` tile in OpenAI's tokenizer) before entering the LLM!

---

## 3. Multimodal RAG with Page-Screenshot Embeddings (ColPali)

### Beginner Intuition
Traditional PDF RAG is notoriously fragile:
1. Extract text with `pypdf` or OCR → **mangles two-column layouts**.
2. Try to parse tables with `pdfplumber` or `Unstructured` → **loses chart lines, bar graphs, flowcharts, and spatial headers**.
3. Chunk text blindly → **splits a chart caption from its diagram**.

**Visual Document RAG (ColPali — Contextualized Late Interaction over PaliGemma)** flips this upside down:
**Stop parsing PDFs into text!** Render every PDF page as an image (e.g., 150 DPI PNG) and embed the **page screenshot directly** using a Vision-Language Model!

### Intermediate & Very Advanced Mechanics: ColPali & MaxSim Late Interaction

```mermaid
flowchart LR
    subgraph Indexing["Offline Indexing (Zero OCR!)"]
        PDF["100-Page Financial PDF"] -->|"pdf2image (150 DPI)"| PNG["Page Screenshots (P1..P100)"]
        PNG -->|"ColPali VLM (PaliGemma)"| MultiVec["~1024 Patch Vectors per Page (128-dim each)"]
        MultiVec --> VDB["Vector DB (Qdrant Multi-Vector Collection)"]
    end

    subgraph Query["Online Async RAG Query"]
        Q["User Query: 'What was Q3 operating margin in chart 4?'"] -->|"ColPali Text Encoder"| QVec["M Query Token Vectors (128-dim)"]
        QVec -->|"MaxSim Scoring"| VDB
        VDB -->|"Top-3 Page Screenshots"| VLM["GPT-4o / Gemini Vision"]
        VLM -->|"Grounded Answer citing Page 14 Chart 4"| Ans["Final Response"]
    end
```

#### The ColBERT / ColPali `MaxSim` Math
Instead of compressing an entire dense page screenshot into **one single 1536-dim vector** (which averages away tiny footnotes and charts), ColPali preserves **one `128`-dim vector per image patch** ($N_d \approx 1030$ vectors per page). For a query with $N_q$ text token vectors $Q = \{q_1, \dots, q_{N_q}\}$ and document page patch vectors $D = \{d_1, \dots, d_{N_d}\}$:

$$\text{Score}(Q, D) = \sum_{i=1}^{N_q} \max_{j=1}^{N_d} \left( q_i \cdot d_j^\top \right)$$

- Each query token (e.g., `"margin"`, `"Q3"`, `"chart"`) finds the **single best-matching visual patch** on the page and sums those maximum similarities.
- **Storage Trade-off:** Storing `1030` vectors × `128` floats per page ≈ `527 KB/page` (or `~66 KB/page` with **binary quantization**: `1030 × 128 bits = 16.5 KB`!). Qdrant supports native multi-vector `MaxSim` + binary quantization out of the box.
- **Result:** Dramatic retrieval accuracy jumps on financial reports, engineering schematics, slide decks, and scanned forms—with **zero OCR brittle heuristics**.

---

## 4. Sending Multimedia (Images) to LLMs: Base64 vs Pre-Signed URLs & Files API

### Beginner Intuition
An LLM API lives on remote servers (OpenAI, Google, Anthropic). To show it an image sitting on your laptop or worker disk, you either:
1. **Mail the image bytes directly inside your JSON request** (Base64 Data URI / Gemini `inline_data`), OR
2. **Upload the image to cloud storage (S3 / GCS / Gemini Files API) and send a secure link** (Pre-signed HTTPS URL or File URI).

### Intermediate Mechanics: Transport Options Compared

| Method | How It Works | Payload Overhead | Best Use Case |
|---|---|---|---|
| **Base64 Data URL** (`data:image/png;base64,...`) | Encodes binary image bytes into ASCII text embedded inside JSON | **+33% size inflation** ($\lceil n/3 \rceil \times 4$ bytes) | Small/medium images (< 2–4 MB), private internal networks where OpenAI cannot reach your local files, quick prototypes |
| **Pre-Signed HTTPS URL** (`https://bucket.s3.../img.png?X-Amz-Signature=...`) | OpenAI's servers fetch the image directly from your S3/R2/GCS bucket | **0% JSON bloat** | High-throughput Async RQ pipelines! Enqueue only the S3 key in Valkey instead of bloating Valkey RAM with 4 MB Base64 strings |
| **Gemini Files API** (`client.files.upload(...)`) | Uploads binary media once to Google's servers (retained 48 hours free of charge) and references its `file_uri` across multiple prompts | **0% per-prompt bloat** | Large PDFs, multi-image batches, audio, and video (> 20 MB total request size), or querying the same document repeatedly |

> [!IMPORTANT]
> **Critical Queue Design Rule:** Never push multi-megabyte Base64 image strings directly into a Redis/Valkey RQ job payload if you can avoid it!
> - 1,000 queued 3 MB Base64 images = **3 GB of Valkey RAM** (plus `zlib` + `pickle` CPU overhead on every enqueue/dequeue!).
> - **Production Pattern:** FastAPI streams the uploaded image to **S3 / MinIO / local shared volume**, and enqueues only `{"image_path": "s3://uploads/abc.png"}` (~100 bytes) into Valkey! The RQ worker loads and encodes/resizes the image right before calling the VLM.

#### MIME Types & Provider Limits (Verify Before Sending!)
- **Supported Image MIME Types (OpenAI & Gemini):** `image/png`, `image/jpeg`, `image/webp`, `image/gif` (non-animated for OpenAI). Always inspect magic bytes or Pillow `img.format` rather than trusting filenames!
- **OpenAI Limits:** Up to **20 MB per image** (or 50 MB total payload depending on endpoint), max `detail="high"` tile scaling caps at `2048×2048` / shortest side `768px`.
- **Gemini Inline Limit:** Total `generateContent` request size (prompt + all `inline_data` base64 parts) must stay **under 20 MB**; anything larger **must** use the Gemini Files API (up to **2 GB** per file).

---

## 5. OpenAI Vision Token Cost Math (`detail: "low"` vs `"high"` 512×512 Tiles)

### Beginner Intuition
Unlike text—where 1 word ≈ 1.3 tokens—how many tokens does an image cost? OpenAI prices images by cutting them into **512×512 pixel squares ("tiles")**, just like cutting a sheet of paper into sticky notes.

### Intermediate & Very Advanced Mechanics: Exact OpenAI Tile Math

When using OpenAI Chat Completions (`gpt-4o`, `gpt-4o-mini`, `gpt-4.1` family—note that specific models like `gpt-4o-mini` apply an internal multiplier on image tokens, while `gpt-4o` uses the standard `85 + 170 × tiles` formula):

#### Case 1: `detail: "low"`
- OpenAI downscales the image to fit within `512×512` and charges a **flat cost**:
  $$\text{Tokens}_{\text{low}} = 85\text{ tokens}$$
- **When to use:** Image classification ("is this an invoice or a cat?"), coarse layout detection, thumbnail triage, or Pass 1 of a visual zoom agent.

#### Case 2: `detail: "high"` (Exact 4-Step Algorithm)

Let the original image dimensions be $(W, H)$:

1. **Step 1 — Fit inside `2048 × 2048` bounding box (preserving aspect ratio):**
   If $\max(W, H) > 2048$:
   $$s_1 = \frac{2048}{\max(W, H)}, \quad W_1 = \lfloor W \cdot s_1 \rfloor, \quad H_1 = \lfloor H \cdot s_1 \rfloor$$
   Otherwise $(W_1, H_1) = (W, H)$.

2. **Step 2 — Scale shortest side to `768 px` (if > 768 px, or per OpenAI's shortest-side rule):**
   If $\min(W_1, H_1) > 768$:
   $$s_2 = \frac{768}{\min(W_1, H_1)}, \quad W_2 = \lfloor W_1 \cdot s_2 \rfloor, \quad H_2 = \lfloor H_1 \cdot s_2 \rfloor$$
   *(Note: If the image is already smaller than `768px` on its shortest side, e.g. `600×400`, no upscaling is needed—it stays `600×400`.)*

3. **Step 3 — Count `512 × 512` tiles covering $(W_2, H_2)$:**
   $$\text{tiles}_x = \left\lceil \frac{W_2}{512} \right\rceil, \quad \text{tiles}_y = \left\lceil \frac{H_2}{512} \right\rceil, \quad T = \text{tiles}_x \times \text{tiles}_y$$

4. **Step 4 — Compute Total Image Tokens:**
   $$\text{Tokens}_{\text{high}} = 85 + 170 \times T$$

#### Worked Examples (Verify Your Intuition!)

| Original Size $(W \times H)$ | Step 1 ($\le 2048$) | Step 2 (Short side $\le 768$) | Grid ($\lceil W_2/512\rceil \times \lceil H_2/512\rceil$) | Tiles $T$ | Total Tokens (`gpt-4o`) |
|---|---|---|---|---|---|
| `1024 × 1024` | `1024 × 1024` | `768 × 768` | `2 × 2` | `4` | $85 + 170(4) = \mathbf{765}$ |
| `2048 × 4096` | `1024 × 2048` | `768 × 1536` | `2 × 3` | `6` | $85 + 170(6) = \mathbf{1,105}$ |
| `4000 × 3000` | `2048 × 1536` | `1024 × 768` | `2 × 2` | `4` | $85 + 170(4) = \mathbf{765}$ |
| `512 × 512` | `512 × 512` | `512 × 512` | `1 × 1` | `1` | $85 + 170(1) = \mathbf{255}$ |
| `1080 × 1080` (`detail="low"`) | — | — | — | `—` | **85** |

> [!TIP]
> **Free Optimization:** Notice `513 × 513` triggers `2 × 2 = 4` tiles (`765` tokens), whereas resizing `513 × 513` down by **1 pixel** to `512 × 512` drops it to `1` tile (`255` tokens)—a **66% cost reduction** with virtually zero visual loss! Similarly, resizing a `1025 × 1025` screenshot to `1024 × 1024` (or `768 × 768` pre-scaled) prevents wasted partial border tiles.

---

## 6. Gemini `inline_data`, Files API & Multi-Provider Payload Design

### Intermediate & Very Advanced Mechanics: Gemini Image Tokenization & APIs

Google Gemini (`gemini-2.5-flash`, `gemini-2.5-pro`) handles image tokens differently from OpenAI:
- **Gemini 1.5 / 2.0 / 2.5 Standard Tiling:**
  - If both width and height are $\le 384\text{ px}$: **258 tokens** flat.
  - Larger images are divided into `768 × 768` tiles (up to 16 tiles), where each tile costs **258 tokens**.
- **Two Native Ways to Send Images via `google-genai` SDK:**
  1. **`Part.from_bytes` / `inline_data`:** Best when bytes are already in worker RAM and total request size `< 20 MB`.
     ```python
     from google import genai
     from google.genai import types

     client = genai.Client()  # Reads GEMINI_API_KEY
     with open("invoice.png", "rb") as f:
         img_bytes = f.read()

     response = client.models.generate_content(
         model="gemini-2.5-flash",
         contents=[
             types.Part.from_bytes(data=img_bytes, mime_type="image/png"),
             "Extract invoice_number, vendor, and total_amount as JSON.",
         ],
     )
     ```
  2. **Gemini Files API (`client.files.upload`):** Best for large PDFs, multi-page image stacks, audio/video, or when running 5 follow-up prompts against the same file:
     ```python
     uploaded = client.files.upload(file="architecture_diagram.png")
     response = client.models.generate_content(
         model="gemini-2.5-flash",
         contents=[uploaded, "List all microservices and message brokers shown."],
     )
     ```
- **Gemini OpenAI-Compatible Endpoint:** Gemini also accepts the OpenAI `image_url` Base64 Data URI format at `https://generativelanguage.googleapis.com/v1beta/openai/`, enabling a single unified vision client (implemented in `project_async_multimodal_rag/multimodal_vision.py`).

---

## 7. Structured JSON Extraction from Invoices, Diagrams & UI Screenshots

### Beginner Intuition
Asking an LLM *"Read this invoice"* returns a chatty paragraph (`"Sure! Here is the invoice..."`) that breaks downstream databases. Instead, combine **Vision input + Pydantic Structured Outputs** (`response_format` in OpenAI or `response_schema` in Gemini) so the model is constrained at the token-sampling level to emit **100% valid JSON matching your schema**.

### Intermediate & Production Example: Invoice + Diagram + UI Extraction

```python
from typing import Literal
from pydantic import BaseModel, Field

class LineItem(BaseModel):
    description: str
    quantity: float = Field(ge=0)
    unit_price: float = Field(ge=0)
    total: float = Field(ge=0)

class InvoiceExtraction(BaseModel):
    vendor_name: str
    invoice_number: str
    invoice_date: str = Field(description="ISO-8601 date YYYY-MM-DD if visible")
    currency: str = Field(default="USD", max_length=5)
    line_items: list[LineItem]
    subtotal: float
    tax: float = 0.0
    grand_total: float
    confidence_notes: list[str] = Field(
        default_factory=list,
        description="Note any blurry, obscured, or ambiguous fields.",
    )

class UIBugReport(BaseModel):
    screen_name: str
    severity: Literal["critical", "high", "medium", "low"]
    broken_elements: list[str]
    visible_error_messages: list[str]
    suggested_css_or_ux_fix: str
```

#### Production Best Practices for Vision Structured Extraction
1. **Arithmetic Cross-Check in Python Worker (Never Trust VLM Math Blindly):**
   After receiving `InvoiceExtraction`, verify in deterministic Python:
   $$\left| \sum_{i} \text{line\_items}[i].\text{total} + \text{tax} - \text{grand\_total} \right| < 0.02$$
   If it fails, trigger an automatic **retry** with `detail="high"` or a cropped totals box, or flag `needs_human_review = True`!
2. **Preserve `confidence_notes` / `illegible` Escape Hatch:** If you force a schema with non-nullable fields and a stamp covers the invoice date, the VLM will **hallucinate** a plausible date unless you explicitly instruct it to return `""` / `null` and log it in `confidence_notes`.
3. **Pre-Normalize EXIF Orientation & Downscale Before Encoding:** Smartphone photos often store sideways pixels with an EXIF rotation tag (`Orientation=6`). Always run `ImageOps.exif_transpose(img)` in Pillow before encoding to PNG/JPEG, or your VLM may read receipts sideways!

---

> [!TIP]
> **Next Step:** Open [`project_async_multimodal_rag/README.md`](project_async_multimodal_rag/README.md) to inspect and run the complete Dockerized **FastAPI + Valkey + Scalable Python RQ + Multimodal Vision** project implementing everything from Parts 1 and 2.
