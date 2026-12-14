# Module 02: OpenAI & Google Gemini APIs — Production Integration & Multi-Provider Routing

Welcome to **Module 02**. In Module 01, you learned how Transformers tokenize text, compute self-attention, and predict the next token. Now you will connect to frontier hosted inference engines—**OpenAI** and **Google Gemini**—and build resilient, production-grade Python clients capable of streaming, cost accounting, rate-limit handling, and seamless multi-provider failover.

```mermaid
flowchart LR
    APP["Application / Agent Loop"] --> ROUTER["Unified LLM Router"]
    ROUTER -->|"Primary: OpenAI SDK"| OAI["OpenAI API\napi.openai.com/v1"]
    ROUTER -->|"Failover / Cost-Opt:\nOpenAI-Compat Endpoint"| GEM["Google Gemini API\ngenerativelanguage.googleapis.com/v1beta/openai/"]
    OAI -->|"429 / 5xx / Timeout"| RETRY["Exponential Backoff\n+ Full Jitter"]
    RETRY -->|"Circuit Open"| GEM
    OAI --> METRICS["Token & Cost\nAccounting Ledger"]
    GEM --> METRICS
```

---

## Table of Contents

1. [Configuring Your OpenAI Account](#1-configuring-your-openai-account)
2. [Invoking OpenAI APIs with Python](#2-invoking-openai-apis-with-python)
3. [Creating and Setting Up Google Gemini Account](#3-creating-and-setting-up-google-gemini-account)
4. [Using Google Gemini with OpenAI-Compatible APIs](#4-using-google-gemini-with-openai-compatible-apis)
5. [Runnable Code Labs](#5-runnable-code-labs)

---

## 1. Configuring Your OpenAI Account

### Beginner Intuition: Keys, Meters, and Speed Limits

Think of calling an LLM API like plugging into an industrial electrical grid:
- **Your API Key** is your cryptographic meter ID—anyone who steals it runs up *your* bill.
- **Prepaid Credits / Billing Tiers** act like your credit limit—if your balance hits `$0`, all requests immediately fail with HTTP `402` or `429 (insufficient_quota)`.
- **Rate Limits (RPM / TPM)** are the fuse box preventing you from melting the provider's GPU cluster (or accidentally bankrupting yourself in a `while True:` bug).

> [!IMPORTANT]
> **ChatGPT Plus / Pro is NOT the OpenAI API.** A `$20/month` ChatGPT web subscription does not include API credits. The API uses separate pay-as-you-go billing under [platform.openai.com](https://platform.openai.com).

### Intermediate Mechanics: Billing Tiers, Rate Limits, & Key Scoping

#### A. Usage Tiers & Dynamic Rate Limits

OpenAI automatically assigns your organization to a **Usage Tier** (`Free`, `Tier 1` through `Tier 5`) based on cumulative spend and account age. Higher tiers unlock higher throughput and newer reasoning models.

Rate limits are enforced across **five independent dimensions** simultaneously—hitting *any one* triggers `429 Too Many Requests`:

| Limit Metric | Full Name | How It Is Measured |
|---|---|---|
| **RPM** | Requests Per Minute | Total HTTP API calls initiated per 60s sliding window |
| **RPD** | Requests Per Day | Daily request cap (mostly Free / Tier 1) |
| **TPM** | Tokens Per Minute | `input_tokens + max_tokens` reserved at request start (adjusted down on completion) |
| **TPD** | Tokens Per Day | Daily token budget, including **Batch API** queue limits |
| **IPM** | Images Per Minute | Image generation / vision processing rate |

> [!WARNING]
> **The `max_tokens` TPM Trap:** OpenAI's rate-limiter deducts `prompt_tokens + max_tokens` from your TPM bucket **before** generation completes. If you set `max_tokens=16384` for a 50-token JSON response, you burn 300x more TPM headroom than necessary and hit `429` prematurely. Always size `max_completion_tokens` tightly!

#### B. Organization Keys vs. Project-Scoped Keys

In older OpenAI setups, a single `sk-...` **User Key** had god-mode access to every model and the entire org budget. Modern production architecture uses **Project-Scoped Keys** (`sk-proj-...`):

```mermaid
flowchart TD
    ORG["OpenAI Organization\nGlobal Billing & ZDR Policy"] --> P1["Project: dev-sandbox\nBudget Cap: $20/mo\nAllowed: gpt-4o-mini"]
    ORG --> P2["Project: prod-agents\nBudget Cap: $2,000/mo\nAllowed: gpt-4.1, o3-mini"]
    ORG --> P3["Project: eval-ci\nBudget Cap: $100/mo\nAllowed: gpt-4o-mini"]
    P1 --> K1["sk-proj-dev-... (Dev Team)"]
    P2 --> K2["sk-proj-prod-... (ECS Secret)"]
    P3 --> K3["sk-proj-ci-... (GitHub Actions)"]
```

- **Isolation:** Compromising `dev-sandbox` cannot touch `prod-agents` budgets or production assistants/vector stores.
- **Model Allowlisting:** Restrict a project so junior scripts cannot accidentally invoke expensive reasoning models (`o1`/`o3`/`gpt-4.5`).
- **Role-Based Access:** Use **Service Accounts** inside projects rather than tying production keys to an individual employee's user account (so keys do not break when someone leaves the company).

#### C. `.env` Security & Secret Hygiene

1. Never commit `.env` files to Git. Add `.env`, `.env.*`, and `*.key` to `.gitignore`, while committing `.env.example` with placeholder values.
2. Enable GitHub **Push Protection** and OpenAI's automated **Secret Scanning** (if an `sk-proj-...` key leaks to a public repo, OpenAI automatically revokes it within seconds).
3. Load secrets explicitly with `python-dotenv` in local development and inject them via IAM/Secrets Manager (AWS Secrets Manager, GCP Secret Manager, Vault) in production.

### Very Advanced / Production Internals: Zero-Downtime Key Rotation, Headers, & ZDR

#### A. Inspecting Rate-Limit Headers in Real Time

Every successful response returns real-time token-bucket telemetry in HTTP headers:

```text
x-ratelimit-limit-requests: 10000
x-ratelimit-limit-tokens: 2000000
x-ratelimit-remaining-requests: 9998
x-ratelimit-remaining-tokens: 1998420
x-ratelimit-reset-requests: 6ms
x-ratelimit-reset-tokens: 47ms
```

High-throughput orchestrators (like async workers in Module 08) read `x-ratelimit-remaining-tokens` and `x-ratelimit-reset-tokens` from the raw response headers via `client.chat.completions.with_raw_response.create(...)` to proactively pace worker concurrency **before** triggering `429` errors.

#### B. Zero-Downtime Key Rotation Architecture

Never delete an active production API key before deploying the new one:

1. **Mint** Key B (`sk-proj-...-v2`) in the same OpenAI Project.
2. **Update** your Secrets Manager / Kubernetes Secret with Key B and roll out containers (or trigger SIGHUP secret reload).
3. **Verify** via OpenAI Usage Dashboard / audit logs that Key A has `0` requests for at least 15–30 minutes (longer than max in-flight job TTL).
4. **Revoke** Key A.

#### C. Enterprise Data Governance & Zero Data Retention (ZDR)

- By default, OpenAI API data is **not** used to train models (unlike consumer ChatGPT free tier), and logs are retained up to 30 days for abuse monitoring.
- Regulated healthcare/finance workloads can request **Zero Data Retention (ZDR)** so prompts and completions are never persisted to disk on OpenAI servers (note: ZDR disables certain stateful features like stored `previous_response_id` server-side state unless configured with enterprise agreements).

---

## 2. Invoking OpenAI APIs with Python

### Beginner Intuition: Your First SDK Call

The official `openai` Python package (`>=1.60.0`) wraps HTTP requests, authentication headers, JSON serialization, retries, and streaming parsers behind a clean Python object:

```python
from openai import OpenAI

client = OpenAI()  # Automatically reads os.environ["OPENAI_API_KEY"]
response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "Explain HTTP 429 in one sentence."}],
)
print(response.choices[0].message.content)
```

### Intermediate Mechanics: Chat Completions vs. Responses API & Streaming

#### A. Chat Completions API vs. Responses API

OpenAI provides two primary generation endpoints in `openai>=1.66+`:

| Feature | Chat Completions (`client.chat.completions.create`) | Responses API (`client.responses.create`) |
|---|---|---|
| **Primary Mental Model** | Stateless array of `messages` (`system`, `developer`, `user`, `assistant`, `tool`) | Stateful or stateless `input` items + built-in hosted tools (`web_search`, `file_search`, `code_interpreter`) |
| **Multi-Provider Portability** | **Universal standard** (supported by Gemini, Ollama, vLLM, Groq, OpenRouter) | OpenAI-specific (though emerging open wrappers exist) |
| **Reasoning & Tool Loops** | Manual loop: execute tool -> append `tool` message -> re-send full history | Optional server-managed state (`previous_response_id`) & native multi-step reasoning items |
| **Response Text Accessor** | `resp.choices[0].message.content` | `resp.output_text` |

> [!TIP]
> **Curriculum Rule of Thumb:** Use **Chat Completions** when building portable multi-provider systems (OpenAI + Gemini + Ollama + vLLM). Use **Responses API** when you want OpenAI's hosted tools or the OpenAI Agents SDK (Module 14).

#### B. Streaming with Server-Sent Events (SSE)

Without streaming, the client blocks until the *entire* response finishes generating (potentially 5–30 seconds). With `stream=True`, OpenAI pushes tokens over a persistent HTTP connection using **Server-Sent Events (`text/event-stream`)**:

```text
data: {"id":"chatcmpl-9x...","choices":[{"index":0,"delta":{"role":"assistant","content":""}}]}

data: {"id":"chatcmpl-9x...","choices":[{"index":0,"delta":{"content":"Hello"}}]}

data: {"id":"chatcmpl-9x...","choices":[{"index":0,"delta":{"content":" world!"}}]}

data: {"id":"chatcmpl-9x...","choices":[],"usage":{"prompt_tokens":14,"completion_tokens":3,"total_tokens":17}}

data: [DONE]
```

Notice the penultimate chunk! By default, OpenAI omits `usage` during streaming. Passing `stream_options={"include_usage": True}` instructs the server to emit a final usage-only chunk (`choices=[]`) right before `[DONE]`.

#### C. Timeouts & Exception Hierarchy

Never leave default infinite or overly loose timeouts in production. The `openai` SDK uses `httpx` underneath, supporting fine-grained timeouts:

```python
import httpx
from openai import OpenAI

client = OpenAI(
    timeout=httpx.Timeout(
        connect=5.0,   # TCP + TLS handshake budget
        read=30.0,     # Max gap between two SSE bytes/chunks
        write=10.0,    # Sending large prompt payload
        pool=5.0,      # Waiting for free connection in pool
    ),
    max_retries=2,     # Built-in SDK retries for 408, 409, 429, >=500
)
```

Key SDK exception hierarchy (`openai`):
- `APIConnectionError` -> network DNS/TLS failure (retryable)
  - `APITimeoutError` -> `connect` or `read` timeout exceeded (retryable)
- `APIStatusError` -> HTTP 4xx/5xx returned:
  - `AuthenticationError` (`401`) -> bad/revoked key (**do NOT retry**)
  - `PermissionDeniedError` (`403`) -> geo/org/project restriction (**do NOT retry**)
  - `BadRequestError` (`400`) -> invalid JSON, unsupported param, context overflow (**do NOT retry**)
  - `RateLimitError` (`429`) -> RPM/TPM hit or `insufficient_quota` (retry *only* if transient rate limit, not hard `insufficient_quota`!)
  - `InternalServerError` (`500`/`502`/`503`) -> upstream overload (retryable)

### Very Advanced / Production Internals: Exponential Backoff with Full Jitter, Connection Pooling, & Cost Math

#### A. Why "Full Jitter" Beats Naive Exponential Backoff

If 500 workers hit a `429` at $t = 0$ and all sleep for deterministic $2^k$ seconds ($1\text{s}, 2\text{s}, 4\text{s}$), they wake up at the exact same millisecond—creating a **Thundering Herd** that immediately re-trips the rate limiter.

In **Exponential Backoff with Full Jitter** (AWS Architecture Blog optimal strategy), the sleep duration at attempt $n \in \{0, 1, \dots\}$ is:

$$t_{\text{sleep}}(n) \sim \text{Uniform}\Big(0,\; \min(T_{\max},\; T_{\text{base}} \cdot 2^n)\Big)$$

If the server provides a `Retry-After` HTTP header, honor $\max(t_{\text{retry-after}}, t_{\text{sleep}})$.

```mermaid
stateDiagram-v2
    [*] --> SendRequest
    SendRequest --> Success: "HTTP 200 OK"
    SendRequest --> CheckRetryable: "429 / 5xx / Timeout"
    SendRequest --> FailFast: "400 / 401 / 403 / insufficient_quota"
    CheckRetryable --> BackoffJitter: "attempt < max_retries"
    CheckRetryable --> FallbackOrRaise: "attempt >= max_retries"
    BackoffJitter --> SendRequest: "sleep Uniform(0, min(T_max, base * 2^n))"
    Success --> [*]
    FailFast --> [*]
    FallbackOrRaise --> [*]
```

#### B. `httpx` Connection Pooling & Async Lifecycle

Creating a new `OpenAI()` or `AsyncOpenAI()` inside every FastAPI request handler forces a fresh **TCP 3-way handshake + TLS 1.3 handshake** per call (+80–150 ms overhead) and leaks file descriptors (`Too many open files`).
Instead:
- Instantiate **one singleton** `AsyncOpenAI` client at app startup with `http_client=httpx.AsyncClient(limits=httpx.Limits(max_connections=200, max_keepalive_connections=50))`.
- Close it cleanly on shutdown (`await client.close()`).

#### C. Precision Token & Cost Accounting (Including Cached & Reasoning Tokens)

Modern OpenAI responses break down usage into sub-buckets with very different pricing:

$$\text{Cost} = \frac{N_{\text{uncached\_in}} \cdot P_{\text{in}} + N_{\text{cached\_in}} \cdot P_{\text{cached}} + (N_{\text{out\_visible}} + N_{\text{reasoning}}) \cdot P_{\text{out}}}{10^6}$$

Where:
- $N_{\text{cached\_in}} = \text{usage.prompt\_tokens\_details.cached\_tokens}$ (prompts $\ge 1024$ tokens with identical prefixes get automatic ~50%–75% discount!).
- $N_{\text{uncached\_in}} = N_{\text{prompt}} - N_{\text{cached\_in}}$.
- $N_{\text{reasoning}} = \text{usage.completion\_tokens\_details.reasoning\_tokens}$ (billed at output rate even though hidden inside reasoning models like `o3-mini` / `o4-mini`).

**Latency Metrics to Log in Production:**
- **TTFT (Time To First Token):** `t_first_chunk - t_request_start` (drives perceived UI responsiveness; target `< 600ms`).
- **TPOT (Time Per Output Token):** `(t_last_chunk - t_first_chunk) / max(completion_tokens - 1, 1)` (drives streaming speed; inverse is tokens/sec).

---

## 3. Creating and Setting Up Google Gemini Account

### Beginner Intuition: Two Doors to the Same Brain

Google offers Gemini models through two different doors:
1. **Google AI Studio (`aistudio.google.com`):** Built for rapid prototyping, solo developers, and startups. You sign in with a Google account, click **Get API Key**, and receive an `AIza...` key in 10 seconds—no enterprise cloud setup needed.
2. **Vertex AI (Google Cloud Platform):** Built for enterprises requiring VPC Service Controls, IAM service accounts, CMEK encryption keys, data residency guarantees (e.g., `europe-west4`), and HIPAA/SOC2 compliance.

### Intermediate Mechanics: AI Studio vs. Vertex AI, Tiers, & Safety Settings

```mermaid
flowchart LR
    DEV["Developer / App"] --> CHOICE{"Deployment Need?"}
    CHOICE -->|"Fast setup, API key,\nOpenAI-compat URL"| AISTUDIO["Google AI Studio\n(generativelanguage.googleapis.com)\nAuth: GEMINI_API_KEY (AIza...)"]
    CHOICE -->|"Enterprise IAM, VPC,\nData Residency, SLA"| VERTEX["GCP Vertex AI\n({region}-aiplatform.googleapis.com)\nAuth: OAuth2 / Service Account"]
    AISTUDIO --> FREE["Free Tier\nLow RPM/TPM\nPrompts MAY be used to improve models"]
    AISTUDIO --> PAYG["Pay-As-You-Go (Cloud Billing)\nHigher RPM/TPM\nPrompts NOT used to train models"]
```

#### A. Free Tier vs. Pay-As-You-Go Privacy & Limits

| Dimension | AI Studio — Free Tier | AI Studio — Pay-As-You-Go | Vertex AI (GCP) |
|---|---|---|---|
| **Cost** | `$0` (strict RPM/TPM/RPD caps) | Per-token billing (context caching supported) | Per-token billing + provisioned throughput option |
| **Data Privacy** | **Google reviewers/models may train on inputs/outputs!** Never send PII/secrets | Prompts & outputs are **not** used to improve Google products | Enterprise zero-training guarantee + regional storage |
| **Authentication** | `GEMINI_API_KEY` (`AIza...`) | `GEMINI_API_KEY` linked to Cloud Billing project | GCP IAM `gcloud` / Workload Identity / Service Account |

> [!CAUTION]
> **Never send proprietary customer data, credentials, or PII through the Gemini Free Tier.** Under Google's Free Tier Terms of Service, prompts and responses can be reviewed and used to improve Google models. Linking a Cloud Billing account immediately upgrades the project to Pay-As-You-Go data privacy protections.

#### B. Safety Settings & Content Filtering

Gemini enforces configurable content moderation across four core harm categories (`HARM_CATEGORY_HARASSMENT`, `HARM_CATEGORY_HATE_SPEECH`, `HARM_CATEGORY_SEXUALLY_EXPLICIT`, `HARM_CATEGORY_DANGEROUS_CONTENT`) plus civic integrity.
Thresholds range from `BLOCK_LOW_AND_ABOVE` (strictest) to `BLOCK_MEDIUM_AND_ABOVE` (default), `BLOCK_ONLY_HIGH`, and `BLOCK_NONE` (requires allowlisting for some categories; CSAM/self-harm core safety remains non-bypassable).

When a response is blocked, Gemini returns a `finish_reason="content_filter"` (in OpenAI-compat mode) or empty candidates with `safetyRatings` metadata.

#### C. API Key Scoping in Google Cloud Console

An unrestricted `AIza...` key can call *any* enabled Google API in your GCP project (Maps, Translate, Cloud Storage if enabled!). Always lock down keys in **Google Cloud Console → APIs & Services → Credentials**:
1. **API Restrictions:** Restrict key **strictly** to `Generative Language API`.
2. **Application Restrictions:**
   - Backend servers: restrict by **IP addresses** (NAT gateway / egress IPs).
   - Never embed `GEMINI_API_KEY` directly in client-side browser or mobile code—proxy through your own FastAPI backend.

### Very Advanced / Production Internals: Context Caching, Thinking Budgets, & Multi-Region Quotas

- **Implicit & Explicit Context Caching:** Like OpenAI prompt caching, Gemini 2.5 supports massive `1M+` token context windows and offers explicit `CachedContent` objects (great for huge codebases or legal corpora) plus automatic implicit caching discounts.
- **Thinking Tokens (`gemini-2.5-flash` / `gemini-2.5-pro`):** Gemini 2.5 models are native **hybrid reasoning models** that allocate internal thinking tokens before emitting the final answer. In production latency-sensitive routes, set `reasoning_effort="low"` or `"none"` (where supported) to prevent a simple classification call from spending 2,000 thinking tokens!
- **Quota Exhaustion (`429 RESOURCE_EXHAUSTED`):** On Vertex AI, high-scale systems use **Dynamic Shared Quota (DSQ)** or multi-region routing (`us-central1` -> `us-east4` -> `europe-west1`) to bypass single-region TPU/GPU saturation.

---

## 4. Using Google Gemini with OpenAI-Compatible APIs

### Beginner Intuition: One Universal Adapter

Imagine buying a universal power adapter so the same laptop charger works in both the US and Europe. Google provides an **OpenAI-Compatible REST endpoint** for Gemini:

```text
https://generativelanguage.googleapis.com/v1beta/openai/
```

That means you can use the exact same `openai` Python SDK—just swap `api_key` and `base_url`:

```python
import os
from openai import OpenAI

gemini_client = OpenAI(
    api_key=os.environ["GEMINI_API_KEY"],
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

resp = gemini_client.chat.completions.create(
    model="gemini-2.5-flash",
    messages=[{"role": "user", "content": "Hello from the OpenAI SDK!"}],
)
```

### Intermediate Mechanics: Model Mapping & Multi-Provider Abstraction

#### A. Logical Tier Mapping

Never hardcode vendor model strings (`"gpt-4o-mini"`, `"gemini-2.5-flash"`) inside business logic. Map **logical capability tiers** to provider-specific models:

| Logical Tier | Use Case | OpenAI Model | Gemini Model (OpenAI-Compat) |
|---|---|---|---|
| **`fast`** | Classification, extraction, quick chat, routing | `gpt-4o-mini` / `gpt-4.1-mini` | `gemini-2.5-flash` |
| **`flagship`** | Complex coding, synthesis, nuanced writing | `gpt-4.1` / `gpt-4o` | `gemini-2.5-pro` |
| **`reasoning`** | Multi-step math, architecture, hard debugging | `o3-mini` / `o4-mini` | `gemini-2.5-pro` (with `reasoning_effort`) |

#### B. Multi-Provider Routing Architecture

```mermaid
flowchart TD
    REQ["Unified Request\n(tier='fast', messages, tools, schema)"] --> ADAPTER["Provider Compatibility Adapter\n- Normalize 'developer' -> 'system'\n- Translate reasoning_effort / extra_body"]
    ADAPTER --> CB{"Primary Circuit\nBreaker State?"}
    CB -->|"CLOSED (Healthy)"| PRIMARY["Primary: OpenAI Client\nmax_retries=2, timeout=20s"]
    PRIMARY -->|"200 OK"| LOG["Log Cost, TTFT, Tokens"]
    PRIMARY -->|"Exhausted 429 / 5xx / Timeout"| TRIP["Record Failure\n(Trip Circuit if > threshold)"]
    TRIP --> FALLBACK["Fallback: Gemini OpenAI-Compat\nbase_url=.../v1beta/openai/"]
    CB -->|"OPEN (Degraded)"| FALLBACK
    FALLBACK -->|"200 OK"| LOG
    FALLBACK -->|"Failed"| ERR["Raise UnifiedProviderError"]
```

### Very Advanced / Production Internals: Compatibility Caveats & Subtle Edge Cases

Although Google's OpenAI-compatible layer covers ~90% of Chat Completions workloads, production engineers **must** guard against seven real-world compatibility caveats:

1. **`developer` Role vs. `system` Role:**
   OpenAI's newer reasoning models (`o1`, `o3`, `gpt-4.1`) prefer `"role": "developer"`. Gemini's OpenAI-compat endpoint expects `"role": "system"` (and may reject or misclassify `"developer"`). **Fix:** Your adapter layer should normalize `"developer"` -> `"system"` when routing to Gemini.
2. **`reasoning_effort` Mapping & Extra Body:**
   Gemini 2.5 supports `reasoning_effort` (`"low"`, `"medium"`, `"high"`, `"none"` on Flash) via the OpenAI-compat endpoint, which maps internally to Gemini's `thinking_budget`. However, Gemini-specific features like custom safety settings or `cached_content` must be passed inside `extra_body={"google": {...}}` rather than top-level kwargs—otherwise the OpenAI SDK's Pydantic validator or strict parameters may strip or reject unknown fields.
3. **Structured Outputs (`response_format` JSON Schema) Edge Cases:**
   - OpenAI requires `"additionalProperties": false` on every object and all properties listed in `"required"` when `strict=True`.
   - Gemini's OpenAI-compat endpoint supports `response_format={"type": "json_schema", "json_schema": ...}` and `{"type": "json_object"}`, **but** rejects certain complex JSON Schema keywords (e.g., `anyOf` combined with certain constraints, `$ref` recursion, or unsupported `format` validators). Always test your exact Pydantic `.model_json_schema()` against *both* providers in CI!
4. **Function / Tool Calling Differences:**
   - OpenAI allows `parallel_tool_calls=False` and `tool_choice="required"`.
   - When returning tool results, Gemini strictly requires every `tool` message to follow an `assistant` message with matching `tool_calls` IDs and non-empty string arguments/content. Also, `strict: true` inside tool definitions is an OpenAI-specific extension that may be ignored or rejected if passed verbatim to other endpoints.
5. **Streaming Usage Tokens:**
   Both OpenAI and Gemini OpenAI-compat support `stream_options={"include_usage": True}`, but always guard against `chunk.usage is None` on intermediate chunks and handle providers that omit `prompt_tokens_details` or `completion_tokens_details`.
6. **Unsupported OpenAI Endpoints on Gemini Compat:**
   Gemini's `/v1beta/openai/` supports `/chat/completions`, `/embeddings`, and `/models`. It does **not** implement OpenAI's `/responses`, `/assistants`, `/batches` (Gemini uses its own Batch API), or `/audio/speech` identically.
7. **`seed` & `logprobs` Parity:**
   `seed` determinism and `top_logprobs` behave differently or are unsupported across Gemini models via the OpenAI-compat layer; do not rely on `system_fingerprint` cross-provider.

> [!TIP]
> **Golden Rule of Multi-Provider Systems:** Keep your canonical internal message format strict and minimal (`system`, `user`, `assistant`, `tool`), strip vendor-specific flags (`store`, `parallel_tool_calls`, `strict`) in a thin per-provider adapter, and run an automated compatibility smoke test on every schema change.

---

## 5. Runnable Code Labs

Two production-structured Python scripts accompany this module:

1. [`code/openai_quickstart.py`](code/openai_quickstart.py):
   - Safe `.env` configuration & validation
   - Explicit `httpx.Timeout` & exponential backoff with full jitter
   - Sync Chat Completions, Streaming SSE with TTFT/TPOT telemetry, Responses API example, and token cost accounting (including cached & reasoning tokens)
   - Built-in `--dry-run` self-test mode so you can verify everything offline even before adding an API key
2. [`code/gemini_openai_compat.py`](code/gemini_openai_compat.py):
   - Unified `UnifiedLLMClient` switching seamlessly between OpenAI and Gemini (`https://generativelanguage.googleapis.com/v1beta/openai/`)
   - Provider compatibility normalizer (`developer` -> `system`, tool `strict` stripping, `reasoning_effort` handling)
   - `ResilientLLMRouter` with circuit-breaker + automatic OpenAI <-> Gemini failover
   - Built-in `--test` suite verifying compatibility translation and failover logic offline

```bash
# Run offline tests / dry-run first (no API key needed)
python3 modules/02_openai_and_gemini_apis/code/openai_quickstart.py --dry-run
python3 modules/02_openai_and_gemini_apis/code/gemini_openai_compat.py --test

# Run live (after setting OPENAI_API_KEY and/or GEMINI_API_KEY in .env)
python3 modules/02_openai_and_gemini_apis/code/openai_quickstart.py
python3 modules/02_openai_and_gemini_apis/code/gemini_openai_compat.py --provider gemini --tier fast
```
