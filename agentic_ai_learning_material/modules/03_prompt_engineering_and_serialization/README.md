# Module 03: Prompt Engineering, Reasoning & Token-Level Serialization

Welcome to **Module 03**. Once you can invoke OpenAI and Gemini reliably (Module 02), the next bottleneck is **behavioral reliability**: how do you steer a probabilistic next-token predictor into producing deterministic schemas, multi-step reasoning, and safe multi-turn conversations—without brittle prompt hacks?

This module bridges **high-level prompt engineering** (instruction hierarchy, shot selection, CoT, Auto-CoT, systematic prompt debugging) with **low-level token serialization** (how your Python `messages=[...]` list is actually flattened into raw control tokens like ChatML, Alpaca, and LLaMA-2 `[INST]` before entering the Transformer).

```mermaid
flowchart LR
    subgraph P1["1. Fundamentals & Shots"]
        F1["Instruction Hierarchy\n(system / developer / user)"]
        F2["Zero / One / Few-Shot\n& In-Context Learning"]
        F3["Structured Outputs\n& Constrained Decoding"]
        F4["Prompt Diagnostics\n& Eval Loop"]
        F1 --> F2 --> F3 --> F4
    end

    subgraph P2["2. Reasoning & Personas"]
        R1["Chain-of-Thought (CoT)\n& Self-Consistency"]
        R2["Auto-CoT\n(Clustering + Sampling)"]
        R3["Persona Framing\n& Calibration Pitfalls"]
        R1 --> R2 --> R3
    end

    subgraph P3["3. Wire Serialization"]
        S1["Base vs Instruct\n& Control Tokens"]
        S2["Alpaca Format"]
        S3["ChatML (<|im_start|>)"]
        S4["LLaMA-2 [INST]\n& LLaMA-3 Headers"]
        S1 --> S2 --> S3 --> S4
    end

    P1 --> P2 --> P3 --> LABS["Runnable Python Labs\nprompt_lab.py & serialization_templates.py"]
```

---

## Module Contents

| File | Topics Covered | Depth |
|---|---|---|
| [`01_prompting_fundamentals_and_shots.md`](01_prompting_fundamentals_and_shots.md) | Instruction hierarchy (`system`/`developer`/`user`), Zero/One/Few-Shot, Deterministic inference (`temperature=0`, `seed`), In-Context Learning theory & biases, Structured Outputs vs native `response_format`, Systematic Prompt Debugging | Beginner → Production Internals |
| [`02_advanced_reasoning_and_personas.md`](02_advanced_reasoning_and_personas.md) | Chain-of-Thought (Zero-Shot, Few-Shot, Self-Consistency, $TC^0$ compute expansion), Auto-CoT (Zhang et al. clustering + rationale filtering), Persona-Based Prompting & empirical calibration pitfalls | Beginner → Research & Production |
| [`03_prompt_serialization_formats.md`](03_prompt_serialization_formats.md) | Base vs Instruct token mechanics, Special control tokens & injection attacks, Alpaca SFT template, ChatML schema, LLaMA-2 `[INST]` vs LLaMA-3 header format | Beginner → Tokenizer Internals |
| [`code/prompt_lab.py`](code/prompt_lab.py) | Prompt Linter/Diagnostics, Shot Builders, Majority-Vote Self-Consistency, Pure-Python Auto-CoT k-means Clusterer + Unit Tests | Pure-Python Runnable Lab |
| [`code/serialization_templates.py`](code/serialization_templates.py) | Exact Alpaca, ChatML, LLaMA-2 `[INST]`, and LLaMA-3 Serializers + Injection Sanitizer + Token Boundary Visualizer + Unit Tests | Pure-Python Runnable Lab |

---

## Quick Start (Zero API Keys Required)

Both Python labs run 100% offline using pure Python standard library primitives:

```bash
# 1. Run Prompt Engineering Diagnostics, Few-Shot, Self-Consistency & Auto-CoT Lab
python3 modules/03_prompt_engineering_and_serialization/code/prompt_lab.py

# 2. Run Prompt Serialization (Alpaca, ChatML, LLaMA-2 [INST], Injection Sanitizer) Lab
python3 modules/03_prompt_engineering_and_serialization/code/serialization_templates.py
```

> [!TIP]
> **Key Mental Model for Module 03:** An LLM does **not** see Python dictionaries, JSON roles, or "personas" as separate OS processes. Everything—system instructions, few-shot examples, tool outputs, and user attacks—is concatenated into **one flat 1D array of integer token IDs** processed by the exact same causal self-attention layers. Mastering Module 03 means mastering how layout, token boundaries, and intermediate scratchpad tokens shape those attention weights.
