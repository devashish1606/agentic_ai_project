# Project: Voice-Based AI Cursor IDE Clone

A complete **Chained Conversational Voice Agent** (`Audio/VAD -> STT -> Streaming LLM Code Planner -> Sentence Boundary Chunker -> Streaming TTS -> JitterBuffer -> Atomic Code Patch`) designed for hands-free, voice-driven software engineering.

---

## Architecture Overview

```mermaid
flowchart LR
    U["Developer Voice / WAV"] --> STT["stt.py (PCM16 + Energy VAD + OpenAI STT)"]
    STT --> WS["workspace_tools.py (Sandboxed Context & Search)"]
    WS --> LLM["llm_coder.py (Streaming Planner + Sentence Chunker)"]
    LLM -->|"Early Speakable Clauses"| Q["Sentence Queue"]
    Q --> TTS["tts.py (Streaming 24kHz PCM16 + JitterBuffer)"]
    LLM -->|"Structured [PLAN_JSON]"| DIFF["workspace_tools.py (Unified Diff + Atomic Apply)"]
    B["Barge-In Event"] -.->|"Cancel & Flush"| LLM
    B -.->|"Flush Frames"| TTS
```

### Files

| File | Responsibility |
| :--- | :--- |
| `stt.py` | Canonical 16kHz PCM16 audio specs, RIFF/WAV framing, RMS dBFS energy VAD simulation, OpenAI `audio.transcriptions` (`gpt-4o-transcribe`) & offline mock STT |
| `workspace_tools.py` | Path-jailed `WorkspaceSandbox` (prevents `../` traversal), fuzzy spoken filename resolution, code search, unified diff preview, atomic `os.replace` writes, and single-step rollback |
| `llm_coder.py` | Voice-optimized `[SPEAK]`-first prompt, `StreamingSentenceChunker` (protects `calculator.py`, `v1.2`, `3.14`, `e.g.`), and streaming OpenAI/mock `VoiceCodePlanner` |
| `tts.py` | `TextToSpeechEngine` (`gpt-4o-mini-tts` streaming PCM16 24kHz + mock streaming) and `JitterBuffer` with prebuffering, underrun tracking, and instant barge-in `flush()` |
| `main.py` | `VoiceCursorIDE` orchestrator, concurrency queue between LLM & TTS, latency waterfall profiler, `--test`, `--demo`, `--mock`, and `--live` CLI |

---

## Quick Start (Zero API Keys Required)

### 1. Run Pure-Python Self-Tests

```bash
python3 main.py --test
```

Verifies:
- Sandbox path-traversal blocking (`../../etc/passwd`)
- Atomic file edits, ambiguity rejection, and rollback
- PCM16 16kHz byte/duration math & RIFF/WAV wrapping
- `StreamingSentenceChunker` abbreviation/filename/decimal boundary safety
- `JitterBuffer` prebuffering and barge-in flush
- End-to-end mock Voice Cursor turn & mid-stream barge-in cancellation

### 2. Run the 4-Turn Scripted Demo (Includes Barge-In & Rollback)

```bash
python3 main.py --demo
```

Demonstrates:
1. Adding zero-division protection to `calculator.py`
2. Searching where `divide` is defined
3. Triggering a **barge-in** mid-sentence while adding a health route to `routes.py` (verifies TTS flushes and the edit is aborted safely)
4. Rolling back the previous edit via spoken `"Undo my last edit"`

### 3. Run Interactive `--mock` Mode

```bash
python3 main.py --mock
```

Type simulated spoken utterances (e.g., `"Add zero division guard to calculator dot py"`, `"Add a health check endpoint"`, `"Search for divide"`, `"Undo last edit"`) and inspect the live unified diff before confirming `[y/N]`.

---

## Live OpenAI Audio API Mode (`--live`)

### 1. Install Dependencies & Configure Environment

```bash
pip install -r requirements.txt
cp .env.example .env
# Edit .env with your real OPENAI_API_KEY
export $(grep -v '^#' .env | xargs)
```

### 2. Run with a Recorded `.wav` Command (or `--text` fallback)

```bash
# Full live pipeline: OpenAI STT -> Streaming GPT -> Streaming TTS (.wav saved in output_audio/)
python3 main.py --live --audio path/to/command.wav

# Text command -> Live Streaming GPT + Live OpenAI gpt-4o-mini-tts audio output
python3 main.py --live --text "Add a zero division guard to divide in calculator.py"
```
