# Beyond a Doc Reader: What Agentic AI Can Do (Examples + Logic)

Your current project is a **1-pass RAG Document Reader** (`question_analyzer -> document_retriever -> answer_generator`). It reads your PDFs/TXTs and replies—it does **not** take actions, run code, or retry in a loop.

**True Agentic AI** adds **4 superpowers**:
1. **Goal-Driven Planning** (breaks a big goal into steps)
2. **Tool Calling** (APIs, databases, terminal, web search, browser, email)
3. **Verification & Self-Correction Loop** (*"Did it actually work? If not, try another way!"*)
4. **Human-in-the-Loop Safety Gates** (asks permission before risky actions like money/delete)

![Beyond a Doc Reader: Agentic AI Examples and Logic](images/agentic_ai_examples_visual.png)

---

## The Core Logic Behind Every Agentic AI (The ReAct Loop)

Almost every real-world agent runs this exact `while` loop under the hood:

```mermaid
flowchart TD
    Goal["User gives Goal\n(e.g. 'Fix failing login test')"] --> Plan["1. THINK / PLAN\nDecide next tool call"]
    Plan --> Act["2. ACT (Call Tool)\ne.g. read_file, run_pytest, refund_api"]
    Act --> Observe["3. OBSERVE\nRead tool output / error"]
    Observe --> Check{"4. GOAL ACHIEVED?\n(or max_steps hit)"}
    Check -- "No / Error" --> Plan
    Check -- "Yes" --> Done["Return Verified Result"]
```

---

## 4 Real-World Examples (How the Logic Actually Works)

### 1. Autonomous Coding & Bug-Fix Agent
- **Tools**: `read_file()`, `edit_file()`, `run_pytest()`
- **Logic**:
  1. Runs `pytest` -> sees `AssertionError` in `test_auth.py`.
  2. Reads `auth.py` -> spots wrong token expiry check.
  3. Edits `auth.py` -> re-runs `pytest`.
  4. **Self-correction**: If tests still fail, reads the *new* error and loops again until `exit_code == 0`.

### 2. E-Commerce Refund & Support Agent (Action + Policy + Safety)
- **Tools**: `get_order()`, `check_policy_rag()`, `stripe_refund()`, `send_email()`
- **Logic**:
  1. Fetches order from SQL DB (`delivered_days_ago = 12`, `amount = $650`).
  2. Queries Policy RAG (just like your current project!) -> sees `"30-day return window"` and `"Manager approval required above \$500"`.
  3. **Conditional Branch**: Because \$650 > \$500, it pauses and asks a human manager to click **Approve** before calling `stripe_refund()`.

### 3. Multi-Agent Research & Data Analyst Team
- **Tools**: `web_search()`, `python_exec()`, `chart_generator()`
- **Logic**:
  - **Planner Agent** splits *"Compare top 3 EV makers in 2026"* into 3 sub-tasks.
  - **3 Researcher Sub-agents** run in parallel to gather pricing, range, and sales data.
  - **Analyst Agent** writes & executes Python code to calculate ratios and render a PNG chart.
  - **Critic Agent** verifies numbers match sources before generating the final report.

### 4. 24/7 DevOps Incident Auto-Healer
- **Tools**: `read_logs()`, `kubectl_restart()`, `http_health_check()`, `slack_notify()`
- **Logic**:
  1. Triggered automatically by a server alert (`500 errors spike`).
  2. Inspects container logs -> sees `OutOfMemoryError`.
  3. Restarts the pod (or rolls back the last bad deploy) -> polls `/health` until `200 OK` -> sends a root-cause summary to Slack.

---

## How Your Current Project Could Become Fully "Agentic"

Right now in [workflow.py](../app/agents/workflow.py#L135-L150), your graph ends right after `answer_generator`. To turn it into a full agentic system, you would:
1. Give the LLM **Tools** (e.g., `search_docs`, `web_search`, `calculate_python`, `draft_email`).
2. Add a **Verification Edge**: If `search_docs` returns weak/empty matches, loop back to `question_analyzer` to reformulate the search query (or fall back to `web_search`) instead of giving up on the first try!
