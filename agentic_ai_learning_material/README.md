# 🧠 Agentic AI, LLMs, RAG, LangGraph, MCP, Git, Docker & AWS ECS — Complete Visual & Production Mastery Curriculum

Welcome to a **complete, beginner-to-advanced engineering curriculum** covering the entire modern AI Engineering & DevOps stack — from mathematical foundations of Transformers and building custom BPE tokenizers from scratch, to production multi-agent systems with LangGraph, Hybrid/Graph Memory, Voice AI, MCP, Docker internals, and AWS ECS deployment.

Every single module is written with:
- **Visual Mental Models** (Mermaid architecture diagrams, sequence flows, state graphs, and memory layouts)
- **Zero-to-Hero Depth** (Beginner intuition → Intermediate mechanics → Advanced production internals, math, and edge cases)
- **Runnable Code & Real Projects** (No toy pseudocode — real Python, FastAPI, LangGraph, Docker Compose, Node.js, Cypher, and AWS CLI/ECS configs)
- **Interactive Visual Explorer**: Open [`GUIDE_INTERACTIVE.html`](GUIDE_INTERACTIVE.html) in your browser for an interactive dependency map, topic checklist, and visual simulators (Tokenization, Attention, RAG Pipeline, Agent Loop).

---

## 🗺️ Master Learning Path

```mermaid
flowchart TB
    subgraph P1["Phase 1: LLM Foundations & Prompt Engineering"]
        M01["01. LLM & Transformer Internals"]
        M02["02. OpenAI & Gemini APIs"]
        M03["03. Prompting & Serialization"]
        M04["04. Local LLMs: Ollama, OpenWebUI & FastAPI"]
        M05["05. Hugging Face & Open Weights"]
        M01 --> M02 --> M03 --> M04 --> M05
    end

    subgraph P2["Phase 2: Agents, RAG & Distributed Async Systems"]
        M06["06. Agentic AI & CLI Coding Agent"]
        M07["07. RAG & LangChain Mastery"]
        M08["08. Async Queues (RQ/Valkey) & Multimodal"]
        M06 --> M07 --> M08
    end

    subgraph P3["Phase 3: Stateful Orchestration, Memory & Protocols"]
        M09["09. LangGraph & MongoDB Checkpointing"]
        M10["10. Agent Memory Layer & Mem0"]
        M11["11. Graph Memory (Neo4j, Kuzu, Cypher)"]
        M12["12. Conversational & Voice Agents (S2S/Chained)"]
        M13["13. Model Context Protocol (MCP)"]
        M14["14. OpenAI Agents SDK"]
        M09 --> M10 --> M11 --> M12 --> M13 --> M14
    end

    subgraph P4["Phase 4: Engineering Infrastructure & Cloud Production"]
        M15["15. Git & GitHub Internals"]
        M16["16. Docker, Compose & AWS ECS"]
        M15 --> M16
    end

    P1 --> P2 --> P3 --> CAP["🏆 Capstone: Enterprise Agentic AI Platform"]
    P4 --> CAP
```

---

## 📚 Complete Curriculum Index (100% Topic Coverage)

| Module | Directory | Topics Covered | Real Project / Code |
|---|---|---|---|
| **01** | [01_llm_foundations_and_transformers](modules/01_llm_foundations_and_transformers/) | Understanding LLMs, GPT Architecture, How LLMs Work Under the Hood, Tokenization Fundamentals, Custom Tokenizer in Python, Transformer Paper (Attention), Vector Embeddings, Positional Encodings, Multi-Head Attention | Custom BPE Tokenizer + Attention/RoPE from scratch |
| **02** | [02_openai_and_gemini_apis](modules/02_openai_and_gemini_apis/) | OpenAI Account Config, OpenAI Python APIs, Google Gemini Account Setup, Gemini with OpenAI-Compatible APIs | Unified Dual-Provider Client & Streaming |
| **03** | [03_prompt_engineering_and_serialization](modules/03_prompt_engineering_and_serialization/) | Prompt Fundamentals, Zero/One/Few-Shot, Deterministic Inference, Contextual Generalization, Structured Outputs, Diagnosing Failing Prompts, Chain-of-Thought (CoT), Auto-CoT, Persona-Based Prompting, Serialization Styles, Alpaca, ChatML, LLaMA-2 `[INST]` | Prompt Diagnostics & Serialization Lab |
| **04** | [04_local_llms_ollama_openwebui_fastapi](modules/04_local_llms_ollama_openwebui_fastapi/) | Ollama Runtime Engine, Dockerized LLM Setup, Running Ollama with Docker, OpenWebUI + Ollama, FastAPI Setup, Integrating Ollama with FastAPI | Private Local AI Gateway (Docker + OpenWebUI + FastAPI) |
| **05** | [05_hugging_face_deployment](modules/05_hugging_face_deployment/) | HF Deployment Intro, Securing HF Account, Accessing Gated Models (Google Gemma), HF CLI Tools, Model Downloading & Execution | Gemma Instruct Runner & Quantization Benchmark |
| **06** | [06_agentic_ai_fundamentals](modules/06_agentic_ai_fundamentals/) | Agentic AI Intro, What Are AI Agents, Coding Your First AI Agent, Pydantic Structured Outputs, Building a CLI Coding Agent (Claude Code Clone), Should a Product Use an Agent? | **Real Project:** CLI Coding Agent from Scratch |
| **07** | [07_rag_and_langchain](modules/07_rag_and_langchain/) | RAG Overview, Core Problem in RAG, Naive Retrieval, Indexing Workflow, Retrieval Mechanism in Depth, Local Vector DB (Docker Compose), LangChain Setup, PDF Loaders, Chunking & Splitting, Vector Store Retrievers, RAG Execution, Company Knowledge System Design | **Real Project:** Enterprise Company Knowledge RAG |
| **08** | [08_async_rag_queues_and_multimodal](modules/08_async_rag_queues_and_multimodal/) | Sync vs Async RAG, Queues System Design, Python RQ, Redis & Valkey with Docker, Worker Orchestration, FastAPI Chat Queue Endpoints, Async Enqueueing, Polling & Dequeuing, Scaling Worker Nodes, Multimodal Agents, Sending Images to LLMs | **Real Project:** Distributed Async Multimodal Q&A API |
| **09** | [09_langgraph_and_checkpointing](modules/09_langgraph_and_checkpointing/) | Why LangGraph, Core Concepts (Nodes & Edges), Setup, Defining State, Defining Nodes & Functions, Connecting Nodes, Testing & Debugging, Integrating LLMs, Conditional Edges & Routing, Multi-Step Workflow Design, Checkpointing & Persistence, MongoDB Docker Setup, MongoDB Checkpointer in LangGraph | **Real Project:** Persistent Stateful Support Agent Graph |
| **10** | [10_agent_memory_layer](modules/10_agent_memory_layer/) | Memory Layer Intro, What is Memory in AI, Memory Architectures, Short-Term Memory, Long-Term Memory, Factual, Episodic, Semantic Memory, Mem0 Setup & Config, Vector DB Docker for Memory, Using Vector DBs for Memory, Choosing the Right Memory Architecture | Mem0 + Qdrant Hybrid Agent Memory System |
| **11** | [11_graph_memory_neo4j_kuzu](modules/11_graph_memory_neo4j_kuzu/) | Graph Memory Intro, What is a Graph, Why Graph Memory is Needed, Neo4j vs Kuzu, Neo4j Cloud Setup, Cypher Query Basics, Adding Graph DB Support to Memory Agent, Testing Graph Memory | Local Kuzu & Neo4j Cloud Graph Memory Agent |
| **12** | [12_conversational_and_voice_agents](modules/12_conversational_and_voice_agents/) | Conversational AI Intro, Understanding Conversational AI, S2S vs Chained Voice Agents, Speech-to-Speech Agents, Chained Pattern, STT Setup, OpenAI Completions for Chained Agent, TTS Setup, Voice-Based AI Cursor IDE Clone, Production Voice AI Design | **Real Project:** Voice-Based AI Cursor IDE Clone |
| **13** | [13_model_context_protocol_mcp](modules/13_model_context_protocol_mcp/) | MCP Intro, Understanding MCP, Exploring MCP Architecture (Hosts, Clients, Servers, Transports, JSON-RPC) | **Real Project:** Custom MCP Server & Client |
| **14** | [14_openai_agents_sdk](modules/14_openai_agents_sdk/) | OpenAI Agents SDK Intro, Hello World Agent, Hosted Tools, Function Tools, Agent As a Tool | Multi-Agent Orchestrator & Tool Suite |
| **15** | [15_git_and_github_mastery](modules/15_git_and_github_mastery/) | Intro to Git, `git init` & `.git` Internals, Commits & Logs, Internal Working & Configs, Merge & Conflicts, Diff & Stashing, Rebase Deep Dive, Pushing to GitHub, Pull Requests & Open Source | Python `.git/objects` Inspector Tool |
| **16** | [16_docker_and_aws_ecs_production](modules/16_docker_and_aws_ecs_production/) | Docker & Containerization, Real-World Problems, Docker vs VMs, Installing Docker, Containers vs Images, CLI & Practical Examples, Image CLI, Container Debugging, Node.js Dockerfile, Speed & Performance Optimization, Port Mapping & Auto `-P`, Publishing Images, Multi-Stage Production Builds, Security Best Practices, Bridge & Custom Networks, Other Network Modes, Host Bind Mounts & Named Volumes, Docker Compose (Networking, Volumes, Custom Builds), Orchestration, AWS Account Setup, Amazon ECR, ECS Clusters, ECS Task Definitions, ECS Services & ALB, Cleaning Up Billing, Debugging ECS Health Check Failures | **Real Project:** Hardened Multi-Stage Node.js + Docker Compose + AWS ECS/ECR Deployment |
| **🏆** | [capstone_enterprise_agentic_platform](projects/capstone_enterprise_agentic_platform/) | End-to-End Integration of LangGraph + RAG + Async RQ/Valkey + Mem0/Neo4j + MCP + Multi-Provider LLM Router + Multi-Stage Docker + AWS ECS Blueprint | **Capstone Production System** |

---

## 🛠️ Quick Setup

```bash
# 1. Create a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install Python dependencies (install per-module or full curriculum)
pip install -r requirements.txt

# 3. Copy environment template and fill in your API keys
cp .env.example .env
```

> [!TIP]
> **How to study this repository effectively:**
> 1. Follow the modules in order (`01` → `16`), or jump to Infrastructure (`15`, `16`) early if you want Docker & Git fluency before running local Vector DBs, Redis/Valkey, and MongoDB.
> 2. Read the **Beginner Intuition** first, study the **Mermaid Visual Diagrams**, then dive into **Advanced Internals** and run the accompanying Python/Docker code.
> 3. Use [`GUIDE_INTERACTIVE.html`](GUIDE_INTERACTIVE.html) in any web browser for visual interactive exploration!
