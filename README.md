# ⚡ AgentForge

> **Autonomous multi-agent AI orchestration — 100% free, no credit card, no paid APIs.**

[![CI](https://github.com/yourusername/agentforge/actions/workflows/ci.yml/badge.svg)](https://github.com/yourusername/agentforge/actions)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Free](https://img.shields.io/badge/API%20Cost-FREE-brightgreen.svg)](#free-api-keys)

A framework where specialized AI agents — **Planner, Researcher, Coder, Critic, Executor** — collaborate to solve complex multi-step tasks. You give it a hard question. The agents figure out the rest.

Powered by **Groq's free LLM API** (or Google Gemini as backup), **local FAISS vector search**, and **sentence-transformers** running entirely on CPU. No OpenAI. No paid anything.

---

## 🚀 Quick Start (3 commands)

```bash
git clone https://github.com/yourusername/agentforge.git && cd agentforge
make install        # installs deps, copies .env.example → .env
# edit .env and add your free Groq key (console.groq.com — no credit card)
make run            # starts API on :8000 and UI on :8501
```

Open **http://localhost:8501** and start asking questions.

---

## 🆓 100% FREE — No Paid APIs Needed

```
┌─────────────────────────────────────────────────────────┐
│  Component          Provider           Cost             │
├─────────────────────────────────────────────────────────┤
│  LLM (primary)      Groq API           FREE             │
│  LLM (backup)       Google Gemini      FREE             │
│  Embeddings         sentence-xformers  FREE (local CPU) │
│  Vector DB          FAISS              FREE (local)     │
│  Backend hosting    Render.com         FREE tier        │
│  Frontend hosting   Streamlit Cloud    FREE tier        │
└─────────────────────────────────────────────────────────┘
```

### Getting Your Free API Keys

**Groq (recommended — insanely fast):**
1. Go to [console.groq.com](https://console.groq.com)
2. Sign up with GitHub or Google — 30 seconds, no credit card
3. Click **API Keys** → **Create API Key**
4. Paste into `.env` as `GROQ_API_KEY=...`
5. Free tier: 30 req/min, 14,400 req/day

**Google Gemini (solid backup):**
1. Go to [aistudio.google.com](https://aistudio.google.com)
2. Sign in with any Google account
3. Click **Get API Key** → **Create API key in new project**
4. Paste into `.env` as `GEMINI_API_KEY=...`
5. Free tier: 15 req/min, 1,500 req/day

---

## 🏗 Architecture

```
User Query
    │
    ▼
┌─────────────────────────────────────────────────────┐
│                    Orchestrator                     │
│  (coordinates agents via shared MessageBus)         │
└─────────────────────────────────────────────────────┘
    │
    ├──▶ [1] PLANNER ──────────────────────────────────
    │         Breaks query into subtasks               │
    │         Returns structured JSON plan             │
    │                                                  │
    ├──▶ [2] RESEARCHER ───────────────────────────────
    │         Queries FAISS vector store               │
    │         Synthesizes findings with citations      │
    │                                                  │
    ├──▶ [3] CODER (optional) ─────────────────────────
    │         Writes + executes Python code            │
    │         Sandboxed subprocess with timeout        │
    │                                                  │
    ├──▶ [4] CRITIC ───────────────────────────────────
    │         Evaluates quality + NLI hallucin. check  │
    │         Flags issues for the executor            │
    │                                                  │
    ├──▶ [5] HUMAN APPROVAL GATE ──────────────────────
    │         Optional — you review before finalizing  │
    │                                                  │
    └──▶ [6] EXECUTOR ─────────────────────────────────
              Compiles polished final output
              Addresses critic feedback

Infrastructure:
  MessageBus ←──── all agent comms go through here
  SharedMemory ←── task state, results, retrieved docs
  FAISS Index ←─── local vector store (persisted to disk)
  FastAPI ←──────── REST API layer
  Streamlit ←────── real-time UI with agent activity feed
```

---

## 📦 Tech Stack

| Layer | Technology | Why |
|---|---|---|
| LLM (primary) | [Groq API](https://console.groq.com) — LLaMA 3.1 | Fastest free LLM tier available |
| LLM (backup) | [Google Gemini](https://aistudio.google.com) | Solid fallback, good context window |
| Embeddings | sentence-transformers `all-MiniLM-L6-v2` | Local, fast, no API key |
| Vector DB | FAISS (CPU) | Zero cost, no server, persists to disk |
| Orchestration | Custom async Python | Full control, no LangChain overhead |
| Hallucination check | `cross-encoder/nli-MiniLM2-L6-H768` | Local NLI, ~100MB |
| API | FastAPI + Uvicorn | Auto-docs, async, fast |
| UI | Streamlit | Rapid iteration, free cloud hosting |
| Containerization | Docker + docker-compose | One-command local stack |
| CI/CD | GitHub Actions | Free, runs on every push |

---

## 📁 Project Structure

```
agentforge/
├── agents/
│   ├── planner.py          # breaks queries into subtasks
│   ├── researcher.py       # RAG retrieval + synthesis
│   ├── coder.py            # Python code gen + sandboxed execution
│   ├── critic.py           # quality evaluation + NLI hallucin. check
│   └── executor.py         # final output compilation
├── core/
│   ├── message_bus.py      # async pub/sub agent communication
│   ├── orchestrator.py     # pipeline coordinator + approval gate
│   └── memory.py           # shared state (task contexts + KV store)
├── llm/
│   ├── groq_client.py      # Groq API wrapper with retry logic
│   ├── gemini_client.py    # Google Gemini API wrapper
│   └── llm_factory.py      # picks provider from .env
├── rag/
│   ├── document_loader.py  # PDF/DOCX/TXT → overlapping chunks
│   ├── embeddings.py       # sentence-transformers local embeddings
│   └── retriever.py        # FAISS index management + retrieval
├── guardrails/
│   ├── hallucination_detector.py  # NLI-based consistency check
│   └── output_validator.py        # length, PII, placeholder checks
├── api/
│   └── main.py             # FastAPI app (upload docs, run tasks, approve)
├── ui/
│   └── app.py              # Streamlit frontend
├── tests/                  # pytest test suite
├── .env.example            # template with free key instructions
├── Dockerfile              # multi-stage, non-root
├── docker-compose.yml      # full local stack
├── .github/workflows/ci.yml
├── Makefile
└── README.md
```

---

## 🔧 Detailed Setup

### Prerequisites
- Python 3.11+
- 2GB free disk (for model downloads on first run)
- Either a Groq OR Gemini API key (both free)

### 1. Clone and install

```bash
git clone https://github.com/yourusername/agentforge.git
cd agentforge
make install
```

### 2. Configure `.env`

```bash
# .env — these are the only required fields:
LLM_PROVIDER=groq          # or "gemini"
GROQ_API_KEY=gsk_...       # from console.groq.com
HUMAN_IN_LOOP=true         # set false to skip approval step
```

### 3. Run

```bash
# Option A: Both services together
make run

# Option B: Separately (easier for debugging)
make run-api    # terminal 1 — API at http://localhost:8000
make run-ui     # terminal 2 — UI at http://localhost:8501

# Option C: Docker (production-like)
make docker-run
```

---

## 💡 How to Use

### Upload Documents

1. In the Streamlit UI, use the **sidebar** to upload PDFs, DOCX, TXT, or MD files
2. Click **Index Document** — it chunks and embeds automatically
3. The Researcher agent will now use these docs when answering queries

### Run a Task

1. Type your query in the main text area (or pick an example)
2. Toggle **Human approval required** on/off
3. Click **⚡ Run Agents**
4. Watch the agent activity feed in real time
5. If approval is on, review the critic's notes and click **✅ Approve**
6. Download the final output as Markdown

### Example Queries

```
Research the latest trends in renewable energy and write a summary report with citations

Analyze the uploaded document and identify the key arguments the author makes

Write a Python function to parse CSV files and calculate summary statistics, then run it

Compare transformer and RNN architectures — pros, cons, and when to use each
```

### Via API (programmatic access)

```bash
# Submit a task
curl -X POST http://localhost:8000/tasks \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the main themes in the uploaded document?", "human_in_loop": false}'

# Check status
curl http://localhost:8000/tasks/{task_id}

# Upload a document
curl -X POST http://localhost:8000/documents/upload \
  -F "file=@/path/to/document.pdf"

# Approve output
curl -X POST http://localhost:8000/tasks/{task_id}/approve \
  -H "Content-Type: application/json" \
  -d '{"approved": true}'
```

Auto-generated API docs: **http://localhost:8000/docs**

---

## 🧪 Running Tests

```bash
make test           # run full suite with coverage report
make test-fast      # skip coverage (faster)
```

Tests mock the LLM calls so you don't burn API quota in CI.

```
tests/
├── test_agents.py        # planner, researcher, coder, critic, executor
├── test_rag.py           # document loading, chunking, embedding, retrieval
├── test_guardrails.py    # output validation, hallucination detection
└── test_orchestrator.py  # pipeline flow, message bus, approval gate
```

---

## 🚀 Deployment

### Backend: Render (Free Tier)

1. Push your code to GitHub
2. Go to [render.com](https://render.com) → **New** → **Web Service**
3. Connect your GitHub repo
4. Configure:
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `uvicorn api.main:app --host 0.0.0.0 --port $PORT`
   - **Instance Type**: Free
5. Add environment variables (copy from `.env`):
   - `LLM_PROVIDER`, `GROQ_API_KEY`, `GEMINI_API_KEY`, `HUMAN_IN_LOOP`
   - **`PYTHON_VERSION` = `3.11.10`** ← critical, see note below
6. Click **Create Web Service**

> **Why `PYTHON_VERSION=3.11.10`?** Render's default Python is now 3.14, and PyPI has no `torch` wheels for Python 3.14 in the versions sentence-transformers depends on. The `.python-version` file in the repo root already sets this, but adding the env var is the belt-and-suspenders approach. Both are included in this project.

⚠️ Free Render instances spin down after 15 min of inactivity. First request after sleep takes ~30s.

⚠️ FAISS index doesn't persist on Render free tier (ephemeral filesystem). For persistence, add a Render Disk ($7/mo) or use [Pinecone free tier](https://pinecone.io) instead.

### Frontend: Streamlit Cloud (Free)

1. Go to [share.streamlit.io](https://share.streamlit.io)
2. Sign in with GitHub
3. Click **New app** → select your repo
4. Set **Main file path**: `ui/app.py`
5. Click **Advanced settings** → add secrets:
   ```toml
   API_BASE_URL = "https://your-render-app.onrender.com"
   LLM_PROVIDER = "groq"
   ```
6. Click **Deploy**

Your app will be live at `https://yourappname.streamlit.app` — shareable with anyone.

---

## 🔄 Switching LLM Providers

Just change one line in `.env`:

```bash
LLM_PROVIDER=groq    # use Groq (faster, higher free limits)
LLM_PROVIDER=gemini  # use Google Gemini (good backup)
```

No code changes needed. The factory picks the right client automatically.

---

## 📸 Screenshots

*[Add screenshots here after running the app]*

- Main UI with agent activity feed
- Document upload flow
- Human approval gate
- Final output with citations

---

## 🤝 Contributing

PRs are welcome! The codebase is organized so each agent is fully independent — easy to extend or replace.

Ideas for contributions:
- Add a `WebSearchAgent` using DuckDuckGo (free API)
- Add streaming output to the Streamlit UI
- Add a `SummarizerAgent` for long documents
- Swap FAISS for ChromaDB (also free, easier persistence)
- Add async agent parallelism (researcher + coder running concurrently)

```bash
# dev setup
make install
make lint
make test
```

---

## 📄 License

MIT — do whatever you want with it.

---

*Built with ⚡ by developers who got tired of paying for AI demos.*
