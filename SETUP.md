# Confluence RAG Agent — Setup & Run Guide

## Prerequisites

- Python 3.10+
- A local LLM backend (see Step 3)
- Confluence Cloud account + API token (or use sample data for testing)

---

## Step 1 — Clone / enter the project directory

```bash
cd /Users/dkapoor/Documents/confluence-rag
```

---

## Step 2 — Create and activate virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Verify you're inside the venv:
```bash
which python   # should show .venv/bin/python
```

---

## Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

---

## Step 4 — Set up a local LLM backend

Choose **one** of the options below.

### Option A: Ollama (recommended, easiest)

```bash
brew install ollama          # macOS
brew services start ollama

# Pick a model (choose based on available RAM):
ollama pull mistral          # 4.1 GB — best quality
ollama pull llama3.2         # 2.0 GB — good balance
ollama pull phi3             # 2.2 GB — fast
ollama pull qwen2.5:1.5b     # 1.0 GB — lightweight
ollama pull tinyllama        # 637 MB — minimal
```

Set in `.env`:
```
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=mistral          # match the model you pulled
```

### Option B: LM Studio

1. Download from https://lmstudio.ai
2. Download a model inside the app (e.g. Mistral 7B GGUF)
3. Go to **Local Server** tab → Start server (default port 1234)

Update `rag_agent.py` — swap the LLM init to use OpenAI-compatible endpoint:
```python
from langchain_community.llms import OpenAI
self.llm = OpenAI(
    base_url="http://localhost:1234/v1",
    api_key="lm-studio",   # any string works
    model="local-model",
)
```

### Option C: HuggingFace Transformers (no server needed)

```bash
pip install accelerate
```

Update `rag_agent.py` — swap the LLM init:
```python
from langchain_community.llms import HuggingFacePipeline
from transformers import pipeline

pipe = pipeline("text-generation", model="microsoft/phi-2", max_new_tokens=512)
self.llm = HuggingFacePipeline(pipeline=pipe)
```

---

## Step 5 — Configure environment

```bash
cp .env.example .env
```

Edit `.env` with your values:

```env
# --- Confluence (skip if using sample data) ---
CONFLUENCE_URL=https://your-domain.atlassian.net
CONFLUENCE_USERNAME=your-email@example.com
CONFLUENCE_API_TOKEN=your-api-token       # Settings > Security > API tokens
CONFLUENCE_ROOT_PAGE_ID=123456789         # from the page URL: /pages/123456789/...

# --- OR crawl by space keys instead of root page ---
CONFLUENCE_SPACE_KEYS=ENG,DOCS

# --- LLM (Ollama defaults) ---
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=mistral

# --- Embedding model (downloads automatically on first run) ---
EMBEDDING_MODEL=intfloat/multilingual-e5-base

# --- ChromaDB ---
CHROMA_PERSIST_DIR=./chroma_db

# --- Retrieval tuning ---
TOP_K_RESULTS=5
SIMILARITY_THRESHOLD=0.3
```

How to get a Confluence API token:
1. Go to https://id.atlassian.com/manage-profile/security/api-tokens
2. Click **Create API token**
3. Copy it into `.env`

---

## Step 6 — Ingest documents into ChromaDB

### With Confluence credentials:
```bash
python ingest.py
```

### Without Confluence (built-in sample docs for testing):
```bash
python sample_ingest.py
```

### From local .txt / .md files:
```bash
python sample_ingest.py --dir ./my_docs
```

The embedding model (~500MB) downloads automatically on first run.
Re-running ingest will clear and rebuild the ChromaDB collection.

---

## Step 7 — Run the agent

```bash
# Interactive chat
python main.py

# Single question
python main.py -q "What is the deployment process?"

# Show retrieval scores (debug mode)
python main.py --debug
```

---

## Step 8 — Debug / inspect the vector store

```bash
# Show collection stats and sample page titles
python debug_utils.py --stats

# Inspect similarity scores for a query
python debug_utils.py -q "incident response" --top 10
```

---

## Tuning tips

| Parameter | File | Effect |
|-----------|------|--------|
| `CHUNK_SIZE` | `config.py` | Smaller = more precise retrieval; larger = more context per chunk |
| `CHUNK_OVERLAP` | `config.py` | Higher = less chance of splitting mid-sentence |
| `TOP_K_RESULTS` | `.env` | More results = more context, slower LLM response |
| `SIMILARITY_THRESHOLD` | `.env` | Raise to reduce hallucinations; lower to get more results |

---

## Project file reference

```
confluence-rag/
├── .env.example          # credentials template
├── .env                  # your actual credentials (never commit this)
├── config.py             # loads settings from .env
├── requirements.txt      # Python dependencies
├── confluence_loader.py  # Confluence REST API crawler
├── ingest.py             # load → chunk → embed → ChromaDB
├── sample_ingest.py      # test ingestion without Confluence
├── rag_agent.py          # RAG query engine (retrieval + LLM)
├── main.py               # interactive CLI chat interface
└── debug_utils.py        # vector store inspection tools
```
