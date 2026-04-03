# Confluence RAG Agent

A local, privacy-first RAG (Retrieval-Augmented Generation) chatbot that answers questions from your Confluence documentation using a local LLM — no data leaves your machine.

---

## How It Works

```
Confluence Docs  →  Ingest Pipeline  →  ChromaDB (vector store)
                                                ↕
         User Question  →  RAG Agent  →  Local LLM  →  Answer + Source
```

**Phase 1 — Ingest (run once)**
1. Crawl Confluence pages via REST API, strip HTML to plain text
2. Split pages into overlapping chunks (~400 chars)
3. Embed each chunk into a vector using `intfloat/multilingual-e5-base`
4. Store vectors + metadata (title, source URL) in ChromaDB on disk

**Phase 2 — Query (every question)**
1. Embed the user's question into a vector
2. Search ChromaDB for the most semantically similar chunks (MMR search)
3. Discard chunks below a similarity threshold to prevent hallucinations
4. Inject retrieved chunks into a strict prompt and send to the local LLM
5. Return answer with source page citations

---

## Tech Stack

| Component | Tool |
|-----------|------|
| LLM | Ollama (Mistral, LLaMA, Phi, etc.) |
| Embeddings | `intfloat/multilingual-e5-base` via sentence-transformers |
| Vector store | ChromaDB |
| Orchestration | LangChain |
| Confluence | REST API v2 |

---

## Project Structure

```
confluence-rag/
├── .env.example          # credentials template
├── config.py             # loads settings from .env
├── requirements.txt      # Python dependencies
├── confluence_loader.py  # Confluence REST API crawler
├── ingest.py             # load → chunk → embed → ChromaDB
├── sample_ingest.py      # test ingestion without Confluence
├── rag_agent.py          # RAG query engine (retrieval + LLM)
├── main.py               # interactive CLI chat interface
└── debug_utils.py        # vector store inspection tools
```

---

## Quick Start

### 1. Set up virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Start a local LLM

```bash
brew install ollama
brew services start ollama
ollama pull mistral        # or: llama3.2, phi3, qwen2.5:1.5b
```

### 3. Configure credentials

```bash
cp .env.example .env
# Edit .env with your Confluence URL, username, and API token
```

Get a Confluence API token at: https://id.atlassian.com/manage-profile/security/api-tokens

### 4. Ingest documents

```bash
# From Confluence
python ingest.py

# Without Confluence (built-in sample docs for testing)
python sample_ingest.py

# From local .txt / .md files
python sample_ingest.py --dir ./my_docs
```

### 5. Chat

```bash
python main.py                                      # interactive
python main.py -q "What is the deployment process?" # single question
python main.py --debug                              # show retrieval scores
```

---

## Configuration

Key settings in `.env`:

| Variable | Description | Default |
|----------|-------------|---------|
| `CONFLUENCE_URL` | Your Confluence Cloud base URL | — |
| `CONFLUENCE_USERNAME` | Your Atlassian email | — |
| `CONFLUENCE_API_TOKEN` | API token from Atlassian | — |
| `CONFLUENCE_ROOT_PAGE_ID` | Page ID to start crawling from | — |
| `CONFLUENCE_SPACE_KEYS` | Comma-separated space keys (alternative to root page) | — |
| `OLLAMA_MODEL` | Local LLM model name | `mistral` |
| `EMBEDDING_MODEL` | HuggingFace embedding model | `intfloat/multilingual-e5-base` |
| `TOP_K_RESULTS` | Number of chunks to retrieve per query | `5` |
| `SIMILARITY_THRESHOLD` | Minimum relevance score (0–1) | `0.3` |

---

## Debugging

```bash
# Inspect the ChromaDB collection
python debug_utils.py --stats

# Check similarity scores for a query
python debug_utils.py -q "incident response" --top 10
```

---

## Hallucination Prevention

- **Similarity threshold** — chunks below the score cutoff are discarded; returns "I don't know" if nothing is relevant enough
- **Strict prompt** — LLM is instructed not to guess and to only use the provided context
- **Source citations** — every answer includes the Confluence page title it was sourced from
- **MMR retrieval** — maximises diversity of retrieved chunks to avoid missing relevant content

---

## Extending the Project

- **Swap the LLM** — update `rag_agent.py` to use LM Studio (OpenAI-compatible) or HuggingFace Transformers directly
- **Add re-ranking** — plug in a cross-encoder model after retrieval for better precision
- **Add a web UI** — wrap `rag_agent.py` with a Streamlit or Gradio frontend
- **Multi-source** — extend `confluence_loader.py` or add loaders for Notion, Google Drive, etc.
