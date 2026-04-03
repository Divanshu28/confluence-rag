"""
Sample ingestion using local markdown/text files instead of Confluence.
Useful for testing the RAG pipeline without Confluence credentials.

Usage:
  python sample_ingest.py --dir ./sample_docs
  python sample_ingest.py  # uses built-in sample data
"""
import argparse
import os
import shutil
from pathlib import Path

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain.docstore.document import Document

import config

SAMPLE_DOCS = [
    {
        "title": "Deployment Process",
        "text": """
Our deployment process follows a GitOps workflow.
All changes must be submitted via pull request to the main branch.
After a PR is merged, the CI/CD pipeline runs automated tests.
Successful builds are automatically deployed to the staging environment.
Production deployments require manual approval from a senior engineer.
Rollbacks can be performed by reverting the commit and triggering a new deployment.
""",
    },
    {
        "title": "Onboarding Guide",
        "text": """
Welcome to the team! Here is what you need to do in your first week.
Day 1: Set up your development environment using the dev-setup script.
Day 2: Read through the architecture overview document.
Day 3: Complete the security training module in the LMS.
Day 4: Pair program with your assigned buddy on a starter task.
Day 5: Attend the weekly all-hands meeting.
Access to production systems requires manager approval via the access request form.
""",
    },
    {
        "title": "Incident Response Runbook",
        "text": """
When a P1 incident is detected, immediately page the on-call engineer via PagerDuty.
The on-call engineer must acknowledge within 5 minutes.
Create an incident Slack channel named #inc-YYYY-MM-DD-short-description.
Assign an incident commander and a scribe.
Post status updates every 15 minutes in the incident channel.
After resolution, a post-mortem must be completed within 48 hours.
All incidents are logged in the incident tracker spreadsheet.
""",
    },
    {
        "title": "API Rate Limits",
        "text": """
Our public API enforces the following rate limits:
- Free tier: 100 requests per minute per API key.
- Pro tier: 1000 requests per minute per API key.
- Enterprise tier: custom limits negotiated with the sales team.
Rate limit headers are included in every response: X-RateLimit-Limit, X-RateLimit-Remaining, X-RateLimit-Reset.
When the limit is exceeded, the API returns HTTP 429 with a Retry-After header.
""",
    },
]


def ingest_from_dir(docs_dir: str) -> list[dict]:
    pages = []
    for path in Path(docs_dir).rglob("*.txt"):
        text = path.read_text(encoding="utf-8")
        pages.append({"id": path.stem, "title": path.stem.replace("_", " ").title(), "text": text})
    for path in Path(docs_dir).rglob("*.md"):
        text = path.read_text(encoding="utf-8")
        pages.append({"id": path.stem, "title": path.stem.replace("_", " ").title(), "text": text})
    return pages


def run(pages: list[dict]):
    print(f"[sample_ingest] Ingesting {len(pages)} documents...\n")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )
    docs = []
    for page in pages:
        chunks = splitter.split_text(page["text"])
        for i, chunk in enumerate(chunks):
            docs.append(
                Document(
                    page_content=chunk,
                    metadata={
                        "title": page["title"],
                        "page_id": page["id"],
                        "chunk_index": i,
                        "source": f"local/{page['id']}",
                    },
                )
            )

    print(f"[sample_ingest] {len(docs)} chunks created.")
    print(f"[sample_ingest] Loading embeddings: {config.EMBEDDING_MODEL}")

    embeddings = HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    if os.path.exists(config.CHROMA_PERSIST_DIR):
        shutil.rmtree(config.CHROMA_PERSIST_DIR)

    Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        collection_name=config.CHROMA_COLLECTION_NAME,
        persist_directory=config.CHROMA_PERSIST_DIR,
    )

    print(f"[sample_ingest] Done. ChromaDB saved to: {config.CHROMA_PERSIST_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", help="Directory with .txt/.md files to ingest")
    args = parser.parse_args()

    if args.dir:
        pages = ingest_from_dir(args.dir)
        if not pages:
            print(f"No .txt or .md files found in {args.dir}")
            exit(1)
    else:
        print("[sample_ingest] Using built-in sample documents.")
        pages = SAMPLE_DOCS

    run(pages)
