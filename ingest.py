"""
Ingest pipeline:
  1. Load pages from Confluence
  2. Split into chunks
  3. Embed with sentence-transformers
  4. Store in ChromaDB

Run: python ingest.py
"""
import os
import sys

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain.docstore.document import Document

import config
from confluence_loader import ConfluenceLoader


def build_documents(pages: list[dict]) -> list[Document]:
    """Convert raw page dicts to LangChain Documents with metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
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
                        "source": f"{config.CONFLUENCE_URL}/wiki/spaces/~pages/{page['id']}",
                    },
                )
            )
    return docs


def ingest():
    print("=== Confluence RAG Ingestion ===\n")

    # Step 1: Load from Confluence
    loader = ConfluenceLoader()
    pages = loader.load()
    if not pages:
        print("[error] No pages loaded. Check your Confluence config.")
        sys.exit(1)

    # Step 2: Chunk
    print(f"\n[ingest] Splitting {len(pages)} pages into chunks...")
    docs = build_documents(pages)
    print(f"[ingest] Created {len(docs)} chunks.")

    # Step 3: Embed + Store
    print(f"\n[ingest] Loading embedding model: {config.EMBEDDING_MODEL}")
    embeddings = HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},  # change to "cuda" if GPU available
        encode_kwargs={"normalize_embeddings": True},
    )

    print(f"[ingest] Storing in ChromaDB at: {config.CHROMA_PERSIST_DIR}")
    # Clear existing collection on re-ingest
    if os.path.exists(config.CHROMA_PERSIST_DIR):
        print("[ingest] Clearing existing ChromaDB collection...")
        import shutil
        shutil.rmtree(config.CHROMA_PERSIST_DIR)

    vectorstore = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        collection_name=config.CHROMA_COLLECTION_NAME,
        persist_directory=config.CHROMA_PERSIST_DIR,
    )

    print(f"\n[ingest] Done. {len(docs)} chunks indexed into ChromaDB.")
    return vectorstore


if __name__ == "__main__":
    ingest()
