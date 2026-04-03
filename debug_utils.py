"""
Debug utilities for inspecting the ChromaDB vector store and similarity scores.

Usage:
  python debug_utils.py --query "your question" --top 10
  python debug_utils.py --stats
"""
import argparse
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from rich.console import Console
from rich.table import Table

import config

console = Console()


def load_store():
    embeddings = HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    return Chroma(
        collection_name=config.CHROMA_COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=config.CHROMA_PERSIST_DIR,
    ), embeddings


def show_stats(vectorstore):
    collection = vectorstore._collection
    count = collection.count()
    console.print(f"\n[bold]ChromaDB Stats[/bold]")
    console.print(f"  Collection : {config.CHROMA_COLLECTION_NAME}")
    console.print(f"  Total chunks: {count}")

    # Sample some titles
    sample = collection.get(limit=20, include=["metadatas"])
    titles = list({m.get("title", "?") for m in sample["metadatas"]})
    console.print(f"  Sample page titles ({len(titles)} shown):")
    for t in titles:
        console.print(f"    • {t}")


def show_scores(vectorstore, embeddings, query: str, top_k: int):
    console.print(f"\n[bold]Query:[/bold] {query}\n")
    query_vec = np.array(embeddings.embed_query(query)).reshape(1, -1)

    docs = vectorstore.similarity_search(query, k=top_k)

    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Rank", width=5)
    table.add_column("Score", width=8)
    table.add_column("Page Title", width=40)
    table.add_column("Chunk preview", width=60)

    for i, doc in enumerate(docs):
        doc_vec = np.array(embeddings.embed_query(doc.page_content)).reshape(1, -1)
        score = cosine_similarity(query_vec, doc_vec)[0][0]
        preview = doc.page_content[:120].replace("\n", " ")
        table.add_row(
            str(i + 1),
            f"{score:.4f}",
            doc.metadata.get("title", "?"),
            preview,
        )

    console.print(table)


def main():
    parser = argparse.ArgumentParser(description="ChromaDB debug inspector")
    parser.add_argument("--stats", action="store_true", help="Show collection stats")
    parser.add_argument("--query", "-q", type=str, help="Query to inspect scores for")
    parser.add_argument("--top", "-k", type=int, default=10, help="Number of results")
    args = parser.parse_args()

    vectorstore, embeddings = load_store()

    if args.stats or not args.query:
        show_stats(vectorstore)

    if args.query:
        show_scores(vectorstore, embeddings, args.query, args.top)


if __name__ == "__main__":
    main()
