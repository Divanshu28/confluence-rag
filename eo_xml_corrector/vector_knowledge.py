"""
Vector Knowledge Store
----------------------
Embeds EO fix rules into a ChromaDB collection so the agent can do
semantic similarity search when no exact regex pattern matches a new error.

This is the fallback layer — log_fixes.json remains the source of truth.
"""

import json
import sys
from pathlib import Path

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma

KNOWLEDGE_PATH = Path(__file__).parent / "knowledge" / "log_fixes.json"
CHROMA_DIR = Path(__file__).parent / "knowledge" / "chroma_rules"
COLLECTION_NAME = "eo_fix_rules"
EMBEDDING_MODEL = "intfloat/multilingual-e5-base"
SIMILARITY_THRESHOLD = 0.55   # below this → treat as unknown error


def _load_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def _rules_to_docs(rules: list[dict]) -> tuple[list[str], list[dict], list[str]]:
    """Convert rules to (texts, metadatas, ids) for Chroma upsert."""
    texts, metadatas, ids = [], [], []
    for rule in rules:
        # Embed a rich text combining description + fix so semantic search
        # can match on either the symptom or the resolution
        text = f"{rule['description']}. Fix: {rule['fix_summary']}"
        if rule.get("log_example"):
            text += f". Example log: {rule['log_example']}"
        texts.append(text)
        metadatas.append({
            "rule_id": rule["id"],
            "type": rule["type"],
            "fix_summary": rule["fix_summary"],
        })
        ids.append(rule["id"])
    return texts, metadatas, ids


class RuleVectorStore:
    def __init__(self):
        self.embeddings = _load_embeddings()
        self.store = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=self.embeddings,
            persist_directory=str(CHROMA_DIR),
        )
        self._sync_rules()

    def _sync_rules(self) -> None:
        """Upsert all rules from log_fixes.json into ChromaDB."""
        with open(KNOWLEDGE_PATH) as f:
            rules = json.load(f)["rules"]

        texts, metadatas, ids = _rules_to_docs(rules)
        if not texts:
            return

        # Delete stale entries then re-add (simple sync strategy)
        try:
            existing = self.store.get()
            if existing["ids"]:
                self.store.delete(ids=existing["ids"])
        except Exception:
            pass

        self.store.add_texts(texts=texts, metadatas=metadatas, ids=ids)

    def search(self, error_description: str, top_k: int = 1) -> dict | None:
        """
        Return the closest matching rule metadata dict, or None if below threshold.
        """
        results = self.store.similarity_search_with_relevance_scores(
            error_description, k=top_k
        )
        if not results:
            return None

        doc, score = results[0]
        if score < SIMILARITY_THRESHOLD:
            return None

        return {
            "rule_id": doc.metadata["rule_id"],
            "fix_summary": doc.metadata["fix_summary"],
            "score": round(score, 3),
        }

    def resync(self) -> None:
        """Call this after saving a new rule to keep the vector store current."""
        self._sync_rules()
