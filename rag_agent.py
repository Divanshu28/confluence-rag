"""
RAG query agent:
  - Loads ChromaDB vector store
  - Retrieves relevant chunks via MMR search
  - Applies similarity threshold to avoid hallucinations
  - Generates answer via local Ollama LLM (Mistral by default)
"""
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM
from langchain.prompts import PromptTemplate
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

import config

SYSTEM_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are an internal knowledge assistant. Answer questions strictly based on the provided documentation excerpts.

Rules:
- Only use information from the context below.
- If the answer is not in the context, say "I don't have enough information in the documentation to answer this."
- Always cite the source page title(s) at the end of your answer.
- Do not guess or make up information.

Context:
{context}

Question: {question}

Answer:""",
)


class RAGAgent:
    def __init__(self):
        print(f"[agent] Loading embeddings: {config.EMBEDDING_MODEL}")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=config.EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

        print(f"[agent] Connecting to ChromaDB at: {config.CHROMA_PERSIST_DIR}")
        self.vectorstore = Chroma(
            collection_name=config.CHROMA_COLLECTION_NAME,
            embedding_function=self.embeddings,
            persist_directory=config.CHROMA_PERSIST_DIR,
        )

        print(f"[agent] Connecting to Ollama model: {config.OLLAMA_MODEL}")
        self.llm = OllamaLLM(
            model=config.OLLAMA_MODEL,
            base_url=config.OLLAMA_BASE_URL,
            temperature=0.1,
        )

        self.chain = SYSTEM_PROMPT | self.llm

    def _retrieve(self, query: str) -> list:
        """Use MMR search for diverse, relevant results."""
        return self.vectorstore.max_marginal_relevance_search(
            query,
            k=config.TOP_K_RESULTS,
            fetch_k=config.TOP_K_RESULTS * 3,
        )

    def _score_relevance(self, query: str, docs: list) -> list[tuple]:
        """Return (doc, score) pairs filtered by similarity threshold."""
        query_vec = self.embeddings.embed_query(query)
        results = []
        for doc in docs:
            doc_vec = self.embeddings.embed_query(doc.page_content)
            score = cosine_similarity([query_vec], [doc_vec])[0][0]
            results.append((doc, float(score)))
        # Filter below threshold
        results = [(d, s) for d, s in results if s >= config.SIMILARITY_THRESHOLD]
        results.sort(key=lambda x: x[1], reverse=True)
        return results

    def query(self, question: str, debug: bool = False) -> dict:
        """
        Run RAG pipeline for a question.
        Returns dict with keys: answer, sources, scores (if debug=True)
        """
        docs = self._retrieve(question)
        scored = self._score_relevance(question, docs)

        if not scored:
            return {
                "answer": "I don't have enough information in the documentation to answer this.",
                "sources": [],
            }

        # Build context string
        context_parts = []
        sources = []
        for doc, score in scored:
            title = doc.metadata.get("title", "Unknown")
            context_parts.append(f"[{title}]\n{doc.page_content}")
            if title not in sources:
                sources.append(title)
            if debug:
                print(f"  [debug] score={score:.3f} | title={title}")

        context = "\n\n---\n\n".join(context_parts)
        answer = self.chain.invoke({"context": context, "question": question})

        result = {"answer": answer, "sources": sources}
        if debug:
            result["scored_docs"] = [(d.metadata["title"], s) for d, s in scored]
        return result
