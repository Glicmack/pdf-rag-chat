"""ChromaDB vector store for chunk storage and retrieval."""
import uuid

import chromadb

from rag.embeddings import embed_texts, embed_query


class VectorStore:
    """Manages a ChromaDB collection for storing and querying chunks."""

    def __init__(self):
        self._client = chromadb.Client()
        self._collection_name = f"rag_{uuid.uuid4().hex[:8]}"
        self._collection = self._client.create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: list[dict]) -> None:
        """Add chunks with embeddings to the collection."""
        if not chunks:
            return
        texts = [c["text"] for c in chunks]
        embeddings = embed_texts(texts)
        ids = [f"chunk_{i}_{uuid.uuid4().hex[:6]}" for i in range(len(chunks))]
        metadatas = [
            {
                "page_num": c["page_num"],
                "filename": c["filename"],
                "chunk_index": c["chunk_index"],
            }
            for c in chunks
        ]
        self._collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )

    def query(self, question: str, top_k: int = 5) -> list[dict]:
        """Query the collection for the most relevant chunks."""
        count = self._collection.count()
        if count == 0:
            return []
        query_embedding = embed_query(question)
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, count),
        )
        output = []
        seen_texts = set()
        for i in range(len(results["ids"][0])):
            text = results["documents"][0][i]
            if text in seen_texts:
                continue
            seen_texts.add(text)
            output.append({
                "text": text,
                "page_num": results["metadatas"][0][i]["page_num"],
                "filename": results["metadatas"][0][i]["filename"],
                "distance": results["distances"][0][i] if results.get("distances") else None,
            })
        return output

    def reset(self) -> None:
        """Delete the collection and create a fresh one."""
        self._client.delete_collection(self._collection_name)
        self._collection_name = f"rag_{uuid.uuid4().hex[:8]}"
        self._collection = self._client.create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
        )
