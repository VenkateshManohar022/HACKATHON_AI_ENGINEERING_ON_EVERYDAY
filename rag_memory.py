import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import chromadb

DEFAULT_CHROMA_DIR = str(Path(__file__).resolve().parent / "chroma_rag_memory")
COLLECTION_NAME = "engineering_assistant_memory"
DEFAULT_MAX_DISTANCE = 1.15


class ChromaConversationRAG:
    """Persistent ChromaDB store for similarity-gated retrieval of past turns."""

    def __init__(self, persist_dir: str = DEFAULT_CHROMA_DIR, collection_name: str = COLLECTION_NAME):
        self.persist_dir = persist_dir
        self.collection_name = collection_name
        Path(self.persist_dir).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=self.persist_dir)
        self._collection = self._client.get_or_create_collection(name=self.collection_name)

    def add_interaction(
        self,
        workflow_name: str,
        user_prompt: str,
        assistant_response: str,
        model_name: str,
    ) -> str:
        """Persist a completed prompt/response turn into ChromaDB."""
        cleaned_user = (user_prompt or "").strip()
        cleaned_assistant = (assistant_response or "").strip()
        if not cleaned_user or not cleaned_assistant:
            return ""

        doc_id = str(uuid.uuid4())
        document_text = (
            f"Workflow: {workflow_name}\n"
            f"User: {cleaned_user}\n"
            f"Assistant: {cleaned_assistant}"
        )
        metadata: dict[str, Any] = {
            "workflow": workflow_name,
            "model": model_name,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "user_excerpt": cleaned_user[:300],
            "assistant_excerpt": cleaned_assistant[:600],
        }
        self._collection.add(
            ids=[doc_id],
            documents=[document_text],
            metadatas=[metadata],
        )
        return doc_id

    def retrieve_relevant_context(
        self,
        query: str,
        workflow_name: str | None = None,
        top_k: int = 3,
        max_distance: float = DEFAULT_MAX_DISTANCE,
    ) -> list[dict[str, Any]]:
        """Return only past turns that pass the similarity distance threshold."""
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            return []

        count = self._collection.count()
        if count == 0:
            return []

        n_results = min(max(1, top_k), count)
        where_filter = {"workflow": workflow_name} if workflow_name else None

        try:
            results = self._collection.query(
                query_texts=[cleaned_query],
                n_results=n_results,
                where=where_filter,
            )
        except Exception:
            results = self._collection.query(
                query_texts=[cleaned_query],
                n_results=n_results,
            )

        docs = (results.get("documents") or [[]])[0]
        metadatas = (results.get("metadatas") or [[]])[0]
        distances = (results.get("distances") or [[]])[0]

        retrieved: list[dict[str, Any]] = []
        for idx, doc in enumerate(docs):
            dist = distances[idx] if idx < len(distances) and distances[idx] is not None else None
            if dist is not None and dist > max_distance:
                continue
            meta = metadatas[idx] if idx < len(metadatas) and metadatas[idx] else {}
            retrieved.append(
                {
                    "document": doc,
                    "workflow": meta.get("workflow", ""),
                    "timestamp": meta.get("timestamp", ""),
                    "distance": dist,
                }
            )
        return retrieved

    def list_recent_turns(self, limit: int = 10) -> list[dict[str, Any]]:
        """Return stored turns for UI display so previous interactions stay visible."""
        data = self._collection.get(include=["documents", "metadatas"])
        ids = data.get("ids") or []
        docs = data.get("documents") or []
        metadatas = data.get("metadatas") or []

        entries: list[dict[str, Any]] = []
        for idx, item_id in enumerate(ids):
            meta = metadatas[idx] if idx < len(metadatas) and metadatas[idx] else {}
            entries.append(
                {
                    "id": item_id,
                    "document": docs[idx] if idx < len(docs) else "",
                    "workflow": meta.get("workflow", "Unknown"),
                    "timestamp": meta.get("timestamp", ""),
                }
            )

        entries.sort(key=lambda x: x["timestamp"])
        return entries[-limit:]

    def get_storage_stats(self) -> dict[str, Any]:
        """Return total turns, stored text size, disk footprint, and per-workflow counts."""
        data = self._collection.get(include=["documents", "metadatas"])
        docs = data.get("documents") or []
        metadatas = data.get("metadatas") or []

        total_turns = len(docs)
        total_chars = sum(len(doc or "") for doc in docs)
        text_bytes = sum(len((doc or "").encode("utf-8")) for doc in docs)

        disk_bytes = 0
        persist_path = Path(self.persist_dir)
        if persist_path.exists():
            for file_path in persist_path.rglob("*"):
                if file_path.is_file():
                    disk_bytes += file_path.stat().st_size

        workflow_counts: dict[str, int] = {}
        for meta in metadatas:
            wf = (meta or {}).get("workflow") or "Unknown"
            workflow_counts[wf] = workflow_counts.get(wf, 0) + 1

        return {
            "total_turns": total_turns,
            "total_chars": total_chars,
            "text_bytes": text_bytes,
            "disk_bytes": disk_bytes,
            "workflow_counts": workflow_counts,
            "persist_dir": self.persist_dir,
        }

    def clear_memory(self) -> int:
        """Delete all stored RAG memory only when explicitly requested by the user."""
        deleted_count = self._collection.count()
        self._client.delete_collection(name=self.collection_name)
        self._collection = self._client.get_or_create_collection(name=self.collection_name)
        return deleted_count

    def count(self) -> int:
        return self._collection.count()