"""Vector index with passage graphs in metadata (Paper §3.2; Algorithm 1, line 9).

ChromaDB persistent collection (implementation choice), HNSW
index with squared-L2 distance (Chroma's default, stated explicitly). HNSW is
an approximate nearest-neighbour index. Vectors are computed outside Chroma
and passed in; Chroma's built-in embedding function is not used.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

SearchHit = Tuple[str, float, str, Dict[str, Any]]


class ChromaStore:
    def __init__(self, path: str, collection: str = "ecrkg_corpus", space: str = "l2"):
        import chromadb

        self.client = chromadb.PersistentClient(path=str(path))
        self.collection = self.client.get_or_create_collection(
            name=collection, metadata={"hnsw:space": space}, embedding_function=None
        )

    def count(self) -> int:
        return self.collection.count()

    def existing_ids(self, ids: Sequence[str]) -> set:
        if not ids:
            return set()
        got = self.collection.get(ids=list(ids), include=[])
        return set(got["ids"])

    def add(
        self,
        ids: Sequence[str],
        embeddings: np.ndarray,
        documents: Sequence[str],
        metadatas: Sequence[Dict[str, Any]],
        batch_size: int = 1000,
    ) -> None:
        """Insert ``(p, E(p), Serialize(G_p))`` records -- Algorithm 1, line 9."""
        emb = np.asarray(embeddings, dtype=np.float32)
        for s in range(0, len(ids), batch_size):
            e = slice(s, s + batch_size)
            self.collection.upsert(
                ids=list(ids[e]),
                embeddings=emb[e].tolist(),
                documents=list(documents[e]),
                metadatas=[dict(m) for m in metadatas[e]],
            )

    def search(self, vec: np.ndarray, k: int) -> List[SearchHit]:
        """``DenseRetrieve(E(q'), I, k)`` -- Algorithm 2, line 6.

        Returns ``[(passage_id, distance, text, metadata)]`` nearest first.
        """
        res = self.collection.query(
            query_embeddings=[np.asarray(vec, dtype=np.float32).tolist()],
            n_results=int(k),
            include=["documents", "metadatas", "distances"],
        )
        hits = list(
            zip(res["ids"][0], res["distances"][0], res["documents"][0], res["metadatas"][0])
        )
        hits.sort(key=lambda h: h[1])
        return [(str(i), float(d), t, dict(m or {})) for i, d, t, m in hits]
