"""
Query Engine
============
FIX: Search TOP-3 cluster buckets instead of just dominant cluster.
This solves similar queries landing in different dominant clusters.
"""

from __future__ import annotations

import pickle
import logging
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from scipy.special import softmax
import chromadb
from chromadb.config import Settings

from app.semantic_cache import SemanticCache

log = logging.getLogger(__name__)

BASE_DIR   = Path(__file__).resolve().parent.parent
DATA_DIR   = BASE_DIR / "data"
CHROMA_DIR = DATA_DIR / "chroma_db"

COLLECTION_NAME  = "newsgroups"
EMBED_MODEL      = "all-MiniLM-L6-v2"
TOP_K_RESULTS    = 5
CACHE_THRESHOLD  = 0.75   # lowered: better paraphrase matching
TOP_N_CLUSTERS   = 3      # search top-3 buckets, not just dominant


class QueryEngine:
    def __init__(self):
        log.info("Initialising QueryEngine ...")
        self.model      = self._load_embedding_model()
        self.collection = self._load_chromadb()
        self.km, self.k = self._load_cluster_model()
        self.cache      = SemanticCache(threshold=CACHE_THRESHOLD, n_clusters=self.k)
        log.info("QueryEngine ready.")

    def _load_embedding_model(self):
        log.info(f"Loading embedding model: {EMBED_MODEL}")
        return SentenceTransformer(EMBED_MODEL)

    def _load_chromadb(self):
        if not CHROMA_DIR.exists():
            raise RuntimeError("ChromaDB not found. Run part1 script first.")
        client = chromadb.PersistentClient(
            path=str(CHROMA_DIR),
            settings=Settings(anonymized_telemetry=False),
        )
        collection = client.get_collection(COLLECTION_NAME)
        log.info(f"Loaded ChromaDB '{COLLECTION_NAME}' ({collection.count()} docs)")
        return collection

    def _load_cluster_model(self):
        path = DATA_DIR / "cluster_results.pkl"
        if not path.exists():
            raise RuntimeError("Cluster model not found. Run part2 script first.")
        with open(path, "rb") as f:
            data = pickle.load(f)
        log.info(f"Loaded cluster model K={data['k']}")
        return data["km"], data["k"]

    def embed_query(self, query_text: str) -> np.ndarray:
        vec = self.model.encode([query_text], normalize_embeddings=True, show_progress_bar=False)
        return vec[0].astype(np.float32)

    def get_cluster_membership(self, embedding: np.ndarray):
        centroids = self.km.cluster_centers_
        dist      = 1.0 - (embedding @ centroids.T)
        soft      = softmax(-dist / 0.1)
        dominant  = int(np.argmax(soft))
        return dominant, soft.astype(np.float32)

    def retrieve_documents(self, embedding: np.ndarray) -> str:
        results   = self.collection.query(
            query_embeddings=[embedding.tolist()],
            n_results=TOP_K_RESULTS,
            include=["documents", "metadatas", "distances"],
        )
        docs      = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        lines = [f"Top {TOP_K_RESULTS} semantically similar documents:\n"]
        for rank, (doc, meta, dist) in enumerate(zip(docs, metadatas, distances), 1):
            sim     = round(1.0 - dist, 4)
            snippet = doc[:200].replace("\n", " ")
            lines.append(
                f"[{rank}] similarity={sim}  category={meta.get('category_name','?')}\n"
                f"    {snippet}...\n"
            )
        return "\n".join(lines)

    def process_query(self, query_text: str) -> dict:
        """
        Multi-cluster cache lookup:
        Search TOP_N_CLUSTERS buckets (by soft membership probability).
        This catches semantically similar queries that land in adjacent clusters.
        We still STORE only in the dominant cluster.
        """
        # Embed
        embedding = self.embed_query(query_text)

        # Soft membership over all K clusters
        dominant_cluster, soft_memberships = self.get_cluster_membership(embedding)

        # Top-N cluster IDs by membership score
        top_clusters = np.argsort(soft_memberships)[::-1][:TOP_N_CLUSTERS].tolist()

        # Search cache across top-N buckets, pick best match
        best_entry = None
        best_sim   = -1.0

        for cluster_id in top_clusters:
            result = self.cache.lookup(embedding, cluster_id)
            if result is not None:
                entry, sim = result
                if sim > best_sim:
                    best_sim   = sim
                    best_entry = entry

        if best_entry is not None:
            return {
                "query":            query_text,
                "cache_hit":        True,
                "matched_query":    best_entry.query_text,
                "similarity_score": round(best_sim, 4),
                "result":           best_entry.result,
                "dominant_cluster": dominant_cluster,
            }
        else:
            result_text = self.retrieve_documents(embedding)
            self.cache.store(
                query_text=query_text,
                query_embedding=embedding,
                result=result_text,
                dominant_cluster=dominant_cluster,
                soft_memberships=soft_memberships,
            )
            return {
                "query":            query_text,
                "cache_hit":        False,
                "matched_query":    None,
                "similarity_score": None,
                "result":           result_text,
                "dominant_cluster": dominant_cluster,
            }
