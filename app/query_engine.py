"""
Query Engine
============
Ties together:
  • SentenceTransformer (embed an incoming query)
  • ChromaDB collection (retrieve relevant documents)
  • Fuzzy cluster model (assign cluster membership to query)
  • SemanticCache (check / store results)

This module is imported by the FastAPI app (main.py) and initialised once
at startup.  It holds all heavy objects in memory so they don't reload per
request.
"""

from __future__ import annotations

import pickle
import logging
from pathlib import Path
from typing import Optional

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

COLLECTION_NAME = "newsgroups"
EMBED_MODEL     = "all-MiniLM-L6-v2"
TOP_K_RESULTS   = 5     # number of similar documents to retrieve per query
CACHE_THRESHOLD = 0.85  # see SemanticCache docstring for threshold discussion


class QueryEngine:
    """
    Stateful query engine.  Instantiated once at API startup.

    Attributes:
        model      : SentenceTransformer for embedding queries
        collection : ChromaDB collection for retrieval
        km         : KMeans model from Part 2 (for cluster assignment)
        cache      : SemanticCache instance
        k          : number of clusters
    """

    def __init__(self):
        log.info("Initialising QueryEngine …")
        self.model      = self._load_embedding_model()
        self.collection = self._load_chromadb()
        self.km, self.k = self._load_cluster_model()
        self.cache      = SemanticCache(
            threshold=CACHE_THRESHOLD,
            n_clusters=self.k,
        )
        log.info("QueryEngine ready.")

    # ──────────────────────────────────────────────────────────────────────────
    # INIT HELPERS
    # ──────────────────────────────────────────────────────────────────────────

    def _load_embedding_model(self) -> SentenceTransformer:
        log.info(f"Loading embedding model: {EMBED_MODEL}")
        return SentenceTransformer(EMBED_MODEL)

    def _load_chromadb(self) -> chromadb.Collection:
        if not CHROMA_DIR.exists():
            raise RuntimeError(
                "ChromaDB not found. Run  python scripts/part1_embed_and_store.py  first."
            )
        client = chromadb.PersistentClient(
            path=str(CHROMA_DIR),
            settings=Settings(anonymized_telemetry=False),
        )
        collection = client.get_collection(COLLECTION_NAME)
        log.info(f"Loaded ChromaDB collection '{COLLECTION_NAME}' ({collection.count()} docs)")
        return collection

    def _load_cluster_model(self) -> tuple:
        path = DATA_DIR / "cluster_results.pkl"
        if not path.exists():
            raise RuntimeError(
                "Cluster model not found. Run  python scripts/part2_fuzzy_clustering.py  first."
            )
        with open(path, "rb") as f:
            data = pickle.load(f)
        log.info(f"Loaded cluster model  K={data['k']}")
        return data["km"], data["k"]

    # ──────────────────────────────────────────────────────────────────────────
    # CORE QUERY PIPELINE
    # ──────────────────────────────────────────────────────────────────────────

    def embed_query(self, query_text: str) -> np.ndarray:
        """
        Embed a query string → unit-norm 384-dim vector.
        normalize_embeddings=True ensures cosine_sim = dot product.
        """
        vec = self.model.encode(
            [query_text],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vec[0].astype(np.float32)

    def get_cluster_membership(self, embedding: np.ndarray) -> tuple[int, np.ndarray]:
        """
        Assign soft cluster memberships to a query embedding.

        Returns:
            dominant_cluster : argmax cluster id
            soft_memberships : probability distribution over K clusters
        """
        centroids    = self.km.cluster_centers_          # (K, 384)
        dist         = 1.0 - (embedding @ centroids.T)   # (K,)
        soft         = softmax(-dist / 0.1)              # temperature=0.1
        dominant     = int(np.argmax(soft))
        return dominant, soft.astype(np.float32)

    def retrieve_documents(self, embedding: np.ndarray) -> str:
        """
        Query ChromaDB for the TOP_K_RESULTS most similar documents.
        Returns a formatted string summary — this is the "result" we cache.
        """
        results = self.collection.query(
            query_embeddings=[embedding.tolist()],
            n_results=TOP_K_RESULTS,
            include=["documents", "metadatas", "distances"],
        )

        docs      = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        lines = [f"Top {TOP_K_RESULTS} semantically similar documents:\n"]
        for rank, (doc, meta, dist) in enumerate(zip(docs, metadatas, distances), 1):
            sim = round(1.0 - dist, 4)   # convert cosine distance → similarity
            snippet = doc[:200].replace("\n", " ")
            lines.append(
                f"[{rank}] similarity={sim}  category={meta.get('category_name','?')}\n"
                f"    {snippet}…\n"
            )
        return "\n".join(lines)

    def process_query(self, query_text: str) -> dict:
        """
        Full pipeline:
          1. Embed the query
          2. Assign cluster membership
          3. Check semantic cache
             a. HIT  → return cached result
             b. MISS → retrieve from ChromaDB, store in cache, return

        Returns a dict matching the API response schema.
        """
        # Step 1: embed
        embedding = self.embed_query(query_text)

        # Step 2: cluster assignment
        dominant_cluster, soft_memberships = self.get_cluster_membership(embedding)

        # Step 3: cache lookup
        cache_result = self.cache.lookup(embedding, dominant_cluster)

        if cache_result is not None:
            # ── CACHE HIT ──────────────────────────────────────────────────
            entry, sim_score = cache_result
            return {
                "query":            query_text,
                "cache_hit":        True,
                "matched_query":    entry.query_text,
                "similarity_score": round(sim_score, 4),
                "result":           entry.result,
                "dominant_cluster": dominant_cluster,
            }
        else:
            # ── CACHE MISS: compute + store ────────────────────────────────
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
