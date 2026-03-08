"""
PART 3 — Semantic Cache (built from first principles)
======================================================
No Redis, no Memcached, no caching library.  Every line here is hand-written.

Design Overview:
────────────────
A traditional exact-match cache stores  query_string → result.
A semantic cache stores  query_vector → result  and returns a cached result
when a NEW query is *similar enough* to a previously seen query.

"Similar enough" = cosine similarity ≥ THRESHOLD   (the tunable parameter)

Cluster-aware lookup efficiency:
─────────────────────────────────
Naïve approach: compare every new query against ALL N cached entries → O(N)
Our approach:
  1. Assign the new query to its dominant cluster (argmax of soft membership)
  2. Only compare against cached entries in THAT cluster → O(N/K) average
  This gives K-fold speedup — critical when cache grows to thousands of entries.

Data structure:
───────────────
  _store: dict[cluster_id → list[CacheEntry]]
    Each CacheEntry holds: original_query, embedding, result, dominant_cluster
  _stats: simple counters

Threshold exploration:
──────────────────────
THRESHOLD is the single most important tuning knob.  The docstring of
`SemanticCache.query` explains what different values reveal about the system.

Usage:
    cache = SemanticCache(threshold=0.85)
    result = cache.lookup(query_embedding, dominant_cluster)
    if result is None:
        result = expensive_compute(query)
        cache.store(query_text, query_embedding, result, dominant_cluster)
"""

from __future__ import annotations

import time
import threading
from dataclasses import dataclass, field
from typing import Optional
import numpy as np


# ══════════════════════════════════════════════════════════════════════════════
# DATA STRUCTURES
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class CacheEntry:
    """
    One record in the semantic cache.

    Fields:
        query_text       : original natural-language query (for the API response)
        embedding        : unit-norm float32 vector (384-dim)
        result           : the computed answer string
        dominant_cluster : argmax of soft membership — used for bucket lookup
        timestamp        : unix time of insertion (useful for future TTL feature)
        soft_memberships : full distribution over K clusters (optional, richer routing)
    """
    query_text:        str
    embedding:         np.ndarray
    result:            str
    dominant_cluster:  int
    timestamp:         float = field(default_factory=time.time)
    soft_memberships:  Optional[np.ndarray] = None


# ══════════════════════════════════════════════════════════════════════════════
# SEMANTIC CACHE
# ══════════════════════════════════════════════════════════════════════════════

class SemanticCache:
    """
    Cluster-partitioned semantic cache.

    Parameters
    ──────────
    threshold : float in (0, 1]
        Cosine similarity cutoff for a cache HIT.
        The MOST IMPORTANT tuning parameter.  Here's what different values reveal:

        ─────────────────────────────────────────────────────────────────────
        threshold = 0.70  (LOOSE)
        ─────────────────────────────────────────────────────────────────────
        Matches queries that share broad topic but may differ in specifics.
        "Which planets are habitable?" hits cache for "What planets can humans live on?"
        But also incorrectly: "Is Mars colonisable?" ← might hit "Is Earth special?"
        Behaviour: high hit rate, but results can be semantically off.
        Reveals: how broad/coarse the embedding space is around a topic.

        ─────────────────────────────────────────────────────────────────────
        threshold = 0.85  (BALANCED — our default)
        ─────────────────────────────────────────────────────────────────────
        Matches paraphrases and rephrasing of the same intent.
        "guns legal" hits cache for "which firearms are permitted"
        Does NOT hit cache for "what is the NRA's position"
        Behaviour: reasonable hit rate in production; safe for most use cases.
        Reveals: how tight semantic clusters are around a specific intent.

        ─────────────────────────────────────────────────────────────────────
        threshold = 0.95  (STRICT)
        ─────────────────────────────────────────────────────────────────────
        Near-identical phrasing required.
        "what is quantum computing" barely hits "what is quantum computing?"
        Almost every query is a miss.
        Behaviour: cache rarely helps; basically degrades to no-cache.
        Reveals: the embedding model's sensitivity to minor wording changes.
        ─────────────────────────────────────────────────────────────────────

    n_clusters : int
        Must match the K from Part 2.  Used to initialise the cluster buckets.

    max_per_cluster : int
        Soft cap on entries per cluster bucket.  When exceeded, the oldest
        entry is evicted (LRU-lite).  Prevents memory unbounded growth.
    """

    def __init__(
        self,
        threshold: float = 0.85,
        n_clusters: int = 20,
        max_per_cluster: int = 200,
    ):
        if not 0.0 < threshold <= 1.0:
            raise ValueError("threshold must be in (0, 1]")

        self.threshold       = threshold
        self.n_clusters      = n_clusters
        self.max_per_cluster = max_per_cluster

        # ── Core store: cluster_id → list of CacheEntry ──────────────────
        # We use a plain dict of lists — nothing exotic.
        # Each cluster bucket is a list; we scan it linearly.
        # Average lookup cost = O(max_per_cluster) — bounded and fast.
        self._store: dict[int, list[CacheEntry]] = {
            c: [] for c in range(n_clusters)
        }

        # ── Stats ─────────────────────────────────────────────────────────
        self._hit_count:   int = 0
        self._miss_count:  int = 0

        # ── Thread safety ─────────────────────────────────────────────────
        # FastAPI may handle concurrent requests; a lock prevents race conditions
        # on shared state (_store, _hit_count, _miss_count).
        self._lock = threading.Lock()

    # ──────────────────────────────────────────────────────────────────────────
    # PUBLIC INTERFACE
    # ──────────────────────────────────────────────────────────────────────────

    def lookup(
        self,
        query_embedding: np.ndarray,
        dominant_cluster: int,
    ) -> Optional[tuple[CacheEntry, float]]:
        """
        Search the cache for a sufficiently similar cached query.

        Returns (best_entry, similarity_score) on HIT, None on MISS.

        Algorithm:
        1. Get the bucket for `dominant_cluster`.
        2. Compute cosine similarity between query_embedding and each stored
           embedding in that bucket.
           cosine_sim = dot(q, e)  since both are unit-norm (from SentenceTransformer).
        3. If max(sim) >= threshold → HIT; return that entry.

        Multi-cluster search (soft membership extension):
        We ONLY search the dominant cluster bucket.  A richer approach would
        search the top-2 clusters weighted by membership probability, but the
        gain is marginal when embeddings are well-separated and adds complexity.
        """
        with self._lock:
            bucket = self._store.get(dominant_cluster, [])
            if not bucket:
                self._miss_count += 1
                return None

            # Batch cosine similarity: shape (len(bucket),)
            stored_embs = np.stack([e.embedding for e in bucket])   # (M, 384)
            sims        = stored_embs @ query_embedding              # (M,)

            best_idx  = int(np.argmax(sims))
            best_sim  = float(sims[best_idx])

            if best_sim >= self.threshold:
                self._hit_count += 1
                return bucket[best_idx], best_sim
            else:
                self._miss_count += 1
                return None

    def store(
        self,
        query_text:        str,
        query_embedding:   np.ndarray,
        result:            str,
        dominant_cluster:  int,
        soft_memberships:  Optional[np.ndarray] = None,
    ) -> None:
        """
        Insert a new entry into the cache.

        Eviction policy:
        When a bucket exceeds max_per_cluster, we drop the OLDEST entry
        (FIFO eviction).  Rationale: older queries are more likely to be stale
        or superseded by more recent paraphrases of the same intent.
        """
        entry = CacheEntry(
            query_text=query_text,
            embedding=query_embedding.astype(np.float32),
            result=result,
            dominant_cluster=dominant_cluster,
            soft_memberships=soft_memberships,
        )
        with self._lock:
            bucket = self._store[dominant_cluster]
            bucket.append(entry)
            # Evict oldest if over cap
            if len(bucket) > self.max_per_cluster:
                bucket.pop(0)

    def flush(self) -> None:
        """Clear all entries and reset statistics."""
        with self._lock:
            for c in self._store:
                self._store[c] = []
            self._hit_count  = 0
            self._miss_count = 0

    # ──────────────────────────────────────────────────────────────────────────
    # STATS
    # ──────────────────────────────────────────────────────────────────────────

    @property
    def total_entries(self) -> int:
        return sum(len(b) for b in self._store.values())

    @property
    def hit_count(self) -> int:
        return self._hit_count

    @property
    def miss_count(self) -> int:
        return self._miss_count

    @property
    def hit_rate(self) -> float:
        total = self._hit_count + self._miss_count
        return round(self._hit_count / total, 4) if total > 0 else 0.0

    def stats(self) -> dict:
        return {
            "total_entries": self.total_entries,
            "hit_count":     self._hit_count,
            "miss_count":    self._miss_count,
            "hit_rate":      self.hit_rate,
        }

    # ──────────────────────────────────────────────────────────────────────────
    # THRESHOLD EXPLORATION (for analysis / documentation)
    # ──────────────────────────────────────────────────────────────────────────

    def simulate_threshold_sweep(
        self,
        probe_embedding: np.ndarray,
        dominant_cluster: int,
        thresholds: list[float] | None = None,
    ) -> dict[float, bool]:
        """
        Given a probe query, show which thresholds would result in a HIT.
        Useful for understanding system behaviour without changing global state.
        """
        if thresholds is None:
            thresholds = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95]

        bucket = self._store.get(dominant_cluster, [])
        if not bucket:
            return {t: False for t in thresholds}

        stored_embs = np.stack([e.embedding for e in bucket])
        sims        = stored_embs @ probe_embedding
        best_sim    = float(np.max(sims))

        return {t: (best_sim >= t) for t in thresholds}
