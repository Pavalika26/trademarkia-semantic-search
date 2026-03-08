"""
PART 2 — Fuzzy Clustering
=========================
Goal: Discover the *real* semantic structure of the corpus — which is messier
than the 20 provided labels — using soft (fuzzy) cluster assignments so that
every document receives a *distribution* over clusters, not a single label.

Key design decisions explained inline.

Usage (after running part1 first):
    python scripts/part2_fuzzy_clustering.py
"""

import pickle
import logging
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")   # headless — no display needed
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from scipy.special import softmax
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
log = logging.getLogger(__name__)

BASE_DIR   = Path(__file__).resolve().parent.parent
DATA_DIR   = BASE_DIR / "data"
PLOTS_DIR  = DATA_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# 1. LOAD EMBEDDING CACHE
# ══════════════════════════════════════════════════════════════════════════════

def load_cache() -> dict:
    path = DATA_DIR / "embeddings_cache.pkl"
    if not path.exists():
        raise FileNotFoundError("Run part1_embed_and_store.py first!")
    with open(path, "rb") as f:
        return pickle.load(f)


# ══════════════════════════════════════════════════════════════════════════════
# 2. CHOOSE NUMBER OF CLUSTERS  (justify with evidence)
# ══════════════════════════════════════════════════════════════════════════════

def find_optimal_k(embeddings: np.ndarray, k_range=range(10, 35, 5)) -> int:
    """
    Use silhouette score to pick K.

    Why NOT just use K=20 (the number of labels)?
    ──────────────────────────────────────────────
    The labels are editorial categories, not semantic clusters.  For example:
      • 'talk.politics.guns' and 'talk.politics.misc' share enormous semantic
        overlap — gun debate posts live in both.
      • 'sci.med' and 'sci.space' have distinct sub-topics (e.g. NASA missions
        vs. pharmaceutical debates) that K=20 collapses.
    We let the data tell us K via silhouette score.

    Silhouette score:
    ─────────────────
    Ranges [-1, +1].  Higher = clusters are dense and well-separated.
    We sample 5 000 docs (not all ~17k) for speed — silhouette is O(N²).

    Why MiniBatchKMeans?
    ────────────────────
    Standard KMeans on 17k × 384 floats is slow.  MiniBatch KMeans uses
    random mini-batches to update centroids, reducing time from ~O(N·K·I)
    to ~O(B·K·I) where B << N.  Quality loss is marginal for large N.
    """
    log.info("Evaluating silhouette scores for K in %s …", list(k_range))

    # Sample for speed
    rng      = np.random.default_rng(42)
    sample_n = min(5000, len(embeddings))
    idx      = rng.choice(len(embeddings), sample_n, replace=False)
    sample   = embeddings[idx]

    scores = {}
    for k in tqdm(k_range, desc="Silhouette sweep"):
        km = MiniBatchKMeans(n_clusters=k, random_state=42, n_init=5, batch_size=1024)
        labels = km.fit_predict(sample)
        scores[k] = silhouette_score(sample, labels, metric="cosine", sample_size=2000)
        log.info(f"  K={k:3d}  silhouette={scores[k]:.4f}")

    # Plot
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(list(scores.keys()), list(scores.values()), marker="o", color="steelblue")
    ax.set_xlabel("Number of clusters K")
    ax.set_ylabel("Silhouette score (cosine)")
    ax.set_title("Choosing K — silhouette analysis")
    ax.axvline(max(scores, key=scores.get), color="red", linestyle="--", label=f"Best K={max(scores, key=scores.get)}")
    ax.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "silhouette_scores.png", dpi=150)
    plt.close()
    log.info(f"Saved silhouette plot → {PLOTS_DIR / 'silhouette_scores.png'}")

    best_k = max(scores, key=scores.get)
    log.info(f"Best K = {best_k}  (silhouette={scores[best_k]:.4f})")
    return best_k


# ══════════════════════════════════════════════════════════════════════════════
# 3. FUZZY CLUSTER ASSIGNMENTS
# ══════════════════════════════════════════════════════════════════════════════

def fit_fuzzy_clusters(embeddings: np.ndarray, k: int):
    """
    Produce SOFT cluster memberships: for each document, a probability
    distribution over K clusters.

    Why fuzzy and not hard?
    ───────────────────────
    A post titled "Should assault rifles be banned?" belongs to:
      • firearms cluster  (~50 %)
      • politics cluster  (~40 %)
      • law/legal cluster (~10 %)
    Hard assignment (argmax) discards this rich multi-topic signal.
    Soft memberships let the cache (Part 3) do cluster-aware lookup.

    Method — distance-to-centroid softmax:
    ──────────────────────────────────────
    1. Fit KMeans to get K centroids.
    2. Compute cosine distance from each document to every centroid.
       dist[i, j] = 1 - cosine_sim(doc_i, centroid_j)
    3. Convert to membership probabilities via temperature-scaled softmax:
         p[i, j] = softmax(-dist[i, :] / T)[j]
       Temperature T controls "fuzziness":
         • T → 0 : hard assignment (all weight on closest centroid)
         • T → ∞ : uniform distribution (maximum uncertainty)
       We use T = 0.1 — empirically good for 384-dim embeddings.

    Alternative — Fuzzy C-Means:
    ─────────────────────────────
    True FCM minimises a fuzzified objective directly.  It's more principled
    but 5-10× slower and not in scikit-learn.  The softmax approximation
    gives near-identical results in practice for high-dim embeddings where
    centroids are already well-separated.
    """
    log.info(f"Fitting MiniBatchKMeans with K={k} …")
    km = MiniBatchKMeans(
        n_clusters=k,
        random_state=42,
        n_init=10,
        batch_size=2048,
        max_iter=300,
    )
    km.fit(embeddings)
    hard_labels = km.labels_   # shape (N,)
    centroids   = km.cluster_centers_   # shape (K, 384)

    log.info("Computing distance matrix (docs × centroids) …")
    # Cosine distance = 1 - dot product (embeddings are unit-norm from Part 1)
    # Shape: (N, K)
    dist_matrix = 1.0 - (embeddings @ centroids.T)
    dist_matrix = np.clip(dist_matrix, 0, 2)  # numerical safety

    # Temperature-scaled softmax over negative distances
    # Lower distance → higher negative → higher softmax probability
    T = 0.1
    soft_memberships = softmax(-dist_matrix / T, axis=1)  # shape (N, K)

    log.info(f"Fuzzy memberships shape: {soft_memberships.shape}")
    return km, hard_labels, soft_memberships, centroids


# ══════════════════════════════════════════════════════════════════════════════
# 4. CLUSTER ANALYSIS — convince a sceptical reader
# ══════════════════════════════════════════════════════════════════════════════

def analyse_clusters(
    km,
    hard_labels: np.ndarray,
    soft_memberships: np.ndarray,
    texts: list[str],
    categories: list[int],
    category_names: list[str],
    k: int,
):
    """
    Three analyses:
    A) Top terms per cluster  → semantic label
    B) Boundary documents     → high-entropy memberships
    C) 2-D PCA scatter        → visual inspection
    """
    log.info("=== CLUSTER ANALYSIS ===")

    # ── A) Top words per cluster ──────────────────────────────────────────────
    # Collect all texts per cluster, then find the most frequent meaningful words
    from collections import Counter
    import re

    STOPWORDS_EXTRA = {
        "the","a","an","and","or","but","in","on","at","to","for","of","with",
        "is","was","are","were","be","been","has","have","had","do","does","did",
        "it","this","that","they","he","she","we","you","i","my","your","not",
        "from","by","as","so","if","up","out","about","would","could","should",
        "just","also","one","will","more","can","all","than","what","which",
        "its","their","our","when","there","been","into","some","no","then",
    }

    log.info("\n--- Top words per cluster ---")
    cluster_top_words = {}
    for c in range(k):
        mask        = hard_labels == c
        cluster_txts = [texts[i] for i in range(len(texts)) if mask[i]]
        words = []
        for t in cluster_txts[:500]:   # sample for speed
            words.extend(re.findall(r'[a-z]{4,}', t))
        counter = Counter(w for w in words if w not in STOPWORDS_EXTRA)
        top_words = [w for w, _ in counter.most_common(8)]
        cluster_top_words[c] = top_words
        log.info(f"  Cluster {c:2d} ({mask.sum():5d} docs): {', '.join(top_words)}")

    # ── B) Boundary / uncertain documents ─────────────────────────────────────
    # Entropy of membership distribution — high entropy = uncertain = boundary
    entropy = -np.sum(soft_memberships * np.log(soft_memberships + 1e-9), axis=1)
    max_entropy  = np.log(k)   # entropy of uniform distribution
    norm_entropy = entropy / max_entropy   # 0 = hard assignment, 1 = maximally fuzzy

    log.info(f"\n--- Distribution of normalised entropy ---")
    for thresh, label in [(0.3, "mostly hard"), (0.6, "moderate fuzzy"), (1.0, "very uncertain")]:
        frac = (norm_entropy < thresh).mean()
        log.info(f"  < {thresh:.1f}: {frac*100:.1f}% of documents")

    # Print 5 most boundary documents
    log.info("\n--- Most uncertain (boundary) documents ---")
    most_uncertain = np.argsort(norm_entropy)[-5:][::-1]
    for i in most_uncertain:
        top2_clusters = np.argsort(soft_memberships[i])[-2:][::-1]
        log.info(
            f"  doc {i}  entropy={norm_entropy[i]:.3f}"
            f"  top clusters: {top2_clusters[0]} ({soft_memberships[i, top2_clusters[0]]:.2f})"
            f" + {top2_clusters[1]} ({soft_memberships[i, top2_clusters[1]]:.2f})"
            f"\n    text snippet: {texts[i][:120]} …"
        )

    # ── C) PCA scatter plot ───────────────────────────────────────────────────
    log.info("\nGenerating 2-D PCA scatter …")
    rng      = np.random.default_rng(0)
    sample_n = min(3000, len(texts))
    idx      = rng.choice(len(texts), sample_n, replace=False)

    from sklearn.decomposition import PCA
    pca = PCA(n_components=2, random_state=42)

    # Load embeddings for scatter (passed via cache)
    # We'll re-derive from hard_labels here for plotting
    sample_labels = hard_labels[idx]

    # We need actual embeddings for PCA — reload from cache
    with open(DATA_DIR / "embeddings_cache.pkl", "rb") as f:
        cache = pickle.load(f)
    emb_sample = cache["embeddings"][idx]
    coords     = pca.fit_transform(emb_sample)

    fig, ax = plt.subplots(figsize=(12, 8))
    sc = ax.scatter(
        coords[:, 0], coords[:, 1],
        c=sample_labels, cmap="tab20",
        alpha=0.4, s=8,
    )
    ax.set_title(f"2-D PCA of document embeddings (K={k} clusters, n={sample_n})")
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    plt.colorbar(sc, ax=ax, label="Cluster ID")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "cluster_scatter.png", dpi=150)
    plt.close()
    log.info(f"Saved PCA scatter → {PLOTS_DIR / 'cluster_scatter.png'}")

    return cluster_top_words, norm_entropy


# ══════════════════════════════════════════════════════════════════════════════
# 5. SAVE CLUSTERING RESULTS
# ══════════════════════════════════════════════════════════════════════════════

def save_cluster_results(km, hard_labels, soft_memberships, k, cluster_top_words):
    out = {
        "km":                km,
        "hard_labels":       hard_labels,
        "soft_memberships":  soft_memberships,
        "k":                 k,
        "cluster_top_words": cluster_top_words,
        "centroids":         km.cluster_centers_,
    }
    path = DATA_DIR / "cluster_results.pkl"
    with open(path, "wb") as f:
        pickle.dump(out, f)
    log.info(f"Saved cluster results → {path}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    cache          = load_cache()
    embeddings     = cache["embeddings"]
    texts          = cache["texts"]
    categories     = cache["categories"]
    category_names = cache["category_names"]

    # Step 1: find best K
    best_k = find_optimal_k(embeddings, k_range=range(10, 35, 5))

    # Step 2: fuzzy clustering
    km, hard_labels, soft_memberships, centroids = fit_fuzzy_clusters(embeddings, best_k)

    # Step 3: analysis
    cluster_top_words, norm_entropy = analyse_clusters(
        km, hard_labels, soft_memberships,
        texts, categories, category_names, best_k,
    )

    # Step 4: save
    save_cluster_results(km, hard_labels, soft_memberships, best_k, cluster_top_words)
    log.info("✅  Part 2 complete — fuzzy clusters ready.")


if __name__ == "__main__":
    main()
