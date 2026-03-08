"""
PART 1 — Embedding & Vector Database Setup
==========================================
Goal: Load the 20 Newsgroups dataset, clean it intelligently, embed each
document into a dense vector, and persist everything in ChromaDB for
downstream semantic search and clustering.

Run this ONCE before starting the API.  It will save a ChromaDB collection
to  ./data/chroma_db/   that the API and clustering scripts read from.

Usage:
    python scripts/part1_embed_and_store.py
"""

import os
import re
import pickle
import logging
from pathlib import Path

import nltk
import numpy as np
from tqdm import tqdm
from sklearn.datasets import fetch_20newsgroups
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings

# ── Logging setup ──────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
log = logging.getLogger(__name__)

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent.parent
DATA_DIR   = BASE_DIR / "data"
CHROMA_DIR = DATA_DIR / "chroma_db"
DATA_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

# ── Constants ──────────────────────────────────────────────────────────────
COLLECTION_NAME = "newsgroups"
EMBED_MODEL     = "all-MiniLM-L6-v2"   # 384-dim, ~80 MB, fast on CPU
BATCH_SIZE      = 64                    # embed 64 docs at a time → memory-safe
MAX_TOKENS      = 256                   # truncate very long docs (transformer limit)


# ══════════════════════════════════════════════════════════════════════════════
# 1. DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════

def load_raw_data():
    """
    Fetch the 20 Newsgroups dataset via scikit-learn's built-in loader.

    Design choice — subset='all':
        We use ALL splits (train + test) because we are not training a
        classifier; we're building a retrieval index.  More documents = richer
        semantic coverage in the vector store.

    Design choice — remove headers, footers, quotes:
        • headers  : contain newsgroup names which would trivially leak the
                     label into the embedding, making clusters artificially clean.
        • footers  : signature blocks add noise with no semantic value.
        • quotes   : replied-to messages duplicate content and confuse topic
                     boundaries (a reply about cars in the politics group would
                     drag its embedding toward auto topics).
    """
    log.info("Fetching 20 Newsgroups dataset …")
    dataset = fetch_20newsgroups(
        subset="all",
        remove=("headers", "footers", "quotes"),
        shuffle=True,
        random_state=42,
    )
    log.info(f"Loaded {len(dataset.data)} documents across {len(dataset.target_names)} categories")
    return dataset


# ══════════════════════════════════════════════════════════════════════════════
# 2. TEXT CLEANING
# ══════════════════════════════════════════════════════════════════════════════

# Download NLTK stopwords once
nltk.download("stopwords", quiet=True)
from nltk.corpus import stopwords
STOPWORDS = set(stopwords.words("english"))


def clean_text(text: str) -> str | None:
    """
    Clean a single newsgroup document.  Returns None if the doc is too short
    to be meaningful (we'll drop those entirely).

    Cleaning decisions explained:
    ─────────────────────────────
    1. Lowercase          : normalise surface form; 'NASA' == 'nasa' semantically.
    2. Strip email addrs  : e.g. user@host.com → noise, not semantics.
    3. Strip URLs         : same reason.
    4. Strip non-ASCII    : encoding artefacts appear as \\x-sequences.
    5. Strip punctuation  : retains meaning-bearing tokens only.
    6. Collapse whitespace: tidy up after the above.
    7. Min-length filter  : docs < 20 words after cleaning carry almost no
                            semantic signal and skew cluster centroids.

    NOT done:
    • We do NOT remove stopwords before embedding.  Transformers handle them
      natively; removing them can actually hurt sentence-level embeddings by
      breaking grammatical context the attention layers rely on.
    • We do NOT stem/lemmatise — again, the embedding model handles morphology.
    """
    if not isinstance(text, str):
        return None

    text = text.lower()
    text = re.sub(r'\S+@\S+', ' ', text)           # remove email addresses
    text = re.sub(r'http\S+|www\.\S+', ' ', text)  # remove URLs
    text = re.sub(r'[^\x00-\x7F]+', ' ', text)     # remove non-ASCII
    text = re.sub(r'[^a-z0-9\s]', ' ', text)       # remove punctuation
    text = re.sub(r'\s+', ' ', text).strip()        # collapse whitespace

    words = text.split()
    if len(words) < 20:
        # Document is too short — likely a stub or entirely composed of noise
        return None

    # Truncate to MAX_TOKENS words (not sub-word tokens, but close enough for
    # our purposes; the embedding model will further truncate to 256 sub-tokens)
    return " ".join(words[:MAX_TOKENS])


def build_clean_corpus(dataset) -> tuple[list[str], list[str], list[int]]:
    """
    Apply clean_text to every document, dropping any that are too short.
    Returns parallel lists: (clean_texts, doc_ids, category_indices).
    """
    log.info("Cleaning corpus …")
    clean_texts, doc_ids, categories = [], [], []

    for idx, (raw, cat_idx) in enumerate(zip(dataset.data, dataset.target)):
        cleaned = clean_text(raw)
        if cleaned is not None:
            clean_texts.append(cleaned)
            doc_ids.append(f"doc_{idx:05d}")   # stable string ID for ChromaDB
            categories.append(int(cat_idx))

    dropped = len(dataset.data) - len(clean_texts)
    log.info(f"Kept {len(clean_texts)} documents  (dropped {dropped} too-short docs)")
    return clean_texts, doc_ids, categories


# ══════════════════════════════════════════════════════════════════════════════
# 3. EMBEDDING
# ══════════════════════════════════════════════════════════════════════════════

def embed_corpus(texts: list[str]) -> np.ndarray:
    """
    Convert texts → 384-dim float32 vectors using all-MiniLM-L6-v2.

    Model choice rationale:
    ───────────────────────
    • all-MiniLM-L6-v2 is a distilled MiniLM fine-tuned on 1B sentence pairs
      for semantic textual similarity (STS).  It achieves ~80 % of BERT-large
      quality at 5× the speed and 6× smaller size.
    • Alternatives considered:
        – all-mpnet-base-v2  : higher quality but 3× slower — overkill for news
        – text-embedding-3-small (OpenAI): requires API key + costs money
        – TF-IDF vectors     : no semantic generalisation; "gun" ≠ "firearm"
    • 384 dimensions is a sweet spot: expressive but memory-efficient in Chroma.

    Batching: we embed BATCH_SIZE docs at a time to avoid OOM on CPU.
    normalize_embeddings=True: ensures cosine similarity == dot product,
    which is what ChromaDB's HNSW index optimises.
    """
    log.info(f"Loading embedding model: {EMBED_MODEL} …")
    model = SentenceTransformer(EMBED_MODEL)

    log.info(f"Embedding {len(texts)} documents in batches of {BATCH_SIZE} …")
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,   # unit-norm → cosine sim = dot product
        show_progress_bar=True,
    )
    log.info(f"Embedding matrix shape: {embeddings.shape}")  # (N, 384)
    return embeddings.astype(np.float32)


# ══════════════════════════════════════════════════════════════════════════════
# 4. VECTOR DATABASE (ChromaDB)
# ══════════════════════════════════════════════════════════════════════════════

def store_in_chromadb(
    texts: list[str],
    doc_ids: list[str],
    categories: list[int],
    embeddings: np.ndarray,
    category_names: list[str],
) -> chromadb.Collection:
    """
    Persist documents + embeddings + metadata into a local ChromaDB collection.

    ChromaDB choice rationale:
    ──────────────────────────
    • File-backed (no server process needed) — just a directory on disk.
    • Built-in HNSW index for approximate nearest-neighbour search (O(log N)).
    • Supports metadata filtering (we store category labels for later use).
    • Alternative FAISS: faster at scale but requires manual serialisation and
      has no built-in metadata store.  ChromaDB is the better fit here.

    We store in batches of 500 because ChromaDB's SQLite backend has a
    default page limit per transaction.
    """
    log.info("Initialising ChromaDB …")
    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR),
        settings=Settings(anonymized_telemetry=False),
    )

    # Delete existing collection so re-runs start fresh
    try:
        client.delete_collection(COLLECTION_NAME)
        log.info("Deleted existing collection")
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        # cosine distance = 1 - cosine_similarity; lower = more similar
        metadata={"hnsw:space": "cosine"},
    )

    INSERT_BATCH = 500
    total = len(texts)
    log.info(f"Inserting {total} documents into ChromaDB …")

    for start in tqdm(range(0, total, INSERT_BATCH), desc="ChromaDB insert"):
        end = min(start + INSERT_BATCH, total)
        collection.add(
            ids=doc_ids[start:end],
            embeddings=embeddings[start:end].tolist(),
            documents=texts[start:end],
            metadatas=[
                {
                    "category_idx": categories[i],
                    "category_name": category_names[categories[i]],
                }
                for i in range(start, end)
            ],
        )

    log.info(f"ChromaDB collection '{COLLECTION_NAME}' has {collection.count()} entries")
    return collection


# ══════════════════════════════════════════════════════════════════════════════
# 5. SAVE EMBEDDINGS FOR CLUSTERING (Part 2)
# ══════════════════════════════════════════════════════════════════════════════

def save_embeddings_cache(embeddings, texts, doc_ids, categories, category_names):
    """
    Pickle the embedding matrix and metadata so Part 2 (clustering) doesn't
    need to re-embed the entire corpus — that would take minutes every run.
    """
    cache_path = DATA_DIR / "embeddings_cache.pkl"
    with open(cache_path, "wb") as f:
        pickle.dump({
            "embeddings":      embeddings,
            "texts":           texts,
            "doc_ids":         doc_ids,
            "categories":      categories,
            "category_names":  category_names,
        }, f)
    log.info(f"Saved embedding cache → {cache_path}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    dataset                           = load_raw_data()
    texts, doc_ids, categories        = build_clean_corpus(dataset)
    embeddings                        = embed_corpus(texts)
    store_in_chromadb(texts, doc_ids, categories, embeddings, dataset.target_names)
    save_embeddings_cache(embeddings, texts, doc_ids, categories, list(dataset.target_names))
    log.info("✅  Part 1 complete — vector store ready.")


if __name__ == "__main__":
    main()
