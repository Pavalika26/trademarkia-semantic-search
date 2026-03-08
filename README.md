# Semantic Search API — Trademarkia AI/ML Engineer Task

A lightweight semantic search system over the **20 Newsgroups** corpus with:
- Vector embeddings stored in **ChromaDB**
- **Fuzzy clustering** (soft K-Means) to discover semantic structure
- A hand-written **semantic cache** (no Redis/Memcached)
- A **FastAPI** service exposing the cache as a live API

---

## Architecture at a Glance

```
User query (text)
      │
      ▼
SentenceTransformer  ──► 384-dim unit-norm vector
      │
      ▼
Cluster assignment   ──► dominant_cluster (+ soft membership over K clusters)
      │
      ▼
SemanticCache.lookup()
      │
   HIT ─────────────────────────────────► return cached result
      │
   MISS
      │
      ▼
ChromaDB.query()     ──► top-5 similar documents
      │
      ▼
SemanticCache.store()
      │
      ▼
return result to user
```

---

## Project Structure

```
trademarkia_project/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI endpoints (Part 4)
│   ├── query_engine.py      # ties everything together
│   └── semantic_cache.py    # hand-written cache (Part 3)
├── scripts/
│   ├── part1_embed_and_store.py    # data ingestion + ChromaDB setup
│   └── part2_fuzzy_clustering.py  # fuzzy clustering analysis
├── data/                    # created by the scripts (gitignored)
│   ├── chroma_db/           # ChromaDB on-disk collection
│   ├── embeddings_cache.pkl # pre-computed embeddings
│   ├── cluster_results.pkl  # KMeans model + soft memberships
│   └── plots/               # silhouette + PCA scatter plots
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── README.md
```

---

## Setup & Run (Local — No Docker)

### Step 1 — Check your Python version

```bash
python --version    # should be 3.10 or higher
```

### Step 2 — Create a virtual environment

```bash
# Navigate to the project folder first
cd trademarkia_project

# Create the venv
python -m venv venv

# Activate it
# On Mac/Linux:
source venv/bin/activate

# On Windows:
venv\Scripts\activate
```

You should see `(venv)` at the start of your terminal prompt.

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

This will download ~500 MB (mainly PyTorch + the embedding model).  
Grab a coffee ☕ — it takes 2–5 minutes the first time.

### Step 4 — Run Part 1 (embed + store in ChromaDB)

```bash
python scripts/part1_embed_and_store.py
```

**What this does:**
- Downloads the 20 Newsgroups dataset (~14 MB) via scikit-learn
- Cleans and filters documents
- Embeds all ~17,000 documents using `all-MiniLM-L6-v2`
- Saves everything to `data/chroma_db/` and `data/embeddings_cache.pkl`

⏱ Takes **5–15 minutes** depending on your CPU.  
Only needs to run **once**.

### Step 5 — Run Part 2 (fuzzy clustering)

```bash
python scripts/part2_fuzzy_clustering.py
```

**What this does:**
- Runs silhouette analysis to pick the best number of clusters K
- Fits fuzzy K-Means and computes soft membership distributions
- Prints cluster analysis (top words, boundary documents)
- Saves plots to `data/plots/` and model to `data/cluster_results.pkl`

⏱ Takes **3–8 minutes**.  Only needs to run **once**.

### Step 6 — Start the API

```bash
uvicorn app.main:app --reload --port 8000
```

The server starts at **http://localhost:8000**

Visit **http://localhost:8000/docs** for the interactive Swagger UI where you
can test all endpoints in your browser.

---

## API Endpoints

### `POST /query`

Search the corpus semantically.

**Request:**
```json
{
  "query": "What are the arguments for gun control?"
}
```

**Response (cache miss):**
```json
{
  "query": "What are the arguments for gun control?",
  "cache_hit": false,
  "matched_query": null,
  "similarity_score": null,
  "result": "Top 5 semantically similar documents:\n[1] similarity=0.83 ...",
  "dominant_cluster": 7
}
```

**Response (cache hit — same question rephrased):**
```json
{
  "query": "Should firearms be restricted by law?",
  "cache_hit": true,
  "matched_query": "What are the arguments for gun control?",
  "similarity_score": 0.91,
  "result": "Top 5 semantically similar documents:\n[1] similarity=0.83 ...",
  "dominant_cluster": 7
}
```

### `GET /cache/stats`

```json
{
  "total_entries": 42,
  "hit_count": 17,
  "miss_count": 25,
  "hit_rate": 0.405
}
```

### `DELETE /cache`

```json
{
  "message": "Cache flushed successfully. All stats reset."
}
```

---

## Docker (Bonus)

**Prerequisites:** Docker Desktop installed and running.

```bash
# First run Part 1 & 2 locally to generate the data/ directory, then:

docker build -t semantic-search .
docker run -p 8000:8000 -v $(pwd)/data:/app/data semantic-search

# Or with docker-compose:
docker-compose up --build
```

---

## Design Decisions

### Embedding model: `all-MiniLM-L6-v2`
- 384-dim, ~80 MB, runs on CPU in reasonable time
- Fine-tuned on 1B sentence pairs for semantic similarity
- Better than TF-IDF (no semantic generalisation) and cheaper than OpenAI

### Vector store: ChromaDB
- File-backed (no server process), built-in HNSW index
- Metadata filtering out of the box
- Easier to set up than FAISS for this scale

### Fuzzy clustering: softmax over KMeans distances
- True Fuzzy C-Means is 5-10× slower; softmax approximation is nearly identical at high dimensions
- Temperature T=0.1 gives meaningful soft memberships
- K chosen via silhouette score, not assumed to be 20

### Cache threshold: 0.85
- 0.70 = too loose (false hits), 0.95 = too strict (near-zero hit rate), 0.85 = balanced
- See `SemanticCache` docstring for full threshold analysis

### No Redis/Memcached
- Cache is a pure Python dict-of-lists partitioned by cluster
- Thread-safe via `threading.Lock()`
- O(max_per_cluster) lookup — bounded, fast

---

## Threshold Exploration

The single most important tunable is `CACHE_THRESHOLD` in `app/query_engine.py`.

| Threshold | Behaviour |
|-----------|-----------|
| 0.70 | Loose — high hit rate, occasional wrong matches |
| 0.85 | Balanced — correct paraphrase matching (default) |
| 0.95 | Strict — almost every query is a miss |

Try changing it and re-running queries to see the difference!
