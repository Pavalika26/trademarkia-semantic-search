# ─────────────────────────────────────────────────────────────────────────────
# Dockerfile — Semantic Search API
# ─────────────────────────────────────────────────────────────────────────────
# Build:   docker build -t semantic-search .
# Run:     docker run -p 8000:8000 semantic-search
#
# IMPORTANT: Run the data preparation scripts BEFORE building the image,
# OR mount a pre-built data/ directory at runtime.
# ─────────────────────────────────────────────────────────────────────────────

# Use slim Python 3.11 — smaller image than python:3.11
FROM python:3.11-slim

# Set working directory inside container
WORKDIR /app

# ── System dependencies ────────────────────────────────────────────────────
# We need build tools for some Python packages (e.g. scipy wheels may need gcc)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# ── Python dependencies ─────────────────────────────────────────────────────
# Copy requirements first (Docker layer cache: only re-install if reqs change)
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# ── Application code ─────────────────────────────────────────────────────────
COPY app/     ./app/
COPY scripts/ ./scripts/
COPY data/    ./data/

# ── Pre-download NLTK stopwords ────────────────────────────────────────────
RUN python -c "import nltk; nltk.download('stopwords', quiet=True)"

# ── Expose port ───────────────────────────────────────────────────────────
EXPOSE 8000

# ── Start the server ──────────────────────────────────────────────────────
# --host 0.0.0.0  : listen on all interfaces (required inside Docker)
# --port 8000     : as specified in the task
# --workers 1     : single worker — our QueryEngine is not fork-safe
#                   (SentenceTransformer loads are per-process)
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
