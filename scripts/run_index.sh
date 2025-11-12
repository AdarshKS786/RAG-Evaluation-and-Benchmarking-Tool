#!/usr/bin/env bash
set -e  # Exit if any command fails

# Step 1: Ingest raw samples -> index_input.jsonl
echo "🧩 Ingesting data..."
python src/ingest.py --src data/samples --out data/index_input.jsonl

# Step 2: Embed and index in-memory (this section runs inside Python)
echo "🔹 Generating embeddings and building FAISS index..."
python - <<'PY'
from src.embed import Embedder
from src.indexer import build_index
import json, numpy as np

# Load text items from ingestion output
items = [json.loads(l) for l in open("data/index_input.jsonl")]
texts = [i["text"] for i in items]

# Generate embeddings
print("🔹 Loading embedding model and generating embeddings...")
emb = Embedder().embed_batch(texts)

# Build and save FAISS index (in-memory mode)
build_index(emb.astype("float32"), items, "data/faiss_index")

print("✅ Index built successfully and stored in data/faiss_index/")
PY
