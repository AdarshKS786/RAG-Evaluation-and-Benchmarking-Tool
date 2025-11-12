import faiss
import numpy as np
import json
import os
from typing import List, Tuple


def save_chunks(out_dir, embeddings, metadata):
    """Save embeddings and metadata to a FAISS index + JSONL file."""
    os.makedirs(out_dir, exist_ok=True)

    d = embeddings.shape[1]
    index = faiss.IndexFlatIP(d)
    faiss.normalize_L2(embeddings)  # Normalize for cosine similarity
    index.add(embeddings)
    faiss.write_index(index, os.path.join(out_dir, "faiss.index"))

    # Write metadata to JSONL
    out_path = os.path.join(out_dir, "meta.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for m in metadata:
            json.dump(m, f, ensure_ascii=False)
            f.write("\n")

    print(f"✅ Saved FAISS index and metadata to: {out_dir}")


def load_faiss_index(index_dir: str) -> Tuple[faiss.Index, List[dict]]:
    """Load FAISS index and metadata from disk."""
    index = faiss.read_index(os.path.join(index_dir, "faiss.index"))
    meta = []
    with open(os.path.join(index_dir, "meta.jsonl"), "r", encoding="utf-8") as f:
        for line in f:
            meta.append(json.loads(line))
    return index, meta


def build_index(arg1, arg2=None, arg3=None):
    """
    Build FAISS index.
    - If called as build_index(input_path, out_dir): loads JSONL from disk.
    - If called as build_index(embeddings, items, out_dir): uses in-memory data.
    """
    # Case 1: (embeddings, items, out_dir)
    if isinstance(arg1, np.ndarray) and isinstance(arg2, list):
        embeddings, items, out_dir = arg1, arg2, arg3
        os.makedirs(out_dir, exist_ok=True)
        metadata = [i.get("metadata", {"text": i.get("text")}) for i in items]
        save_chunks(out_dir, embeddings, metadata)
        return

    # Case 2: (input_path, out_dir)
    input_path, out_dir = arg1, arg2
    os.makedirs(out_dir, exist_ok=True)

    # Load input JSONL file (chunks with embeddings + metadata)
    with open(input_path, "r", encoding="utf-8") as f:
        data = [json.loads(line) for line in f]

    embeddings = np.array([d["embedding"] for d in data]).astype("float32")
    metadata = [d["metadata"] for d in data]
    save_chunks(out_dir, embeddings, metadata)
