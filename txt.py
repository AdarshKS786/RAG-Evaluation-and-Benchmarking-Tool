import faiss
import json
import os

index_path = "/workspaces/RAG-Evaluation-and-Benchmarking-Tool/data/faiss_index/faiss.index"
out_path = "/workspaces/RAG-Evaluation-and-Benchmarking-Tool/data/faiss_index/faiss_vectors.json"

if not os.path.exists(index_path):
    raise FileNotFoundError(f"❌ FAISS index not found at: {index_path}")

index = faiss.read_index(index_path)

if index.ntotal == 0:
    raise ValueError("❌ The FAISS index is empty (no vectors found).")

xb = index.reconstruct_n(0, index.ntotal)
vectors = xb.tolist()

with open(out_path, "w") as f:
    json.dump(vectors, f, indent=2)

print(f"✅ Exported {len(vectors)} vectors (dimension: {index.d}) to {out_path}")
