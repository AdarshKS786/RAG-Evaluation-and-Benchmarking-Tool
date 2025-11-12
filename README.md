# 🧠 RAG Evaluation and Benchmarking Tool

A modular framework for evaluating and benchmarking **Retrieval-Augmented Generation (RAG)** systems.  
This project helps you **index, retrieve, and assess** document-based QA systems using FAISS, embeddings, and automated evaluation metrics.

---

## 🚀 Features

- 📄 **Document Chunking & Indexing**
  - Split text documents into semantically meaningful chunks.
  - Generate embeddings using supported models (e.g., OpenAI, Sentence Transformers).
  - Store vectors efficiently with **FAISS**.

- 🔍 **Retrieval**
  - Query your indexed data for top-k similar chunks.
  - Support for `IndexFlatIP` and other FAISS index types.

- 📊 **Evaluation & Benchmarking**
  - Evaluate retrieval accuracy and LLM-generated responses.
  - Integrate easily with RAG pipelines for testing end-to-end performance.

- ⚡ **Automation Scripts**
  - `scripts/run_index.sh` – Builds and saves a FAISS index.
  - `txt.py` – Extracts vectors from FAISS and exports them as JSON.
  - `src/` – Contains core modules for indexing, embedding, and evaluation.