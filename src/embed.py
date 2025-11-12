from sentence_transformers import SentenceTransformer

class Embedder:
    def __init__(self, model_name: str = "sentence-transformers/all-mpnet-base-v2"):
        print(f"🔹 Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)

    def embed(self, texts):
        return self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)

    def embed_batch(self, texts, batch_size: int = 32):
        return self.model.encode(texts, batch_size=batch_size, convert_to_numpy=True, show_progress_bar=True)

