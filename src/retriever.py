import numpy as np
from typing import List, Tuple
from rank_bm25 import BM25Okapi
from src.indexer import load_faiss_index
import faiss


class FaissRetriever:
    def __init__(self, index_dir: str):
        self.index, self.meta = load_faiss_index(index_dir)

    def get_top_k(self, query_emb: np.ndarray, k: int = 5) -> List[Tuple[dict, float]]:
        # query_emb shape (d,) or (1,d)
        q = query_emb.astype('float32')
        faiss.normalize_L2(q)
        D, I = self.index.search(np.atleast_2d(q), k)
        res = []
        for score, idx in zip(D[0], I[0]):
            res.append((self.meta[idx], float(score)))
        return res


class BM25Retriever:
    def __init__(self, docs: List[str], metas: List[dict]):
        tokenized = [d.split() for d in docs]
        self.bm25 = BM25Okapi(tokenized)
        self.metas = metas

    def get_top_k(self, query: str, k: int = 5):
        scores = self.bm25.get_scores(query.split())
        idxs = np.argsort(scores)[::-1][:k]
        return [(self.metas[i], float(scores[i])) for i in idxs]