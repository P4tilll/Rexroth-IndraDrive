from sentence_transformers import CrossEncoder

from src.config import RERANKER_MODEL


class Reranker:
    def __init__(self):
        self.model = CrossEncoder(RERANKER_MODEL, device="cpu")

    def rerank(self, query, chunks):
        if not chunks:
            return []
        pairs = [(query, chunk["content"]) for chunk in chunks]
        scores = self.model.predict(pairs)
        ranked = []
        for chunk, score in zip(chunks, scores):
            result = dict(chunk)
            result["rerank_score"] = float(score)
            ranked.append(result)
        return sorted(ranked, key=lambda item: item["rerank_score"], reverse=True)
