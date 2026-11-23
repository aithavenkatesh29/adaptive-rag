from sentence_transformers import CrossEncoder
import config


class Reranker:
    def __init__(self):
        self.model = CrossEncoder(config.RERANK_MODEL, max_length=512)

    def rerank(self, query, hits, top_k=5):
        if not hits:
            return []
        pairs = [(query, h["text"]) for h in hits]
        scores = self.model.predict(pairs, batch_size=32)
        out = [{**h, "rerank_score": float(s)} for h, s in zip(hits, scores)]
        out.sort(key=lambda x: x["rerank_score"], reverse=True)
        out = out[:top_k]
        for r, h in enumerate(out):
            h["rank"] = r + 1
        return out


if __name__ == "__main__":
    from retrieval.dense import DenseRetriever
    q = "Who directed the film that won Best Picture in 1994?"
    cands = DenseRetriever().search(q, k=20)
    for h in Reranker().rerank(q, cands, top_k=3):
        print(round(h["rerank_score"], 3), h["title"])