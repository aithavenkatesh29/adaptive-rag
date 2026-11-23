from retrieval.dense import DenseRetriever
from retrieval.sparse import BM25Retriever

RRF_K = 60


class HybridRetriever:
    def __init__(self, dense=None, bm25=None):
        # Pass in existing retrievers to avoid loading models/indexes twice
        self.dense = dense or DenseRetriever()
        self.bm25 = bm25 or BM25Retriever()

    def search(self, query, k=5, pool=20):
        """Fuse the top-`pool` results from each retriever, return the top k."""
        dense_hits = self.dense.search(query, k=pool)
        bm25_hits = self.bm25.search(query, k=pool)

        fused = {}
        for source, hits in (("dense_rank", dense_hits), ("bm25_rank", bm25_hits)):
            for h in hits:
                entry = fused.setdefault(
                    h["id"],
                    {**h, "rrf_score": 0.0, "dense_rank": None, "bm25_rank": None},
                )
                entry[source] = h["rank"]
                entry["rrf_score"] += 1.0 / (RRF_K + h["rank"])

        ranked = sorted(fused.values(), key=lambda x: x["rrf_score"], reverse=True)[:k]
        for r, h in enumerate(ranked):
            h["score"] = h["rrf_score"]
            h["rank"] = r + 1
        return ranked


if __name__ == "__main__":
    r = HybridRetriever()
    for hit in r.search("Who directed the film that won Best Picture in 1994?", k=3):
        print(round(hit["rrf_score"], 4), hit["title"], hit["dense_rank"], hit["bm25_rank"])