import os
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import config
from retrieval.utils import load_corpus

INDEX_PATH = f"{config.DATA_DIR}/dense.faiss"
# BGE models work best with this prefix on queries (not on documents)
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class DenseRetriever:
    def __init__(self):
        self.corpus = load_corpus()
        self.model = SentenceTransformer(config.EMBED_MODEL)

        if os.path.exists(INDEX_PATH):
            self.index = faiss.read_index(INDEX_PATH)
        else:
            self.index = self._build_index()

    def _build_index(self):
        texts = [d["text"] for d in self.corpus]
        emb = self.model.encode(
            texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True
        ).astype("float32")
        index = faiss.IndexFlatIP(emb.shape[1])   # inner product = cosine on normalized vectors
        index.add(emb)
        faiss.write_index(index, INDEX_PATH)
        return index

    def search(self, query, k=5):
        q = self.model.encode(
            [QUERY_PREFIX + query], normalize_embeddings=True
        ).astype("float32")
        scores, idxs = self.index.search(q, k)
        return [
            {**self.corpus[i], "score": float(s), "rank": r + 1}
            for r, (i, s) in enumerate(zip(idxs[0], scores[0]))
        ]


if __name__ == "__main__":
    r = DenseRetriever()
    for hit in r.search("Who directed the film that won Best Picture in 1994?", k=3):
        print(round(hit["score"], 3), hit["title"])