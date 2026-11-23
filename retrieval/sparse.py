import re
import numpy as np
from rank_bm25 import BM25Okapi
from retrieval.utils import load_corpus

STOPWORDS = {
    "the", "a", "an", "of", "in", "on", "and", "or", "to", "is", "was", "were",
    "are", "for", "by", "with", "as", "at", "from", "that", "this", "it", "which",
    "who", "what", "when", "where", "did", "does", "do",
}


def tokenize(text):
    tokens = re.findall(r"\w+", text.lower())
    return [t for t in tokens if t not in STOPWORDS]


class BM25Retriever:
    def __init__(self):
        self.corpus = load_corpus()
        self.bm25 = BM25Okapi([tokenize(d["text"]) for d in self.corpus])

    def search(self, query, k=5):
        scores = self.bm25.get_scores(tokenize(query))
        top = np.argsort(scores)[::-1][:k]
        return [
            {**self.corpus[i], "score": float(scores[i]), "rank": r + 1}
            for r, i in enumerate(top)
        ]


if __name__ == "__main__":
    r = BM25Retriever()
    for hit in r.search("Who directed the film that won Best Picture in 1994?", k=3):
        print(round(hit["score"], 3), hit["title"])