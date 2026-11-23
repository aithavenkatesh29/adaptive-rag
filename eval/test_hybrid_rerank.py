import time
import numpy as np
from tqdm import tqdm
from retrieval.dense import DenseRetriever
from retrieval.sparse import BM25Retriever
from retrieval.hybrid import HybridRetriever
from retrieval.rerank import Reranker
from retrieval.utils import load_questions

K_VALUES = [1, 3, 5]
POOL = 20   # candidates passed to the reranker


def evaluate(search_fn, questions, name):
    recalls = {k: [] for k in K_VALUES}
    full_hits = {k: [] for k in K_VALUES}
    latencies = []

    for q in tqdm(questions, desc=name, leave=False):
        t0 = time.perf_counter()
        hits = search_fn(q["question"])
        latencies.append(time.perf_counter() - t0)

        gold = set(q["gold_titles"])
        for k in K_VALUES:
            found = gold & {h["title"] for h in hits[:k]}
            recalls[k].append(len(found) / len(gold))
            full_hits[k].append(float(found == gold))

    row = {"name": name, "ms": 1000 * np.mean(latencies)}
    for k in K_VALUES:
        row[f"R@{k}"] = np.mean(recalls[k])
        row[f"FH@{k}"] = np.mean(full_hits[k])
    return row


if __name__ == "__main__":
    dev = load_questions(split="dev")

    dense, bm25 = DenseRetriever(), BM25Retriever()
    hybrid = HybridRetriever(dense, bm25)
    reranker = Reranker()

    systems = {
        "Dense":           lambda q: dense.search(q, k=max(K_VALUES)),
        "BM25":            lambda q: bm25.search(q, k=max(K_VALUES)),
        "Hybrid (RRF)":    lambda q: hybrid.search(q, k=max(K_VALUES)),
        "Dense + rerank":  lambda q: reranker.rerank(q, dense.search(q, k=POOL), top_k=max(K_VALUES)),
        "Hybrid + rerank": lambda q: reranker.rerank(q, hybrid.search(q, k=POOL), top_k=max(K_VALUES)),
    }

    rows = [evaluate(fn, dev, name) for name, fn in systems.items()]

    header = f"{'System':<18}{'ms/query':>9}" + "".join(f"{'R@'+str(k):>8}{'FH@'+str(k):>8}" for k in K_VALUES)
    print("\n" + header)
    print("-" * len(header))
    for r in rows:
        line = f"{r['name']:<18}{r['ms']:>9.1f}"
        line += "".join(f"{r[f'R@{k}']:>8.3f}{r[f'FH@{k}']:>8.3f}" for k in K_VALUES)
        print(line)