import time
import numpy as np
from retrieval.dense import DenseRetriever
from retrieval.sparse import BM25Retriever
from retrieval.utils import load_questions
from evaluator.features import extract_features
from evaluator.sufficiency import HeuristicEvaluator

dense, bm25, ev = DenseRetriever(), BM25Retriever(), HeuristicEvaluator()
qs = load_questions(split="test")[:50]
dense.search(qs[0]["question"], k=5)      # warm-up
T = {"dense": [], "bm25": [], "features": [], "evaluator": []}

for q in qs:
    s = time.perf_counter()
    dh = dense.search(q["question"], k=5)
    T["dense"].append(time.perf_counter() - s)

    s = time.perf_counter()
    bh = bm25.search(q["question"], k=5)
    T["bm25"].append(time.perf_counter() - s)

    s = time.perf_counter()
    x = extract_features(q["question"], dh, bh)
    T["features"].append(time.perf_counter() - s)

    s = time.perf_counter()
    ev.score(x)
    T["evaluator"].append(time.perf_counter() - s)

for k, v in T.items():
    print(f"{k:<10}{1000 * np.mean(v):8.1f} ms")