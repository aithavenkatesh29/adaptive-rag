import numpy as np
from retrieval.dense import DenseRetriever
from retrieval.sparse import BM25Retriever
from retrieval.utils import load_questions
from tqdm import tqdm

K_VALUES = [1, 3, 5, 10]


def evaluate(retriever, questions, name):
    recalls = {k: [] for k in K_VALUES}
    full_hits = {k: [] for k in K_VALUES}

    for q in tqdm(questions, desc=name):
        hits = retriever.search(q["question"], k=max(K_VALUES))
        gold = set(q["gold_titles"])
        for k in K_VALUES:
            found = gold & {h["title"] for h in hits[:k]}
            recalls[k].append(len(found) / len(gold))
            full_hits[k].append(float(found == gold))

    print(f"\n{name}")
    for k in K_VALUES:
        print(f"  k={k:<2}  recall={np.mean(recalls[k]):.3f}  full-hit={np.mean(full_hits[k]):.3f}")


if __name__ == "__main__":
    dev = load_questions(split="dev")
    evaluate(DenseRetriever(), dev, "Dense (bge-small)")
    evaluate(BM25Retriever(), dev, "BM25")