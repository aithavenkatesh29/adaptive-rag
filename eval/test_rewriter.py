import numpy as np
from tqdm import tqdm
from retrieval.dense import DenseRetriever
from retrieval.rewrite import rewrite_query, followup_query
from retrieval.utils import load_questions

N = 100   # dev questions to test (keeps API cost tiny)


def full_hit(hits, gold):
    return float(set(gold) <= {h["title"] for h in hits})


def merge(first, second, limit=10):
    seen, out = set(), []
    for h in first + second:
        if h["id"] not in seen:
            seen.add(h["id"])
            out.append(h)
    return out[:limit]


if __name__ == "__main__":
    dense = DenseRetriever()
    dev = load_questions(split="dev")[:N]
    res = {"dense@5": [], "dense@10": [], "rewrite+dense": [], "followup(5+5)": []}
    tokens = {"rewrite": 0, "followup": 0}

    for q in tqdm(dev):
        gold, question = q["gold_titles"], q["question"]
        first = dense.search(question, k=5)

        res["dense@5"].append(full_hit(first, gold))
        res["dense@10"].append(full_hit(dense.search(question, k=10), gold))

        rq, r1 = rewrite_query(question)
        res["rewrite+dense"].append(full_hit(dense.search(rq, k=5), gold))
        tokens["rewrite"] += r1["prompt_tokens"] + r1["completion_tokens"]

        fq, r2 = followup_query(question, first)
        res["followup(5+5)"].append(full_hit(merge(first, dense.search(fq, k=5)), gold))
        tokens["followup"] += r2["prompt_tokens"] + r2["completion_tokens"]

    print("\nFull-hit rate on", len(dev), "dev questions")
    for name, v in res.items():
        print(f"  {name:<16}{np.mean(v):.3f}")
    print("Avg tokens/query:", {k: round(v / len(dev)) for k, v in tokens.items()})