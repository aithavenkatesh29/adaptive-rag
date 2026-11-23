import re, string, collections
import numpy as np
from tqdm import tqdm
from retrieval.dense import DenseRetriever
from retrieval.sparse import BM25Retriever
from retrieval.utils import load_questions
from router.adaptive import AdaptiveRAG


def norm(s):
    s = s.lower()
    s = "".join(c for c in s if c not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1(pred, gold):
    p, g = norm(pred).split(), norm(gold).split()
    common = collections.Counter(p) & collections.Counter(g)
    n = sum(common.values())
    if n == 0:
        return 0.0
    prec, rec = n / len(p), n / len(g)
    return 2 * prec * rec / (prec + rec)


if __name__ == "__main__":
    rag = AdaptiveRAG(DenseRetriever(), BM25Retriever())
    qs = load_questions(split="dev")[:50]
    em, f, lat, tok, calls, paths = [], [], [], [], [], []

    for q in tqdm(qs):
        out = rag.run(q["question"])
        em.append(float(norm(out["answer"]) == norm(q["answer"])))
        f.append(f1(out["answer"], q["answer"]))
        t = out["trace"]
        lat.append(t["latency"]); tok.append(t["tokens"]); calls.append(t["llm_calls"])
        paths.append(t["path"][0])

    print(f"EM={np.mean(em):.3f}  F1={np.mean(f):.3f}")
    print(f"latency={np.mean(lat):.2f}s  tokens={np.mean(tok):.0f}  LLM calls={np.mean(calls):.2f}")
    print("First-decision distribution:", dict(collections.Counter(paths)))