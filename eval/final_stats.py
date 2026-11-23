import json
import numpy as np
from retrieval.utils import load_questions
from eval.metrics import em, f1

N = 400
FILES = {"naive": "naive_rag", "k10": "naive_k10", "follow": "always_followup",
         "adaptive": "adaptive_v2_t0.6_nosafety"}


def load(name):
    with open(f"results/{name}.jsonl") as f:
        return {r["qid"]: r for r in map(json.loads, f)}


qs = load_questions(split="test")[:N]
R = {k: load(v) for k, v in FILES.items()}


def col(k, fn):
    return np.array([fn(R[k][q["qid"]], q) for q in qs], dtype=float)


EM = {k: col(k, lambda r, q: em(r["answer"], q["answer"])) for k in R}
F1 = {k: col(k, lambda r, q: f1(r["answer"], q["answer"])) for k in R}
TOK = {k: col(k, lambda r, q: r["trace"]["tokens"]) for k in R}
LAT = {k: col(k, lambda r, q: r["trace"]["latency"]) for k in R}

idx = np.random.default_rng(0).integers(0, N, (5000, N))


def diff(a, b):
    d = a - b
    m = d[idx].mean(1)
    return f"{d.mean():+.3f}  95% CI [{np.percentile(m, 2.5):+.3f}, {np.percentile(m, 97.5):+.3f}]"


def saving(a, b):      # negative = costs more than b
    s = 1 - a[idx].mean(1) / b[idx].mean(1)
    return f"{s.mean():.1%}  95% CI [{np.percentile(s, 2.5):.1%}, {np.percentile(s, 97.5):.1%}]"


for a, b in [("adaptive", "naive"), ("adaptive", "k10"), ("adaptive", "follow"), ("follow", "k10")]:
    print(f"\n{a} vs {b}")
    print(f"  EM diff        {diff(EM[a], EM[b])}")
    print(f"  F1 diff        {diff(F1[a], F1[b])}")
    print(f"  token saving   {saving(TOK[a], TOK[b])}")
    print(f"  latency saving {saving(LAT[a], LAT[b])}")