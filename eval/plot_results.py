import json
import sys
import pandas as pd
import matplotlib.pyplot as plt
from retrieval.utils import load_questions
from eval.metrics import em

split = sys.argv[1] if len(sys.argv) > 1 else "test"
N = 400
df = pd.read_csv(f"results/routing_sim_{split}.csv")
qs = load_questions(split=split)[:N]


def point(name):
    with open(f"results/{name}.jsonl") as f:
        recs = {r["qid"]: r for r in map(json.loads, f)}
    e = sum(em(recs[q["qid"]]["answer"], q["answer"]) for q in qs) / len(qs)
    t = sum(recs[q["qid"]]["trace"]["tokens"] for q in qs) / len(qs)
    return t, e


fig, ax = plt.subplots(figsize=(7, 4.8))
for fam, fmt, c in [("evaluator", "o-", "tab:blue"), ("random", "x--", "tab:gray")]:
    d = df[df.family == fam].sort_values("tokens")
    ax.plot(d.tokens, d.EM, fmt, color=c, label=f"{fam} gate (simulated)")
o = df[df.family == "oracle"]
ax.scatter(o.tokens, o.EM, marker="*", s=180, color="gold", edgecolor="k", label="oracle gate", zorder=5)

t, e = point("naive_k10")
ax.scatter(t, e, marker="D", s=70, color="tab:red", label="naive, top-10", zorder=5)
t, e = point("adaptive_v2_t0.6_nosafety")
ax.scatter(t, e, marker="P", s=120, color="tab:green", edgecolor="k", label="adaptive t=0.6 (measured)", zorder=6)

ax.set_xlabel("average tokens per query")
ax.set_ylabel("exact match")
ax.set_title(f"Accuracy vs cost ({split}, n={N})")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(f"results/pareto_{split}.png", dpi=200)