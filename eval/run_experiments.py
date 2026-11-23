import argparse
import collections
import json
import os
import warnings

import numpy as np
import pandas as pd
from tqdm import tqdm

from retrieval.dense import DenseRetriever
from retrieval.sparse import BM25Retriever
from retrieval.utils import load_questions
from router.adaptive_v2 import AdaptiveRAGv2
from baselines.systems import NoRetrieval, NaiveRAG, AlwaysFollowup, DoEverything
from eval.metrics import em, f1, faithful

warnings.filterwarnings("ignore", category=RuntimeWarning)
ABSTAIN_TEXT = "Insufficient information"
USD_PER_TOKEN = 0.25 / 1_000_000          # rough blend; excludes faithfulness calls
DEFAULT = ["no_retrieval", "naive_rag", "naive_k10", "always_followup", "adaptive_v2"]


def run_system(name, system, questions):
    path = f"results/{name}.jsonl"
    done = {}
    if os.path.exists(path):
        with open(path) as f:
            done = {r["qid"]: r for r in map(json.loads, f)}
    with open(path, "a") as f:
        for q in tqdm(questions, desc=name):
            if q["qid"] in done:
                continue
            out = system.run(q["question"])
            rec = {"qid": q["qid"], "answer": out["answer"],
                   "answerable": bool(out.get("answerable", True)),
                   "titles": [h["title"] for h in out["hits"]],
                   "contexts": [h["text"] for h in out["hits"]],
                   "trace": out["trace"]}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            done[q["qid"]] = rec
    return [done[q["qid"]] for q in questions]


def faith_scores(name, questions, recs):
    """Faithfulness per question, cached on disk so it is never billed twice."""
    path = f"results/faith_{name}.json"
    cache = json.load(open(path)) if os.path.exists(path) else {}
    for q, r in tqdm(list(zip(questions, recs)), desc=f"faith {name}"):
        if q["qid"] not in cache and r["contexts"]:
            cache[q["qid"]] = float(faithful(q["question"], r["answer"], r["contexts"]))
            json.dump(cache, open(path, "w"))
    return np.array([cache.get(q["qid"], np.nan) for q in questions])


def summarize(name, questions, recs, faith, abstain_mode):
    ok = np.array([r.get("answerable", True) for r in recs])
    answers = [r["answer"] if (a or not abstain_mode) else ABSTAIN_TEXT
               for r, a in zip(recs, ok)]
    t = [r["trace"] for r in recs]
    row = {
        "system": name + ("+abstain" if abstain_mode else ""),
        "EM": np.mean([em(a, q["answer"]) for a, q in zip(answers, questions)]),
        "F1": np.mean([f1(a, q["answer"]) for a, q in zip(answers, questions)]),
        "FullHit": np.nanmean([float(set(q["gold_titles"]) <= set(r["titles"])) if r["titles"]
                               else np.nan for q, r in zip(questions, recs)]),
        "Unanswerable%": 100 * (1 - ok.mean()),
        "Faith": np.nanmean(faith[ok] if abstain_mode else faith),
        "Latency_s": np.mean([x["latency"] for x in t]),
        "Tokens": np.mean([x["tokens"] for x in t]),
        "LLM_calls": np.mean([x["llm_calls"] for x in t]),
        "Retr_calls": np.mean([x["retrieval_calls"] for x in t]),
    }
    row["Est_cost_usd"] = row["Tokens"] * USD_PER_TOKEN
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--t", type=float, default=0.5, help="threshold for adaptive_v2")
    ap.add_argument("--no-safety", action="store_true")
    ap.add_argument("--faith", action="store_true")
    ap.add_argument("--only", nargs="+", default=None,
                    help=f"systems to run; default {DEFAULT}; also available: do_everything")
    args = ap.parse_args()

    os.makedirs("results", exist_ok=True)
    qs = load_questions(split=args.split)[:args.n]
    selected = args.only or DEFAULT
    print(f"{args.split}: {len(qs)} questions; systems: {selected}")

    dense, bm25 = DenseRetriever(), BM25Retriever()
    factories = {
        "no_retrieval":    lambda: NoRetrieval(),
        "naive_rag":       lambda: NaiveRAG(dense),
        "naive_k10":       lambda: NaiveRAG(dense, k=10),
        "always_followup": lambda: AlwaysFollowup(dense),
        "adaptive_v2":     lambda: AdaptiveRAGv2(dense, bm25, t=args.t, safety_net=not args.no_safety),
    }
    if "do_everything" in selected:
        from retrieval.hybrid import HybridRetriever
        from retrieval.rerank import Reranker
        factories["do_everything"] = lambda: DoEverything(HybridRetriever(dense, bm25), Reranker())
    names = {"adaptive_v2": f"adaptive_v2_t{args.t}" + ("_nosafety" if args.no_safety else "")}

    rows = []
    for key in selected:
        name = names.get(key, key)
        recs = run_system(name, factories[key](), qs)
        faith = faith_scores(name, qs, recs) if args.faith else np.full(len(qs), np.nan)
        rows.append(summarize(name, qs, recs, faith, False))
        if key != "no_retrieval":
            rows.append(summarize(name, qs, recs, faith, True))
        if key == "adaptive_v2":
            paths = collections.Counter(" > ".join(r["trace"]["path"]) for r in recs)
            print(f"\n{name} paths: {dict(paths)}")

    df = pd.DataFrame(rows).set_index("system").round(4)
    print("\n" + df.to_string())
    df.to_csv(f"results/summary_{args.split}.csv")


if __name__ == "__main__":
    main()