import argparse
import json
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict
import joblib

from retrieval.dense import DenseRetriever
from retrieval.sparse import BM25Retriever
from retrieval.utils import load_questions
from evaluator.features import extract_features
from evaluator.sufficiency import HeuristicEvaluator, MODEL_PATH
from eval.metrics import em, f1


def load(name):
    with open(f"results/{name}.jsonl") as f:
        return {r["qid"]: r for r in map(json.loads, f)}


def boot(a, b, n=2000):
    d = np.asarray(a) - np.asarray(b)
    m = d[np.random.default_rng(0).integers(0, len(d), (n, len(d)))].mean(1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return d.mean(), lo, hi


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--report-t", type=float, default=None, help="print bootstrap CIs for this threshold")
    ap.add_argument("--safety", action="store_true", help="use the safety net in the --report-t report")
    args = ap.parse_args()

    naive, follow = load("naive_rag"), load("always_followup")
    qs = [q for q in load_questions(split=args.split) if q["qid"] in naive and q["qid"] in follow]
    print(f"{args.split}: simulating on {len(qs)} questions\n")

    dense, bm25 = DenseRetriever(), BM25Retriever()
    X, y = [], []
    for q in qs:
        dh, bh = dense.search(q["question"], k=5), bm25.search(q["question"], k=5)
        X.append(extract_features(q["question"], dh, bh))
        y.append(int(set(q["gold_titles"]) <= {h["title"] for h in dh}))
    X, y = np.array(X), np.array(y)

    if args.split == "dev":      # out-of-fold, so the evaluator never scores its own training rows
        cv = StratifiedKFold(5, shuffle=True, random_state=0)
        p = cross_val_predict(clone(joblib.load(MODEL_PATH)), X, y, cv=cv, method="predict_proba")[:, 1]
    else:
        ev = HeuristicEvaluator()
        p = np.array([ev.score(x) for x in X])

    N = [naive[q["qid"]] for q in qs]
    F = [follow[q["qid"]] for q in qs]
    em_n = np.array([em(r["answer"], q["answer"]) for r, q in zip(N, qs)])
    em_f = np.array([em(r["answer"], q["answer"]) for r, q in zip(F, qs)])
    f1_n = np.array([f1(r["answer"], q["answer"]) for r, q in zip(N, qs)])
    f1_f = np.array([f1(r["answer"], q["answer"]) for r, q in zip(F, qs)])
    tok_n = np.array([r["trace"]["tokens"] for r in N], float)
    tok_f = np.array([r["trace"]["tokens"] for r in F], float)
    lat_n = np.array([r["trace"]["latency"] for r in N])
    lat_f = np.array([r["trace"]["latency"] for r in F])
    ans_n = np.array([r.get("answerable", True) for r in N])

    def outcome(skip, safety):
        re_esc = (skip & ~ans_n) if safety else np.zeros_like(skip)   # safety-net escalations
        use_naive = skip & ~re_esc
        pick = lambda a, b, both=None: np.where(use_naive, a, b if both is None else np.where(re_esc, both, b))
        return (pick(em_n, em_f), pick(f1_n, f1_f), pick(tok_n, tok_f, tok_n + tok_f),
                pick(lat_n, lat_f, lat_n + lat_f), use_naive.mean(), re_esc.mean())

    def row(family, t, skip, safety):
        e, f, tok, lat, served, reesc = outcome(skip, safety)
        return {"family": family, "t": t, "naive_served%": 100 * served,
                "safety_esc%": 100 * reesc, "EM": e.mean(), "F1": f.mean(),
                "tokens": tok.mean(), "latency_s": lat.mean()}

    def random_row(t, n_skip, trials=200):
        rng, acc = np.random.default_rng(0), []
        for _ in range(trials):
            skip = np.zeros(len(qs), bool)
            skip[rng.choice(len(qs), n_skip, replace=False)] = True
            e, f, tok, lat, *_ = outcome(skip, False)
            acc.append([e.mean(), f.mean(), tok.mean(), lat.mean()])
        m = np.mean(acc, axis=0)
        return {"family": "random", "t": t, "naive_served%": 100 * n_skip / len(qs), "safety_esc%": 0.0,
                "EM": m[0], "F1": m[1], "tokens": m[2], "latency_s": m[3]}

    rows = []
    for t in [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.01]:
        skip = p >= t
        rows += [row("evaluator", t, skip, False), row("evaluator+safety", t, skip, True),
                 random_row(t, int(skip.sum()))]
    rows.append(row("oracle", np.nan, y.astype(bool), False))

    df = pd.DataFrame(rows)
    for fam in ["evaluator", "evaluator+safety", "random", "oracle"]:
        print(f"== {fam} ==")
        print(df[df.family == fam].drop(columns="family").round(3).to_string(index=False), "\n")
    df.to_csv(f"results/routing_sim_{args.split}.csv", index=False)

    if args.report_t is not None:
        e, f, tok, lat, *_ = outcome(p >= args.report_t, args.safety)
        print(f"== Bootstrap report: t={args.report_t}, safety={args.safety} ==")
        for name, base in (("naive", em_n), ("always-followup", em_f)):
            d, lo, hi = boot(e, base)
            print(f"EM(router) - EM({name}): {d:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")
        idx = np.random.default_rng(1).integers(0, len(qs), (2000, len(qs)))
        sav = 1 - tok[idx].mean(1) / tok_f[idx].mean(1)
        print(f"Token saving vs always-followup: {sav.mean():.1%}  95% CI [{np.percentile(sav, 2.5):.1%}, {np.percentile(sav, 97.5):.1%}]")