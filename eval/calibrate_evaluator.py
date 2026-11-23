import joblib
import numpy as np
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score, precision_score, recall_score

from retrieval.dense import DenseRetriever
from retrieval.sparse import BM25Retriever
from retrieval.utils import load_questions
from evaluator.features import extract_features, FEATURE_NAMES
from evaluator.sufficiency import llm_judge, MODEL_PATH

JUDGE_N = 100   # questions to run through the LLM judge

if __name__ == "__main__":
    dense, bm25 = DenseRetriever(), BM25Retriever()
    dev = load_questions(split="dev")

    X, y, firsts = [], [], []
    for q in tqdm(dev, desc="features"):
        dh = dense.search(q["question"], k=5)
        bh = bm25.search(q["question"], k=5)
        X.append(extract_features(q["question"], dh, bh))
        y.append(float(set(q["gold_titles"]) <= {h["title"] for h in dh}))
        firsts.append(dh)
    X, y = np.array(X), np.array(y)
    print(f"\nSufficient rate (both gold in top-5): {y.mean():.3f}")

    # Heuristic evaluator with 5-fold cross-validation
    pipe = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
    p = cross_val_predict(pipe, X, y, cv=5, method="predict_proba")[:, 1]
    print(f"\nHeuristic evaluator  AUC={roc_auc_score(y, p):.3f}")
    for t in (0.3, 0.5, 0.7):
        pred = p >= t
        print(f"  threshold={t}: precision={precision_score(y, pred):.3f} "
              f"recall={recall_score(y, pred):.3f} skip-rate={pred.mean():.3f}")

    pipe.fit(X, y)
    joblib.dump(pipe, MODEL_PATH)
    coefs = pipe[-1].coef_[0]
    print("\nFeature weights:", {n: round(c, 2) for n, c in zip(FEATURE_NAMES, coefs)})

    # LLM judge on a subset
    preds, toks = [], 0
    for q, hits in tqdm(list(zip(dev, firsts))[:JUDGE_N], desc="LLM judge"):
        ok, _, r = llm_judge(q["question"], hits)
        preds.append(ok)
        toks += r["prompt_tokens"] + r["completion_tokens"]
    preds, yj = np.array(preds), y[:JUDGE_N]
    print(f"\nLLM judge (n={JUDGE_N}): precision={precision_score(yj, preds):.3f} "
          f"recall={recall_score(yj, preds):.3f} skip-rate={preds.mean():.3f} "
          f"avg tokens={toks / JUDGE_N:.0f}")