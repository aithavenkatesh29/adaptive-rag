import os, shutil
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from retrieval.dense import DenseRetriever
from retrieval.sparse import BM25Retriever
from retrieval.utils import load_questions
from evaluator.features import extract_features, FEATURE_NAMES
from evaluator.sufficiency import MODEL_PATH


def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))


def rf():
    return RandomForestClassifier(n_estimators=300, max_depth=4, min_samples_leaf=5,
                                  class_weight="balanced_subsample", random_state=0)


if __name__ == "__main__":
    dense, bm25 = DenseRetriever(), BM25Retriever()
    dev = load_questions(split="dev")
    X, y = [], []
    for q in dev:
        dh, bh = dense.search(q["question"], k=5), bm25.search(q["question"], k=5)
        X.append(extract_features(q["question"], dh, bh))
        y.append(int(set(q["gold_titles"]) <= {h["title"] for h in dh}))
    X, y = np.array(X), np.array(y)
    print(f"dev questions: {len(y)}   sufficient rate: {y.mean():.3f}\n")

    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0)
    cands = {"LR, v1 features (9)": (lr, slice(0, 9)),
             "LR, v2 features (17)": (lr, slice(None)),
             "RF, v2 features (17)": (rf, slice(None))}
    scores = {}
    for name, (make, cols) in cands.items():
        s = cross_val_score(make(), X[:, cols], y, cv=cv, scoring="roc_auc")
        scores[name] = s.mean()
        print(f"{name:<24} AUC = {s.mean():.3f} ± {s.std():.3f}")

    best = max(["LR, v2 features (17)", "RF, v2 features (17)"], key=scores.get)
    model = cands[best][0]().fit(X, y)
    backup = MODEL_PATH.replace(".joblib", "_v1.joblib")
    if os.path.exists(MODEL_PATH) and not os.path.exists(backup):
        shutil.copy(MODEL_PATH, backup)
    joblib.dump(model, MODEL_PATH)
    print(f"\nSaved: {best}")

    imp = model[-1].coef_[0] if best.startswith("LR") else model.feature_importances_
    for n, v in sorted(zip(FEATURE_NAMES, imp), key=lambda t: -abs(t[1])):
        print(f"  {n:<18}{v:+.3f}")