import re
import numpy as np
from retrieval.sparse import tokenize

FEATURE_NAMES = [
    "dense_top1", "dense_gap12", "dense_mean5", "dense_spread",
    "bm25_top1", "bm25_gap_ratio", "overlap5", "top1_agree", "query_words",
    # v2: multi-hop-aware signals (no gold labels used)
    "titles_in_q_top5", "titles_in_q_top2", "n_entities", "entity_cov",
    "entity_in_title", "token_cov", "has_compare", "dense_gap23",
]

QWORDS = {"who", "what", "which", "when", "where", "why", "how", "are", "is", "was",
          "were", "did", "do", "does", "in", "the", "a", "an", "name", "on", "of"}
COMPARE_WORDS = {"both", "same", "older", "younger", "earlier", "later", "first", "more",
                 "less", "than", "between", "or", "common", "either", "neither"}


def _clean(s):
    return " ".join(re.findall(r"\w+", s.lower()))


def _title_key(title):
    return _clean(re.sub(r"\s*\(.*?\)", "", title))     # drop "(film)"-style suffixes


def _entities(question):
    """Runs of capitalised words, e.g. 'Arthur's Magazine', 'First for Women'."""
    ents, cur = [], []
    for tok in question.split():
        w = tok.strip("?,.;:\"()")
        if w and w[0].isupper() and w.lower() not in QWORDS:
            cur.append(w)
        elif cur:
            ents.append(" ".join(cur)); cur = []
    if cur:
        ents.append(" ".join(cur))
    return ents


def extract_features(question, dense_hits, bm25_hits):
    d = np.array([h["score"] for h in dense_hits[:5]])
    b = np.array([h["score"] for h in bm25_hits[:5]])
    d_ids = [h["id"] for h in dense_hits[:5]]
    b_ids = [h["id"] for h in bm25_hits[:5]]

    q_clean = f" {_clean(question)} "
    titles = [_title_key(h["title"]) for h in dense_hits[:5]]
    in_q = [f" {t} " in q_clean for t in titles]

    ents = _entities(question)
    top_text = " ".join(h["text"] for h in dense_hits[:5])
    top_clean = f" {_clean(top_text)} "
    ent_cov = np.mean([f" {_clean(e)} " in top_clean for e in ents]) if ents else 1.0
    ent_in_title = np.mean([any(_clean(e) in t for t in titles) for e in ents]) if ents else 1.0

    q_tok = set(tokenize(question))
    tok_cov = len(q_tok & set(tokenize(top_text))) / max(len(q_tok), 1)

    return np.array([
        d[0], d[0] - d[1], d.mean(), d[0] - d[-1],
        b[0], (b[0] - b[1]) / (b[0] + 1e-9),
        len(set(d_ids) & set(b_ids)) / 5, float(d_ids[0] == b_ids[0]), len(question.split()),
        sum(in_q), sum(in_q[:2]), len(ents), ent_cov, ent_in_title, tok_cov,
        float(any(w in COMPARE_WORDS for w in q_clean.split())),
        d[1] - d[2],
    ], dtype=float)