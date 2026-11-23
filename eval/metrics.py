import re, string, collections, json
from llm import chat


def norm(s):
    s = s.lower()
    s = "".join(c for c in s if c not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def em(pred, gold):
    return float(norm(pred) == norm(gold))


def f1(pred, gold):
    p, g = norm(pred).split(), norm(gold).split()
    n = sum((collections.Counter(p) & collections.Counter(g)).values())
    if n == 0:
        return 0.0
    prec, rec = n / len(p), n / len(g)
    return 2 * prec * rec / (prec + rec)


FAITH_SYS = ("You check whether an answer is supported by the given passages alone, "
             "ignoring any outside knowledge. Multi-hop answers may combine several passages. "
             'Respond as JSON: {"supported": true/false}')


def faithful(question, answer, contexts, max_chars=500):
    passages = "\n".join(f"[{i+1}] {c[:max_chars]}" for i, c in enumerate(contexts))
    r = chat([{"role": "system", "content": FAITH_SYS},
              {"role": "user", "content": f"Question: {question}\nAnswer: {answer}\n\nPassages:\n{passages}"}],
             json_mode=True, max_tokens=30)
    try:
        return bool(json.loads(r["text"]).get("supported"))
    except Exception:
        return False