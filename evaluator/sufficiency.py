import json
import joblib
from llm import chat

MODEL_PATH = "data/sufficiency_lr.joblib"

JUDGE_SYS = (
    "You judge whether retrieved passages contain ALL the information needed to answer a question. "
    "Multi-hop questions often need two passages. "
    'Respond as JSON: {"sufficient": true/false, "missing": "what is missing, or empty"}'
)


class HeuristicEvaluator:
    """Cheap, learned from retrieval signals. Returns P(sufficient)."""
    def __init__(self, path=MODEL_PATH):
        self.model = joblib.load(path)

    def score(self, features):
        return float(self.model.predict_proba(features.reshape(1, -1))[0, 1])


def llm_judge(question, hits, max_chars=500):
    """Stronger but costs one LLM call. Also returns what is missing (useful for follow-up queries)."""
    passages = "\n".join(f"[{i+1}] {h['text'][:max_chars]}" for i, h in enumerate(hits))
    resp = chat(
        [{"role": "system", "content": JUDGE_SYS},
         {"role": "user", "content": f"Question: {question}\n\nPassages:\n{passages}"}],
        json_mode=True,
    )
    try:
        out = json.loads(resp["text"])
        return bool(out.get("sufficient")), out.get("missing", ""), resp
    except Exception:
        return False, "", resp       # when unsure, treat as insufficient