import json
from llm import chat

GEN_SYS = (
    "Answer the question using ONLY the numbered passages. "
    "Give a short answer (an entity, a few words, or yes/no), not a sentence. "
    "Cite the passage numbers you used. If the passages do not contain enough "
    'information, set "answerable" to false. '
    'Respond as JSON: {"answer": "...", "citations": [1, 2], "answerable": true}'
)


def generate_answer(question, hits, abstain=True, max_chars=600):
    passages = "\n".join(f"[{i+1}] {h['text'][:max_chars]}" for i, h in enumerate(hits))
    resp = chat(
        [{"role": "system", "content": GEN_SYS},
         {"role": "user", "content": f"Question: {question}\n\nPassages:\n{passages}"}],
        json_mode=True, max_tokens=150,
    )
    try:
        d = json.loads(resp["text"])
        answer = str(d.get("answer", "")).strip()
        answerable = bool(d.get("answerable", True)) and bool(answer)
        cites = [c for c in d.get("citations", []) if isinstance(c, int)]
    except Exception:
        answer, answerable, cites = "", False, []
    if abstain and not answerable:
        answer = "Insufficient information"
    return {"answer": answer, "citations": cites, "answerable": answerable, "resp": resp}