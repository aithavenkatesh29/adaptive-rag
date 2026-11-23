import json
from llm import chat

REWRITE_SYS = (
    "You rewrite questions into better search queries for a Wikipedia-paragraph retriever. "
    "Make the query explicit and self-contained, keep all named entities, and do not change the meaning. "
    'Respond as JSON: {"query": "..."}'
)

FOLLOWUP_SYS = (
    "You help with multi-hop question answering. Given a question and the passages retrieved so far, "
    "write ONE short search query for the missing piece of information needed to answer the question "
    "(for example, the entity that bridges the first passage to the answer). "
    "Use specific names from the passages when they help. "
    'Respond as JSON: {"query": "..."}'
)


def _parse(resp, fallback):
    try:
        q = json.loads(resp["text"])["query"].strip()
        return q or fallback
    except Exception:
        return fallback          # always fall back to the original query


def rewrite_query(question):
    """Standalone rewrite: clearer, self-contained query."""
    resp = chat(
        [{"role": "system", "content": REWRITE_SYS},
         {"role": "user", "content": question}],
        json_mode=True,
    )
    return _parse(resp, question), resp


def followup_query(question, hits, missing=None, max_chars=500):
    """Second-hop query, conditioned on what was already retrieved."""
    passages = "\n".join(f"[{i+1}] {h['text'][:max_chars]}" for i, h in enumerate(hits))
    user = f"Question: {question}\n\nPassages:\n{passages}"
    if missing:
        user += f"\n\nKnown gap: {missing}"
    resp = chat(
        [{"role": "system", "content": FOLLOWUP_SYS},
         {"role": "user", "content": user}],
        json_mode=True,
    )
    return _parse(resp, question), resp


if __name__ == "__main__":
    q = "Which magazine was started first, Arthur's Magazine or First for Women?"
    print(rewrite_query(q)[0])