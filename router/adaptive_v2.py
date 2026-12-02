import time
from evaluator.features import extract_features
from evaluator.sufficiency import HeuristicEvaluator
from retrieval.rewrite import followup_query
from retrieval.merge import merge
from generation.answer import generate_answer


def _tok(r):
    return r["prompt_tokens"] + r["completion_tokens"]


class AdaptiveRAGv2:
    """Heuristic gate + generation-time safety net. Never calls an LLM judge."""

    def __init__(self, dense, bm25, t=0.5, safety_net=True):
        self.dense, self.bm25 = dense, bm25
        self.evaluator = HeuristicEvaluator()
        self.t, self.safety_net = t, safety_net

    def run(self, question):
        t0 = time.perf_counter()
        trace = {"path": [], "llm_calls": 0, "tokens": 0, "retrieval_calls": 1}

        hits = self.dense.search(question, k=5)
        bm = self.bm25.search(question, k=5)
        p = self.evaluator.score(extract_features(question, hits, bm))
        trace["p_sufficient"] = round(p, 3)

        out = None
        if p >= self.t:                                   # evidence looks sufficient
            trace["path"].append("skip")
            out = generate_answer(question, hits, abstain=False)
            trace["llm_calls"] += 1
            trace["tokens"] += _tok(out["resp"])
            if self.safety_net and not out["answerable"]:  # generator disagrees
                trace["path"].append("safety_net")
                out = None
        else:
            trace["path"].append("escalate")

        if out is None:                                   # one follow-up round
            fq, r = followup_query(question, hits)
            trace["followup_query"] = fq
            trace["llm_calls"] += 1
            trace["tokens"] += _tok(r)
            hits = merge(hits, self.dense.search(fq, k=5), limit=10)
            trace["retrieval_calls"] += 1
            out = generate_answer(question, hits, abstain=False)
            trace["llm_calls"] += 1
            trace["tokens"] += _tok(out["resp"])

        trace["latency"] = time.perf_counter() - t0
        return {"answer": out["answer"], "citations": out["citations"],
                "answerable": out["answerable"], "hits": hits, "trace": trace}