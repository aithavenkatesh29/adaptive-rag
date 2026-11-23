import copy
import time
from evaluator.features import extract_features
from evaluator.sufficiency import HeuristicEvaluator, llm_judge
from retrieval.rewrite import followup_query
from retrieval.merge import merge
from generation.answer import generate_answer

T_LOW, T_HIGH = 0.25, 0.65
MAX_ROUNDS = 2


def _tok(r):
    return r["prompt_tokens"] + r["completion_tokens"]


class AdaptiveRAG:
    def __init__(self, dense, bm25, t_low=T_LOW, t_high=T_HIGH,
                 max_rounds=MAX_ROUNDS, abstain=True):
        self.dense, self.bm25 = dense, bm25
        self.evaluator = HeuristicEvaluator()
        self.t_low, self.t_high = t_low, t_high
        self.max_rounds, self.abstain = max_rounds, abstain
        self._phase = {}        # question -> (hits, trace) before generation

    def _gather(self, question):
        t0 = time.perf_counter()
        trace = {"path": [], "llm_calls": 0, "tokens": 0, "retrieval_calls": 1}

        hits = self.dense.search(question, k=5)
        bm = self.bm25.search(question, k=5)
        p = self.evaluator.score(extract_features(question, hits, bm))
        trace["p_sufficient"] = round(p, 3)

        missing = ""
        if p >= self.t_high:
            sufficient = True
            trace["path"].append("heuristic_skip")
        elif p <= self.t_low:
            sufficient = False
            trace["path"].append("heuristic_escalate")
        else:
            sufficient, missing, r = llm_judge(question, hits)
            trace["llm_calls"] += 1
            trace["tokens"] += _tok(r)
            trace["path"].append("judge_ok" if sufficient else "judge_escalate")

        rounds = 0
        while not sufficient and rounds < self.max_rounds:
            fq, r = followup_query(question, hits, missing or None)
            trace["llm_calls"] += 1
            trace["tokens"] += _tok(r)
            hits = merge(hits, self.dense.search(fq, k=5), limit=10)
            trace["retrieval_calls"] += 1
            rounds += 1
            trace["path"].append(f"followup_{rounds}")
            if rounds < self.max_rounds:
                sufficient, missing, r = llm_judge(question, hits)
                trace["llm_calls"] += 1
                trace["tokens"] += _tok(r)

        trace["rounds"] = rounds
        trace["latency"] = time.perf_counter() - t0
        return hits, trace

    def run(self, question, abstain=None):
        abstain = self.abstain if abstain is None else abstain
        if question not in self._phase:
            self._phase[question] = self._gather(question)
        hits, trace = copy.deepcopy(self._phase[question])

        t0 = time.perf_counter()
        out = generate_answer(question, hits, abstain=abstain)
        trace["llm_calls"] += 1
        trace["tokens"] += _tok(out["resp"])
        trace["latency"] += time.perf_counter() - t0
        return {"answer": out["answer"], "citations": out["citations"],
                "answerable": out["answerable"], "hits": hits, "trace": trace}