import time
from llm import chat
from retrieval.rewrite import rewrite_query, followup_query
from retrieval.merge import merge
from generation.answer import generate_answer

NO_RET_SYS = ("Answer the question with a short answer (an entity, a few words, or yes/no). "
              "No explanation.")


def _tok(r):
    return r["prompt_tokens"] + r["completion_tokens"]


def _result(t0, answer, hits, trace, citations=None, answerable=True):
    trace["latency"] = time.perf_counter() - t0
    return {"answer": answer, "hits": hits, "citations": citations or [],
            "answerable": answerable, "trace": trace}


class NoRetrieval:
    def run(self, question):
        t0 = time.perf_counter()
        r = chat([{"role": "system", "content": NO_RET_SYS},
                  {"role": "user", "content": question}], max_tokens=60)
        trace = {"path": ["no_retrieval"], "llm_calls": 1, "tokens": _tok(r), "retrieval_calls": 0}
        return _result(t0, r["text"].strip(), [], trace)


class NaiveRAG:
    def __init__(self, dense, k=5):
        self.dense, self.k = dense, k

    def run(self, question):
        t0 = time.perf_counter()
        hits = self.dense.search(question, k=self.k)
        g = generate_answer(question, hits, abstain=False)
        trace = {"path": ["naive"], "llm_calls": 1, "tokens": _tok(g["resp"]), "retrieval_calls": 1}
        return _result(t0, g["answer"], hits, trace, g["citations"], g["answerable"])


class AlwaysFollowup:
    def __init__(self, dense):
        self.dense = dense

    def run(self, question):
        t0 = time.perf_counter()
        hits = self.dense.search(question, k=5)
        fq, r = followup_query(question, hits)
        hits = merge(hits, self.dense.search(fq, k=5), limit=10)
        g = generate_answer(question, hits, abstain=False)
        trace = {"path": ["always_followup"], "llm_calls": 2,
                 "tokens": _tok(r) + _tok(g["resp"]), "retrieval_calls": 2}
        return _result(t0, g["answer"], hits, trace, g["citations"], g["answerable"])


class DoEverything:
    def __init__(self, hybrid, reranker):
        self.hybrid, self.reranker = hybrid, reranker

    def _retrieve(self, q):
        return self.reranker.rerank(q, self.hybrid.search(q, k=20), top_k=5)

    def run(self, question):
        t0 = time.perf_counter()
        rq, r1 = rewrite_query(question)
        hits = self._retrieve(rq)
        fq, r2 = followup_query(question, hits)
        hits = merge(hits, self._retrieve(fq), limit=10)
        g = generate_answer(question, hits, abstain=False)
        trace = {"path": ["everything"], "llm_calls": 3,
                 "tokens": _tok(r1) + _tok(r2) + _tok(g["resp"]), "retrieval_calls": 2}
        return _result(t0, g["answer"], hits, trace, g["citations"], g["answerable"])