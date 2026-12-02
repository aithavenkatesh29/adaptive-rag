import sys
from retrieval.dense import DenseRetriever
from retrieval.sparse import BM25Retriever
from retrieval.utils import load_questions
from router.adaptive_v2 import AdaptiveRAGv2
from baselines.systems import NaiveRAG

qs = load_questions(split="test")[:400]
dense, bm25 = DenseRetriever(), BM25Retriever()
adaptive = AdaptiveRAGv2(dense, bm25, t=0.6, safety_net=False)
naive = NaiveRAG(dense)

for idx in map(int, sys.argv[1:]):
    q = qs[idx]
    print("\nQ:", q["question"])
    input("  [Enter to run naive RAG] ")
    n = naive.run(q["question"])
    print(f"  Naive RAG : {n['answer']}   ({n['trace']['tokens']:.0f} tokens)")
    input("  [Enter to run adaptive RAG] ")
    a = adaptive.run(q["question"]); t = a["trace"]
    print(f"  Evaluator : P(sufficient) = {t['p_sufficient']}  ->  {' > '.join(t['path'])}")
    if "followup_query" in t:
        print(f"  Follow-up : {t['followup_query']}")
    print(f"  Adaptive  : {a['answer']}   ({t['tokens']:.0f} tokens)")
    print(f"  Gold      : {q['answer']}")