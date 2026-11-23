from retrieval.dense import DenseRetriever
from retrieval.sparse import BM25Retriever
from router.adaptive_v2 import AdaptiveRAGv2

rag = AdaptiveRAGv2(DenseRetriever(), BM25Retriever(), t=0.5)
out = rag.run("Which magazine was started first, Arthur's Magazine or First for Women?")
print("Answer:", out["answer"], "| cited passages:", out["citations"])
print("Trace:", out["trace"])