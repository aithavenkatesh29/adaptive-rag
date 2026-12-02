import json, random
from retrieval.utils import load_questions
from eval.metrics import em

def load(name):
    with open(f"results/{name}.jsonl") as f:
        return {r["qid"]: r for r in map(json.loads, f)}

qs = load_questions(split="test")[:400]
N, F, A = load("naive_rag"), load("always_followup"), load("adaptive_v2_t0.6_nosafety")
SYSTEMS = (("Naive top-5", N), ("Always follow-up", F), ("Adaptive", A))

def ok(r, q):
    return em(r["answer"], q["answer"]) == 1.0

def first_path(q):
    return A[q["qid"]]["trace"]["path"][0]

def show(q, tag):
    print("=" * 80)
    print(f"{tag}   (test index {qs.index(q)})")
    print("Q:", q["question"])
    print("Gold answer:", q["answer"], "| gold paragraphs:", q["gold_titles"])
    for name, R in SYSTEMS:
        r = R[q["qid"]]; t = r["trace"]
        both = set(q["gold_titles"]) <= set(r["titles"])
        print(f"  {name:<17} {'RIGHT' if ok(r, q) else 'wrong':<6} {r['answer'][:38]:<38} "
              f"tokens={t['tokens']:<5.0f} both-gold={both}")
    t = A[q["qid"]]["trace"]
    print("  Adaptive path:", " > ".join(t["path"]), "| P(sufficient) =", t.get("p_sufficient"))

rescued = [q for q in qs if not ok(N[q["qid"]], q) and ok(A[q["qid"]], q) and first_path(q) == "escalate"]
saved   = [q for q in qs if ok(N[q["qid"]], q) and ok(A[q["qid"]], q) and first_path(q) == "skip"]
failed  = [q for q in qs if not ok(A[q["qid"]], q) and first_path(q) == "escalate"]
print(f"rescued={len(rescued)}  saved={len(saved)}  still wrong after escalating={len(failed)}")

random.seed(15)                      # change the seed to see other examples
for tag, pool, k in (("RESCUED by the follow-up", rescued, 2),
                     ("SKIPPED: cheap and correct", saved, 1),
                     ("HONEST FAILURE", failed, 1)):
    for q in random.sample(pool, min(k, len(pool))):
        show(q, tag)

print("\n" + "=" * 80)
for name, R in SYSTEMS:
    e = [ok(R[q["qid"]], q) for q in qs]
    tk = [R[q["qid"]]["trace"]["tokens"] for q in qs]
    print(f"{name:<17} EM={sum(e)/len(qs):.3f}  tokens/query={sum(tk)/len(qs):.0f}")