import json
import random
from datasets import load_dataset
from tqdm import tqdm
import config


def chunk_text(text, size, overlap):
    """Split text into word windows. Short paragraphs stay as one chunk."""
    words = text.split()
    if len(words) <= size:
        return [text]
    chunks, step = [], size - overlap
    for start in range(0, len(words), step):
        piece = words[start:start + size]
        chunks.append(" ".join(piece))
        if start + size >= len(words):
            break
    return chunks


def main():
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    random.seed(config.SEED)
    indices = random.sample(range(len(ds)), config.NUM_QUESTIONS)

    corpus = {}      # chunk_id -> record (dedupes paragraphs shared across questions)
    questions = []

    for n, i in enumerate(tqdm(indices, desc="Processing")):
        ex = ds[i]

        # Corpus: every paragraph in this question's context
        for title, sents in zip(ex["context"]["title"], ex["context"]["sentences"]):
            paragraph = "".join(sents).strip()
            if not paragraph:
                continue
            for j, chunk in enumerate(chunk_text(paragraph, config.CHUNK_WORDS, config.CHUNK_OVERLAP)):
                cid = f"{title}::{j}"
                if cid not in corpus:
                    corpus[cid] = {"id": cid, "title": title, "text": f"{title}. {chunk}"}

        # Question record, with gold supporting titles for retrieval metrics
        questions.append({
            "qid": ex["id"],
            "question": ex["question"],
            "answer": ex["answer"],
            "type": ex["type"],          # bridge or comparison
            "level": ex["level"],        # easy / medium / hard
            "gold_titles": sorted(set(ex["supporting_facts"]["title"])),
            "split": "dev" if n < config.NUM_DEV else "test",
        })

    with open(config.CORPUS_PATH, "w") as f:
        for rec in corpus.values():
            f.write(json.dumps(rec) + "\n")

    with open(config.QUESTIONS_PATH, "w") as f:
        for q in questions:
            f.write(json.dumps(q) + "\n")

    n_dev = sum(q["split"] == "dev" for q in questions)
    print(f"Corpus chunks: {len(corpus)}")
    print(f"Questions: {len(questions)} (dev={n_dev}, test={len(questions) - n_dev})")


if __name__ == "__main__":
    main()