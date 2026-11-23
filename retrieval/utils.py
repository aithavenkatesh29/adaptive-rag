import json
import config


def load_corpus():
    with open(config.CORPUS_PATH) as f:
        return [json.loads(line) for line in f]


def load_questions(split=None):
    with open(config.QUESTIONS_PATH) as f:
        qs = [json.loads(line) for line in f]
    return [q for q in qs if split is None or q["split"] == split]