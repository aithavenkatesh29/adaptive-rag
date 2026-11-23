import json, config

questions = [json.loads(l) for l in open(config.QUESTIONS_PATH)]
corpus = [json.loads(l) for l in open(config.CORPUS_PATH)]

print(questions[0])
print(corpus[0])