import os
from dotenv import load_dotenv

load_dotenv()

# Paths
DATA_DIR = "data"
CORPUS_PATH = f"{DATA_DIR}/corpus.jsonl"
QUESTIONS_PATH = f"{DATA_DIR}/questions.jsonl"

# Dataset
NUM_QUESTIONS = 700      # total sampled from HotpotQA validation
NUM_DEV = 200            # used for evaluator calibration; the rest is test
SEED = 42

# Chunking (HotpotQA paragraphs are short, so most stay as one chunk)
CHUNK_WORDS = 200
CHUNK_OVERLAP = 40

# Models
API_KEY = os.getenv("API_KEY")
LLM_MODEL = "gpt-4o-mini"                    # generation, rewriting, judge
EMBED_MODEL = "BAAI/bge-small-en-v1.5"       # local dense embeddings
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"