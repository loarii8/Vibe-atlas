from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
CACHE_DIR = DATA_DIR / "cache"
ATLAS_DIR = DATA_DIR / "atlas"

DATASET_ID = "mt0rm0/movie_descriptors"
MODEL_ID = "BAAI/bge-small-en-v1.5"

# BGE v1.5 retrieval instruction: apply to short search queries, not corpus texts.
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

DEFAULT_SAMPLE_SIZE = 5000
RANDOM_SEED = 42