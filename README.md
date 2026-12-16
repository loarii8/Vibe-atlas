# Vibe Atlas — Phase 2

Local-first semantic search over movie descriptions. This phase includes data preparation, BGE embeddings, cosine search, a validated embedding cache, a CLI, and offline tests. UMAP, photo search, Gradio, and Ollama are later phases.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
pytest
```

## Prepare the selected movie collection

Dataset: [DataForGood/observatoire_des_imaginaires_movies](https://huggingface.co/datasets/DataForGood/observatoire_des_imaginaires_movies), CC BY 4.0. Its dataset card currently lists about 1.07 million rows and an approximately 175 MB download. This command downloads the source and saves a reproducible sample of at most 5,000 records:

```bash
vibe-atlas prepare-data --limit 5000
```

The loader keeps title, overview, tagline, genres, keywords, and release date. It drops rows without a useful title/description.

## Build the embedding index

```bash
vibe-atlas build-index
```

This first run downloads `BAAI/bge-small-en-v1.5` (the model repository lists about 401 MB total; actual transfer can vary). It runs on CPU and stores vectors plus model/data metadata in `data/cache/`. Searches reuse the cache; they do not re-embed the whole collection.

Model card: https://huggingface.co/BAAI/bge-small-en-v1.5

## Search

```bash
vibe-atlas search "a quiet, melancholic story set in winter"
vibe-atlas search "a tense mystery in a rainy city" --top-k 8
```

The BGE retrieval instruction is applied to the query only, not the movie descriptions. Scores are ranking signals, not probabilities.

## Notes

- Tests use a fake embedder and do not download models or datasets.
- Queries are not logged; no server or share link is started.
- The dataset is CC BY 4.0. Preserve required attribution and review the source card before redistributing processed records.
- Do not commit downloaded data, model files, or caches. See `.gitignore`.
- If the model or dataset fingerprint changes, the cache is rejected and must be rebuilt.
