from __future__ import annotations
import json, os
from pathlib import Path
import numpy as np
from vibe_atlas.config import CACHE_DIR, MODEL_ID
from vibe_atlas.data.clean import dataframe_fingerprint

def save_embedding_cache(embeddings: np.ndarray, frame, model_id: str = MODEL_ID,
                         cache_dir: Path = CACHE_DIR) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    vectors = np.asarray(embeddings, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != len(frame):
        raise ValueError("Need a 2D embedding matrix with one vector per record.")
    metadata = {"model_id": model_id, "dataset_fingerprint": dataframe_fingerprint(frame),
                "item_count": len(frame), "embedding_dimension": vectors.shape[1], "normalized": True}
    vp, mp = cache_dir / "text_embeddings.npy", cache_dir / "text_metadata.json"
    vt, mt = cache_dir / "text_embeddings.npy.tmp", cache_dir / "text_metadata.json.tmp"
    with vt.open("wb") as handle:
        np.save(handle, vectors)
    mt.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    os.replace(vt, vp); os.replace(mt, mp)

def load_embedding_cache(frame, model_id: str = MODEL_ID, cache_dir: Path = CACHE_DIR) -> np.ndarray:
    vp, mp = cache_dir / "text_embeddings.npy", cache_dir / "text_metadata.json"
    if not vp.exists() or not mp.exists():
        raise FileNotFoundError("Embedding cache missing. Run 'vibe-atlas build-index'.")
    metadata = json.loads(mp.read_text(encoding="utf-8"))
    expected = {"model_id": model_id, "dataset_fingerprint": dataframe_fingerprint(frame),
                "item_count": len(frame)}
    mismatch = [key for key, value in expected.items() if metadata.get(key) != value]
    if mismatch:
        raise ValueError("Cache mismatch (" + ", ".join(mismatch) + "). Rebuild the index.")
    vectors = np.load(vp, allow_pickle=False)
    if vectors.ndim != 2 or vectors.shape != (len(frame), metadata.get("embedding_dimension")):
        raise ValueError("Embedding cache shape is invalid. Rebuild the index.")
    return np.asarray(vectors, dtype=np.float32)
