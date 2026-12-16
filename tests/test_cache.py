import numpy as np
import pytest
from vibe_atlas.embeddings.cache import load_embedding_cache, save_embedding_cache

def test_cache_round_trip(tmp_path, movie_frame):
    values = np.array([[1, 0], [0, 1], [.7, .7]], dtype=np.float32)
    save_embedding_cache(values, movie_frame, "fake", tmp_path)
    loaded = load_embedding_cache(movie_frame, "fake", tmp_path)
    np.testing.assert_allclose(loaded, values)

def test_cache_rejects_wrong_model(tmp_path, movie_frame):
    values = np.ones((3, 2), dtype=np.float32)
    save_embedding_cache(values, movie_frame, "model-a", tmp_path)
    with pytest.raises(ValueError, match="model_id"):
        load_embedding_cache(movie_frame, "model-b", tmp_path)
