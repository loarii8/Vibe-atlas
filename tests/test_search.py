import numpy as np
import pytest
from vibe_atlas.search.text_search import search_movies

def test_search_returns_best_match_first(movie_frame, fake_embedder):
    vectors = np.array([[1, 0], [0, 1], [.7, .7]], dtype=np.float32)
    result = search_movies("winter feeling", movie_frame, vectors, fake_embedder, top_k=2)
    assert result.iloc[0].title == "Winter"
    assert len(result) == 2

def test_empty_query_rejected(movie_frame, fake_embedder):
    with pytest.raises(ValueError): search_movies(" ", movie_frame, np.ones((3, 2)), fake_embedder)
