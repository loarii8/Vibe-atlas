import numpy as np
import pandas as pd
import pytest

class FakeEmbedder:
    model_id = "fake-model"
    def encode_query(self, text):
        return np.array([0., 1.], dtype=np.float32) if "winter" in text else np.array([1., 0.], dtype=np.float32)

@pytest.fixture
def fake_embedder(): return FakeEmbedder()

@pytest.fixture
def movie_frame():
    return pd.DataFrame({"id": ["1", "2", "3"], "title": ["Warm", "Winter", "Mixed"],
                         "overview": ["warm", "cold", "both"],
                         "search_text": ["warm", "cold", "both"]})
