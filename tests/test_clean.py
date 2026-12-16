import pandas as pd
import pytest
from vibe_atlas.data.clean import normalize_movies

def test_normalize_builds_search_text():
    frame = pd.DataFrame({"id": [1], "title": [" Winter  Light "], "overview": ["A quiet story."], "genres": ["Drama"]})
    result = normalize_movies(frame)
    assert result.iloc[0].title == "Winter Light"
    assert "Overview: A quiet story." in result.iloc[0].search_text

def test_title_is_required():
    with pytest.raises(ValueError): normalize_movies(pd.DataFrame({"overview": ["x"]}))
