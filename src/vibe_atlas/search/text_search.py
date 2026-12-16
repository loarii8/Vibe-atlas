
import numpy as np
import pandas as pd

from vibe_atlas.embeddings.text import Embedder


def search_movies(
    query: str,
    frame: pd.DataFrame,
    embeddings: np.ndarray,
    embedder: Embedder,
    top_k: int = 10,
) -> pd.DataFrame:

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Search query cannot be empty.")

    if top_k < 1:
        raise ValueError("top_k must be at least 1")

    matrix = np.asarray(embeddings, dtype=np.float32)

    if matrix.ndim != 2:
        raise ValueError(
            "Document embeddings must be a 2D matrix."
        )

    if len(frame) != matrix.shape[0]:
        raise ValueError(
            "Movie rows and embeddings are not aligned."
        )

    if not np.isfinite(matrix).all():
        raise ValueError(
            "Document embeddings contain invalid values."
        )

    if len(frame) == 0:
        return frame.assign(score=pd.Series(dtype=float))

    query_vector = np.asarray(
        embedder.encode_query(query.strip()),
        dtype=np.float32,
    ).reshape(-1)

    if matrix.shape[1] != query_vector.shape[0]:
        raise ValueError(
            "Query and document embedding dimensions do not match."
        )

    if not np.isfinite(query_vector).all():
        raise ValueError(
            "Query embedding contains invalid values."
        )

    scores = matrix @ query_vector

    indices = np.argsort(-scores, kind="stable")[
        :min(top_k, len(frame))
    ]

    result = frame.iloc[indices].copy()
    result["score"] = scores[indices]

    return result.reset_index(drop=True)
