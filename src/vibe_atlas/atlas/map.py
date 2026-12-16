
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px

from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from umap import UMAP

from vibe_atlas.config import ATLAS_DIR, RANDOM_SEED
from vibe_atlas.data.clean import dataframe_fingerprint

def label_clusters(
    frame: pd.DataFrame,
    cluster_ids: np.ndarray,
) -> dict[int, str]:
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    unique_clusters = sorted(np.unique(cluster_ids))

    # Analyse actual movie descriptions.
    documents = []

    for cluster_id in unique_clusters:
        positions = np.flatnonzero(cluster_ids == cluster_id)

        descriptions = (
            frame.iloc[positions]["overview"]
            .fillna("")
            .astype(str)
        )

        documents.append(" ".join(descriptions))

    # Remove generic and irrelevant words.
    extra_stopwords = {
        "movie", "movies", "film", "films",
        "story", "stories", "year", "title",
        "overview", "tagline", "genres", "keywords",
        "one", "two", "also", "new", "life",
    }

    stopwords = ENGLISH_STOP_WORDS.union(extra_stopwords)

    vectorizer = TfidfVectorizer(
        stop_words=list(stopwords),
        ngram_range=(1, 2),
        max_features=10000,
        max_df=0.9,
        min_df=1,
        sublinear_tf=True,
    )

    try:
        matrix = vectorizer.fit_transform(documents)
        terms = vectorizer.get_feature_names_out()

    except ValueError:
        return {
            int(cluster_id): f"{int(cluster_id) + 1:02d} · Unclassified"
            for cluster_id in unique_clusters
        }

    labels = {}

    for row_index, cluster_id in enumerate(unique_clusters):
        scores = matrix[row_index].toarray().ravel()

        best_indices = np.argsort(-scores, kind="stable")

        best_terms = [
            terms[index]
            for index in best_indices
            if scores[index] > 0
        ][:3]

        theme = ", ".join(best_terms) if best_terms else "Unclassified"

        # Unique cluster numbers prevent Plotly from merging legend entries.
        labels[int(cluster_id)] = (
            f"{int(cluster_id) + 1:02d} · {theme}"
        )

    return labels
