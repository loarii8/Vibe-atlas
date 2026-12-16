
from pathlib import Path

import pandas as pd
from datasets import load_dataset

from vibe_atlas.config import (
    DATASET_ID,
    DEFAULT_SAMPLE_SIZE,
    PROCESSED_DIR,
    RANDOM_SEED,
)
from vibe_atlas.data.clean import normalize_movies


MINIMUM_OVERVIEW_LENGTH = 40

RAW_PROCESSED_FILENAME = "movies.parquet"
ENGLISH_PROCESSED_FILENAME = "movies_english.parquet"


def prepare_dataset(
    limit: int = DEFAULT_SAMPLE_SIZE,
    seed: int = RANDOM_SEED,
) -> Path:
    """
    Download, clean, and prepare a reproducible movie sample.

    The resulting file contains the original selected records.
    Language filtering is handled separately.
    """

    if limit < 1:
        raise ValueError("limit must be at least 1")

    print(f"Loading dataset: {DATASET_ID}")

    dataset = load_dataset(DATASET_ID, split="train")

    required_columns = {
        "title",
        "release_year",
        "overview",
    }

    missing_columns = required_columns - set(dataset.column_names)

    if missing_columns:
        raise RuntimeError(
            "Dataset is missing required columns: "
            f"{sorted(missing_columns)}"
        )

    if limit > len(dataset):
        raise ValueError(
            f"Requested {limit:,} movies, "
            f"but only {len(dataset):,} are available."
        )

    print(f"Available records: {len(dataset):,}")
    print("Converting dataset to DataFrame...")

    frame = dataset.to_pandas()

    # Preserve the original dataset row positions as stable IDs.
    frame.insert(0, "id", frame.index.astype(str))

    print("Normalizing movie records...")

    cleaned = normalize_movies(frame)

    print("Filtering short descriptions...")

    cleaned = cleaned[
        cleaned["overview"].str.len() >= MINIMUM_OVERVIEW_LENGTH
    ].reset_index(drop=True)

    if cleaned.empty:
        raise RuntimeError(
            "No usable movie descriptions were found."
        )

    if limit > len(cleaned):
        raise ValueError(
            f"Requested {limit:,} movies, "
            f"but only {len(cleaned):,} usable records remain."
        )

    print(f"Usable records: {len(cleaned):,}")
    print(f"Selecting {limit:,} movies...")
    print(f"Random seed: {seed}")

    sample = (
        cleaned
        .sample(n=limit, random_state=seed)
        .reset_index(drop=True)
    )

    target = PROCESSED_DIR / RAW_PROCESSED_FILENAME
    target.parent.mkdir(parents=True, exist_ok=True)

    sample.to_parquet(target, index=False)

    print("\nDATASET PREPARATION COMPLETE")
    print("=" * 40)
    print(f"Source records: {len(dataset):,}")
    print(f"Usable records: {len(cleaned):,}")
    print(f"Selected records: {len(sample):,}")
    print(f"Saved file: {target}")

    return target


def load_processed_movies(
    path: Path | None = None,
) -> pd.DataFrame:
    """
    Load the English-only movie dataset by default.

    A custom path can be supplied when another processed
    dataset is needed.
    """

    source = (
        Path(path)
        if path is not None
        else PROCESSED_DIR / ENGLISH_PROCESSED_FILENAME
    )

    if not source.exists():
        raise FileNotFoundError(
            f"Movie dataset not found: {source}\n"
            "Prepare and validate the English dataset first."
        )

    frame = pd.read_parquet(source)

    required_columns = {
        "id",
        "title",
        "overview",
        "search_text",
    }

    missing_columns = required_columns - set(frame.columns)

    if missing_columns:
        raise ValueError(
            "Processed dataset is missing required columns: "
            f"{sorted(missing_columns)}"
        )

    if frame.empty:
        raise ValueError(
            f"Processed dataset is empty: {source}"
        )

    if frame["id"].isna().any():
        raise ValueError(
            "Processed dataset contains missing movie IDs."
        )

    if frame["search_text"].isna().any():
        raise ValueError(
            "Processed dataset contains missing search text."
        )

    print(f"Loaded {len(frame):,} movies.")
    print(f"Dataset: {source}")

    return frame
