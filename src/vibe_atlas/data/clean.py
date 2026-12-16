
from __future__ import annotations

import hashlib
import re
from typing import Any

import pandas as pd


TEXT_COLUMNS = ("overview", "tagline", "genres", "keywords")


def clean_text(value: Any) -> str:
    if value is None:
        return ""

    if isinstance(value, (list, tuple, set)):
        parts = [clean_text(item) for item in value]
        return ", ".join(part for part in parts if part)

    if isinstance(value, dict):
        for key in ("name", "title", "value"):
            if key in value:
                return clean_text(value[key])

        parts = [clean_text(item) for item in value.values()]
        return ", ".join(part for part in parts if part)

    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass

    text = str(value).strip()

    if text.lower() in {"nan", "none", "null", "nat"}:
        return ""

    return re.sub(r"\s+", " ", text)


def normalize_movies(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"title", "overview"}
    missing = required - set(frame.columns)

    if missing:
        raise ValueError(
            f"Dataset is missing required columns: {sorted(missing)}"
        )

    result = pd.DataFrame(index=frame.index)

    if "id" in frame:
        result["id"] = frame["id"].map(clean_text)
    else:
        result["id"] = frame.index.astype(str)

    result["title"] = frame["title"].map(clean_text)

    for column in TEXT_COLUMNS:
        result[column] = (
            frame[column].map(clean_text)
            if column in frame
            else ""
        )

    if "release_year" in frame:
        result["release_date"] = frame["release_year"].map(clean_text)
    elif "release_date" in frame:
        result["release_date"] = frame["release_date"].map(clean_text)
    else:
        result["release_date"] = ""

    def compose(row: pd.Series) -> str:
        parts = [f"Title: {row['title']}"]

        if row["release_date"]:
            parts.append(f"Year: {row['release_date']}")

        for column in TEXT_COLUMNS:
            if row[column]:
                parts.append(f"{column.title()}: {row[column]}")

        return ". ".join(parts)

    result["search_text"] = result.apply(compose, axis=1)

    result = result[
        (result["id"] != "")
        & (result["title"] != "")
        & (result["overview"] != "")
    ]

    return (
        result
        .drop_duplicates(subset=["id"])
        .reset_index(drop=True)
    )


def dataframe_fingerprint(frame: pd.DataFrame) -> str:
    digest = hashlib.sha256()

    for item_id, text in frame[
        ["id", "search_text"]
    ].itertuples(index=False, name=None):
        digest.update(str(item_id).encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(text).encode("utf-8"))
        digest.update(b"\n")

    return digest.hexdigest()
