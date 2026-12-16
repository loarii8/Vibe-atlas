
from collections import Counter
from pathlib import Path

import pandas as pd
from lingua import Language, LanguageDetectorBuilder


DATA_PATH = Path("data/processed/movies.parquet")
REPORT_PATH = Path("data/processed/language_report.csv")

CONFIDENCE_THRESHOLD = 0.80

detector = LanguageDetectorBuilder.from_all_languages().build()


def classify_language(text: str) -> tuple[str, float]:
    results = detector.compute_language_confidence_values(text)

    if not results:
        return "UNKNOWN", 0.0

    best = results[0]

    return str(best.language), best.value


def main():
    frame = pd.read_parquet(DATA_PATH)

    print(f"Checking {len(frame):,} movie descriptions...")

    classifications = [
        classify_language(text)
        for text in frame["overview"]
    ]

    frame["detected_language"] = [
        language for language, confidence in classifications
    ]

    frame["language_confidence"] = [
        confidence for language, confidence in classifications
    ]

    frame["language_status"] = "uncertain"

    english = (
        frame["detected_language"].eq(str(Language.ENGLISH))
        & frame["language_confidence"].ge(CONFIDENCE_THRESHOLD)
    )

    other = (
        frame["detected_language"].ne(str(Language.ENGLISH))
        & frame["language_confidence"].ge(CONFIDENCE_THRESHOLD)
    )

    frame.loc[english, "language_status"] = "english"
    frame.loc[other, "language_status"] = "other"

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(REPORT_PATH, index=False)

    print("\nLANGUAGE VALIDATION")
    print("=" * 35)

    for status, count in Counter(
        frame["language_status"]
    ).most_common():
        print(f"{status}: {count:,}")

    print(f"\nEnglish records: {english.sum():,}")
    print(f"Other-language records: {other.sum():,}")
    print(f"Uncertain records: {(~(english | other)).sum():,}")

    print(f"\nReport saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
