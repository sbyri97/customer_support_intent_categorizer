import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from joblib import dump, load
from typing import Tuple

from .config import PROCESSED_DATA_PATH, MODELS_DIR, TEXT_COLUMN
from .preprocessing import preprocess_text


TFIDF_PATH = MODELS_DIR / "tfidf_vectorizer.joblib"


def load_processed_data(path: str | None = None) -> pd.DataFrame:
    csv_path = path or PROCESSED_DATA_PATH
    return pd.read_csv(csv_path)


def build_tfidf_vectorizer(
    df: pd.DataFrame, max_features: int = 20000
) -> Tuple[TfidfVectorizer, "scipy.sparse.csr_matrix"]:
    print("Preprocessing text...")
    df["text_clean"] = df[TEXT_COLUMN].astype(str).apply(preprocess_text)

    print("Fitting TF-IDF...")
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
    )
    X = vectorizer.fit_transform(df["text_clean"])
    return vectorizer, X


def save_tfidf_vectorizer(vectorizer: TfidfVectorizer, path=TFIDF_PATH) -> None:
    dump(vectorizer, path)
    print(f"Saved TF-IDF vectorizer to {path}")


def load_tfidf_vectorizer(path=TFIDF_PATH) -> TfidfVectorizer:
    return load(path)


if __name__ == "__main__":
    df = load_processed_data()
    vec, X = build_tfidf_vectorizer(df)
    save_tfidf_vectorizer(vec)
    print(f"TF-IDF matrix shape: {X.shape}")
