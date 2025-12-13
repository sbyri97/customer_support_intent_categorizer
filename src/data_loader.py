import pandas as pd
from .config import (
    RAW_DATA_PATH,
    PROCESSED_DATA_PATH,
    TEXT_COLUMN,
    LABEL_COLUMN,
    MIN_TEXT_LENGTH,
)
from .preprocessing import preprocess_text


def load_raw_data(path: str | None = None) -> pd.DataFrame:
    csv_path = path or RAW_DATA_PATH
    df = pd.read_csv(csv_path)
    return df


def basic_cleaning(df: pd.DataFrame) -> pd.DataFrame:

    df = df[[TEXT_COLUMN, LABEL_COLUMN]].copy()

    df = df.dropna(subset=[TEXT_COLUMN])

    df = df[df[TEXT_COLUMN].str.len() >= MIN_TEXT_LENGTH]

    df = df.drop_duplicates(subset=[TEXT_COLUMN])

    print("Preprocessing text and generating text_clean column...")
    df["text_clean"] = df[TEXT_COLUMN].astype(str).apply(preprocess_text)

    return df


def save_processed_data(df: pd.DataFrame, path: str | None = None) -> None:
    out_path = path or PROCESSED_DATA_PATH
    df.to_csv(out_path, index=False)
    print(f"Saved cleaned data to {out_path}")


if __name__ == "__main__":
    df_raw = load_raw_data()
    df_clean = basic_cleaning(df_raw)
    save_processed_data(df_clean)
    print(df_clean.head())
    print(df_clean[LABEL_COLUMN].value_counts().head())
