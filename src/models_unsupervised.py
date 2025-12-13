import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from joblib import dump

from .config import PROCESSED_DATA_PATH, MODELS_DIR

KMEANS_PATH = MODELS_DIR / "kmeans_model.joblib"
SVD_PATH = MODELS_DIR / "svd_reducer.joblib"
TFIDF_PATH = MODELS_DIR / "tfidf_vectorizer_kmeans.joblib"


def train_kmeans_clusters(n_clusters: int = 12):

    print("Loading cleaned data...")
    df = pd.read_csv(PROCESSED_DATA_PATH)

    print("Fitting TF-IDF (for clustering)...")
    vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1, 2))
    X = vectorizer.fit_transform(df["text_clean"])

    print("Reducing dimensions with SVD...")
    svd = TruncatedSVD(n_components=100, random_state=42)
    X_reduced = svd.fit_transform(X)

    print("Training KMeans...")
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    km.fit(X_reduced)

    df["cluster"] = km.labels_

    print("Saving models...")
    dump(vectorizer, TFIDF_PATH)
    dump(svd, SVD_PATH)
    dump(km, KMEANS_PATH)

    print(f"Saved TF-IDF to {TFIDF_PATH}")
    print(f"Saved SVD reducer to {SVD_PATH}")
    print(f"Saved KMeans model to {KMEANS_PATH}")

    print(df[["text_clean", "cluster"]].head(10))


if __name__ == "__main__":
    train_kmeans_clusters()
