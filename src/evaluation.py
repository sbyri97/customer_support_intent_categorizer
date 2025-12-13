import pandas as pd
import numpy as np

from sklearn.metrics import silhouette_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from joblib import load

from .config import PROCESSED_DATA_PATH, LABEL_COLUMN, MODELS_DIR

CLASSIFIER_PATH = MODELS_DIR / "intent_classifier.joblib"
LABEL_ENCODER_PATH = MODELS_DIR / "label_encoder.joblib"
TFIDF_SUP_PATH = MODELS_DIR / "tfidf_vectorizer.joblib"

KMEANS_PATH = MODELS_DIR / "kmeans_model.joblib"
SVD_PATH = MODELS_DIR / "svd_reducer.joblib"
TFIDF_KM_PATH = MODELS_DIR / "tfidf_vectorizer_kmeans.joblib"


def evaluate_supervised(df):
    print("\n=== SUPERVISED LABEL DISTRIBUTION ===")
    print(df[LABEL_COLUMN].value_counts().head(20))


def evaluate_clusters(df, vectorizer, svd, km):
    print("\n=== EVALUATING KMEANS CLUSTERS ===")

    X = vectorizer.transform(df["text_clean"])
    X_reduced = svd.transform(X)

    sil_score = silhouette_score(X_reduced, km.labels_)
    print(f"\nSilhouette Score: {sil_score:.4f}  (Higher is better, max = 1.0)")

    print("\n=== CLUSTER SIZES ===")
    print(df["cluster"].value_counts().sort_index())

    print("\n=== TOP TERMS PER CLUSTER ===")
    terms = vectorizer.get_feature_names_out()
    centroids = km.cluster_centers_

    for idx, centroid in enumerate(centroids):
        top_indices = centroid.argsort()[-10:][::-1]
        top_terms = [terms[i] for i in top_indices]
        print(f"\nCluster {idx}:")
        print(", ".join(top_terms))


def supervised_vs_clusters(df, le):
    print("\n=== SUPERVISED vs. UNSUPERVISED ALIGNMENT ===")
    cross = pd.crosstab(df[LABEL_COLUMN], df["cluster"])
    print(cross)


def show_cluster_examples(df, num_examples=3):
    print("\n=== SAMPLE COMPLAINTS FROM EACH CLUSTER ===")

    for cluster_id in sorted(df["cluster"].unique()):
        print(f"\n--- Cluster {cluster_id} ---")
        examples = df[df["cluster"] == cluster_id]["text_clean"].head(num_examples)
        for e in examples:
            print(f"- {e[:200]}...")


if __name__ == "__main__":

    print("Loading cleaned dataset...")
    df = pd.read_csv(PROCESSED_DATA_PATH)

    clf = load(CLASSIFIER_PATH)
    le = load(LABEL_ENCODER_PATH)
    tfidf_sup = load(TFIDF_SUP_PATH)

    km = load(KMEANS_PATH)
    svd = load(SVD_PATH)
    tfidf_km = load(TFIDF_KM_PATH)

    if "cluster" not in df.columns:
        print("Assigning clusters...")
        X = tfidf_km.transform(df["text_clean"])
        X_reduced = svd.transform(X)
        df["cluster"] = km.predict(X_reduced)

    evaluate_supervised(df)
    evaluate_clusters(df, tfidf_km, svd, km)
    supervised_vs_clusters(df, le)
    show_cluster_examples(df, num_examples=3)
