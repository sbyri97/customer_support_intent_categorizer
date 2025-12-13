import streamlit as st
import pandas as pd
import numpy as np

from joblib import load
from sklearn.metrics.pairwise import cosine_similarity

from src.config import (
    PROCESSED_DATA_PATH,
)

TFIDF_SUP_PATH = "models/tfidf_vectorizer.joblib"
CLASSIFIER_PATH = "models/intent_classifier.joblib"
LABEL_ENCODER_PATH = "models/label_encoder.joblib"

TFIDF_KM_PATH = "models/tfidf_vectorizer_kmeans.joblib"
SVD_PATH = "models/svd_reducer.joblib"
KMEANS_PATH = "models/kmeans_model.joblib"


@st.cache_resource
def load_all_models():
    tfidf_sup = load(TFIDF_SUP_PATH)
    clf = load(CLASSIFIER_PATH)
    le = load(LABEL_ENCODER_PATH)

    tfidf_km = load(TFIDF_KM_PATH)
    svd = load(SVD_PATH)
    km = load(KMEANS_PATH)

    df = pd.read_csv(PROCESSED_DATA_PATH).head(20000)

    vectors = svd.transform(tfidf_km.transform(df["text_clean"]))

    df["cluster"] = km.predict(vectors)

    df["vector_km"] = list(vectors)


    return tfidf_sup, clf, le, tfidf_km, svd, km, df


st.title("Customer Support Intent Classifier & Topic Explorer")
st.write(
    "This tool classifies customer complaints and discovers latent topics using supervised and unsupervised learning."
)

st.subheader("Enter a complaint text:")
user_input = st.text_area("Complaint text here:", height=200)

if st.button("Analyze") and user_input.strip():

    st.write("### Loading models...")
    tfidf_sup, clf, le, tfidf_km, svd, km, df = load_all_models()

    X_sup = tfidf_sup.transform([user_input])
    pred_label = le.inverse_transform(clf.predict(X_sup))[0]

    X_km = svd.transform(tfidf_km.transform([user_input]))
    cluster = km.predict(X_km)[0]

    st.success(f"**Predicted Intent (Supervised):** {pred_label}")
    st.info(f"**Assigned Topic Cluster:** {cluster}")

    st.subheader("Similar Complaints from This Topic Cluster")

    cluster_subset = df[df["cluster"] == cluster].copy()

    emb_user = X_km.reshape(1, -1)
    emb_subset = np.vstack(cluster_subset["vector_km"].values)

    sims = cosine_similarity(emb_user, emb_subset)[0]
    cluster_subset["similarity"] = sims

    top_similar = cluster_subset.sort_values("similarity", ascending=False).head(5)

    for i, row in top_similar.iterrows():
        st.write(f"**Similarity:** {row['similarity']:.3f}")
        st.write(row["Consumer complaint narrative"][:400] + "...")
        st.write("---")

    st.subheader("Top Words in This Cluster (from TF-IDF centroid)")

    terms = tfidf_km.get_feature_names_out()
    centroid = km.cluster_centers_[cluster]
    top_indices = centroid.argsort()[-10:][::-1]
    top_terms = [terms[i] for i in top_indices]

    st.write(", ".join(top_terms))
