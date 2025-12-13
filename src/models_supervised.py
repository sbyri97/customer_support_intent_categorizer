import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from joblib import dump

from .config import (
    PROCESSED_DATA_PATH,
    LABEL_COLUMN,
    RANDOM_STATE,
    TEST_SIZE,
    MODELS_DIR,
)

CLASSIFIER_PATH = MODELS_DIR / "intent_classifier.joblib"
LABEL_ENCODER_PATH = MODELS_DIR / "label_encoder.joblib"
TFIDF_PATH = MODELS_DIR / "tfidf_vectorizer.joblib"


def train_intent_classifier():

    print("Loading preprocessed data...")
    df = pd.read_csv(PROCESSED_DATA_PATH)

    print("Fitting TF-IDF on text_clean...")
    vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1, 2))
    X = vectorizer.fit_transform(df["text_clean"])

    le = LabelEncoder()
    y = le.fit_transform(df[LABEL_COLUMN])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    print("Training classifier...")
    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(X_train, y_train)

    print("Evaluating on test set...")
    y_pred = clf.predict(X_test)

    print(classification_report(y_test, y_pred, target_names=le.classes_))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))

    dump(vectorizer, TFIDF_PATH)
    dump(clf, CLASSIFIER_PATH)
    dump(le, LABEL_ENCODER_PATH)

    print(f"Saved TF-IDF to {TFIDF_PATH}")
    print(f"Saved classifier to {CLASSIFIER_PATH}")
    print(f"Saved label encoder to {LABEL_ENCODER_PATH}")


if __name__ == "__main__":
    train_intent_classifier()
