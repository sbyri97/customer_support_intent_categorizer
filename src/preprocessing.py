import spacy
from typing import List
import re

_nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def lemmatize_and_remove_stopwords(text: str) -> str:
    doc = _nlp(text)
    tokens: List[str] = []
    for token in doc:
        if token.is_stop or token.is_punct or token.is_space:
            continue
        lemma = token.lemma_.strip()
        if lemma:
            tokens.append(lemma)
    return " ".join(tokens)


def preprocess_text(text: str) -> str:
    normalized = normalize_text(text)
    cleaned = lemmatize_and_remove_stopwords(normalized)
    return cleaned
