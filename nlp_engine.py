"""Reproducible, offline NLP classification and lexical similarity utilities.

All data in the sample project is synthetic. Never treat prediction scores as
calibrated probabilities without additional production validation.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

REQUIRED_COLUMNS = ("ticket_id", "complaint_text", "category", "resolution_text")


def clean_text(text: str) -> str:
    """Light normalization; retain negations and domain keywords."""
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def load_complaints(csv_path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(csv_path).fillna("")
    missing = set(REQUIRED_COLUMNS).difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required dataset columns: {sorted(missing)}")
    frame = frame.loc[:, REQUIRED_COLUMNS].copy()
    for column in REQUIRED_COLUMNS:
        frame[column] = frame[column].astype(str).str.strip()
    frame = frame[(frame["complaint_text"] != "") & (frame["category"] != "")]
    frame["clean_text"] = frame["complaint_text"].map(clean_text)
    frame = frame.drop_duplicates(subset=["clean_text"]).reset_index(drop=True)
    return frame


def make_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1,
            norm="l2",
        )),
        ("classifier", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42,
        )),
    ])


@dataclass
class ComplaintEngine:
    dataset: pd.DataFrame
    classifier: Pipeline
    similarity_vectorizer: TfidfVectorizer
    historical_vectors: Any
    evaluation: dict
    test_true: np.ndarray
    test_predicted: np.ndarray

    @property
    def categories(self) -> list[str]:
        return list(self.classifier.classes_)

    def predict(self, message: str, review_threshold: float = 0.60) -> dict:
        cleaned = clean_text(message)
        if not cleaned:
            raise ValueError("Please enter a non-empty complaint.")
        scores = self.classifier.predict_proba([cleaned])[0]
        idx = int(np.argmax(scores))
        return {
            "category": str(self.classifier.classes_[idx]),
            "score": float(scores[idx]),
            "action": "Human review" if scores[idx] < review_threshold else "Suggested routing",
            "category_scores": dict(zip(self.categories, map(float, scores))),
        }

    def similar_cases(
        self, message: str, top_k: int = 5, category: str | None = None
    ) -> pd.DataFrame:
        cleaned = clean_text(message)
        if not cleaned:
            raise ValueError("Please enter a non-empty complaint.")
        vector = self.similarity_vectorizer.transform([cleaned])
        scores = cosine_similarity(vector, self.historical_vectors)[0]
        results = self.dataset.copy()
        results["similarity_score"] = scores
        if category is not None:
            results = results[results["category"] == category]
        return (results.nlargest(top_k, "similarity_score")
                [["ticket_id", "complaint_text", "category", "resolution_text", "similarity_score"]]
                .reset_index(drop=True))

    def predict_batch(self, messages: pd.Series, review_threshold: float = 0.60) -> pd.DataFrame:
        cleaned = messages.fillna("").astype(str).map(clean_text)
        output = pd.DataFrame({"complaint_text": messages.fillna("").astype(str)})
        valid = cleaned.str.len().gt(0)
        output["predicted_category"] = ""
        output["classification_score"] = np.nan
        output["routing_action"] = "Invalid / blank"
        if valid.any():
            scores = self.classifier.predict_proba(cleaned[valid])
            indices = np.argmax(scores, axis=1)
            predicted = np.asarray(self.classifier.classes_)[indices]
            best_scores = np.max(scores, axis=1)
            output.loc[valid, "predicted_category"] = predicted
            output.loc[valid, "classification_score"] = best_scores
            output.loc[valid, "routing_action"] = np.where(
                best_scores < review_threshold, "Human review", "Suggested routing"
            )
        return output


def train_engine(csv_path: str | Path) -> ComplaintEngine:
    frame = load_complaints(csv_path)
    if frame["category"].nunique() < 2 or frame["category"].value_counts().min() < 5:
        raise ValueError("At least two classes and five unique examples per class are required.")

    xtrain, xtest, ytrain, ytest = train_test_split(
        frame["clean_text"], frame["category"],
        test_size=0.25, stratify=frame["category"], random_state=42,
    )
    evaluation_model = make_pipeline()
    evaluation_model.fit(xtrain, ytrain)
    preds = evaluation_model.predict(xtest)
    labels = sorted(frame["category"].unique())
    evaluation = {
        "accuracy": float(accuracy_score(ytest, preds)),
        "macro_f1": float(f1_score(ytest, preds, average="macro", zero_division=0)),
        "report": classification_report(ytest, preds, labels=labels, output_dict=True, zero_division=0),
        "confusion": confusion_matrix(ytest, preds, labels=labels).tolist(),
        "labels": labels,
        "train_size": len(xtrain),
        "test_size": len(xtest),
    }

    # Refit the delivery model on all labeled examples after the holdout evaluation.
    production_model = make_pipeline()
    production_model.fit(frame["clean_text"], frame["category"])

    retrieval_vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    history = retrieval_vectorizer.fit_transform(frame["clean_text"])

    return ComplaintEngine(
        dataset=frame,
        classifier=production_model,
        similarity_vectorizer=retrieval_vectorizer,
        historical_vectors=history,
        evaluation=evaluation,
        test_true=np.asarray(ytest),
        test_predicted=np.asarray(preds),
    )
