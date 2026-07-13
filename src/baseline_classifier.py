"""
MediAssist AI — TF-IDF + Logistic Regression Baseline Classifier
=================================================================
Week 1 Deliverable: Baseline classifier with F1-Score report on test split
(target >= 0.70) — §7.2 / Table in §11.

Course  : Deep Natural Language Processing (DNLP) | DSAL3573
Uni     : University of Central Punjab — BS Data Science
Members : Hafiz M Abdullah | Syeda Aniqa Hammad Rizvi | Muaaz Asif Khan

Pipeline:
  • Text preprocessing via preprocessing.py (spaCy pipeline)
  • TF-IDF feature extraction (sklearn TfidfVectorizer)
  • Multi-class Logistic Regression classifier
  • Outputs: top predicted class + probability (as stated in proposal Table §7.2)
  • Evaluation: Precision, Recall, F1-Score + Classification Report
"""

from __future__ import annotations

import os
import joblib
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    f1_score,
    accuracy_score,
    confusion_matrix,
)
from sklearn.pipeline import Pipeline
from typing import List, Dict, Tuple

# Import our preprocessing module
import sys
sys.path.insert(0, os.path.dirname(__file__))
from preprocessing import get_cleaned_text


# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "symptom_disease_dataset.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "tfidf_lr_baseline.pkl")


# ── Dataset Loading ───────────────────────────────────────────────────────────

def load_dataset(path: str) -> pd.DataFrame:
    """Load and validate the Symptom-Disease dataset."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found at {path}. "
            "Please download the Symptom-Disease dataset from Kaggle/HuggingFace "
            "and place it at data/symptom_disease_dataset.csv"
        )
    df = pd.read_csv(path)
    required_cols = {"text", "label"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"Dataset must contain columns: {required_cols}. Found: {set(df.columns)}")
    # Drop nulls and blanks
    df = df.dropna(subset=["text", "label"])
    df = df[df["text"].str.strip() != ""]
    df = df[df["label"].str.strip() != ""]
    print(f"[Dataset] Loaded {len(df)} records | {df['label'].nunique()} unique disease classes")
    return df.reset_index(drop=True)


def preprocess_dataset(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """
    Apply the spaCy preprocessing pipeline to all texts.
    Returns a new DataFrame with a 'cleaned_text' column added.
    """
    if verbose:
        print("[Preprocessing] Running spaCy pipeline on dataset...")
    from tqdm import tqdm
    tqdm.pandas(desc="Preprocessing")
    df = df.copy()
    df["cleaned_text"] = df["text"].progress_apply(get_cleaned_text)
    if verbose:
        print(f"[Preprocessing] Done. Sample cleaned text:\n  {df['cleaned_text'].iloc[0][:100]}")
    return df


# ── Model Building ────────────────────────────────────────────────────────────

def build_pipeline() -> Pipeline:
    """
    Build the TF-IDF + Logistic Regression sklearn Pipeline.

    TF-IDF config (as per §7.2 — 'TF-IDF vectorizer'):
      - sublinear_tf: compress high-frequency term counts
      - ngram_range (1,2): unigrams + bigrams for richer feature space
      - min_df=2: ignore very rare terms
      - max_features=10000: cap vocabulary size
    """
    tfidf = TfidfVectorizer(
        sublinear_tf=True,
        ngram_range=(1, 2),
        min_df=2,
        max_features=10_000,
        strip_accents="unicode",
        analyzer="word",
    )
    clf = LogisticRegression(
        max_iter=1000,
        C=1.0,
        solver="lbfgs",
        random_state=42,
        n_jobs=-1,
    )
    pipeline = Pipeline([("tfidf", tfidf), ("clf", clf)])
    return pipeline


# ── Training ──────────────────────────────────────────────────────────────────

def train(
    df: pd.DataFrame,
    text_col: str = "cleaned_text",
    label_col: str = "label",
    test_size: float = 0.20,
    random_state: int = 42,
) -> Tuple[Pipeline, dict]:
    """
    Train TF-IDF + LR baseline on *df* and evaluate on held-out test split.

    Returns
    -------
    pipeline : trained sklearn Pipeline
    results  : dict with accuracy, macro_f1, report_str, confusion_matrix
    """
    X = df[text_col].tolist()
    y = df[label_col].tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(f"\n[Train/Test Split] Train: {len(X_train)} | Test: {len(X_test)}")

    pipeline = build_pipeline()
    print("[Training] Fitting TF-IDF + Logistic Regression...")
    pipeline.fit(X_train, y_train)
    print("[Training] Done.")

    # ── Evaluation ────────────────────────────────────────────────────────────
    y_pred = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    report_str = classification_report(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=pipeline.classes_)

    results = {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "report": report_str,
        "confusion_matrix": cm,
        "classes": list(pipeline.classes_),
        "y_test": y_test,
        "y_pred": y_pred,
    }

    print(f"\n{'='*60}")
    print("  BASELINE CLASSIFIER — EVALUATION RESULTS (Test Split)")
    print(f"{'='*60}")
    print(f"  Accuracy         : {accuracy:.4f}")
    print(f"  Macro F1-Score   : {macro_f1:.4f}   (target >= 0.70)")
    print(f"  Weighted F1-Score: {weighted_f1:.4f}")
    if macro_f1 >= 0.70:
        print("  ✅ TARGET MET: Macro F1 >= 0.70")
    else:
        print(f"  ⚠️  Below target. Macro F1 = {macro_f1:.4f} < 0.70")
    print(f"\n  Full Classification Report:\n")
    print(report_str)
    print(f"{'='*60}\n")

    return pipeline, results


# ── Save / Load ───────────────────────────────────────────────────────────────

def save_model(pipeline: Pipeline, path: str = MODEL_PATH) -> None:
    """Persist the trained pipeline to disk using joblib."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(pipeline, path)
    print(f"[Model] Saved to {path}")


def load_model(path: str = MODEL_PATH) -> Pipeline:
    """Load a previously saved pipeline from disk."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"No saved model at {path}. Run train() first.")
    pipeline = joblib.load(path)
    print(f"[Model] Loaded from {path}")
    return pipeline


# ── Inference ─────────────────────────────────────────────────────────────────

def predict_top_class(pipeline: Pipeline, raw_text: str) -> Dict:
    """
    Predict the top disease class for a raw symptom description.

    Returns
    -------
    dict with:
      - top_class       : most probable disease
      - probability     : confidence score (0–1)
      - cleaned_input   : preprocessed text used for inference
    """
    if len(raw_text.strip().split()) < 5:
        return {
            "top_class": "FLAGGED_FOR_REVIEW",
            "probability": 0.0,
            "cleaned_input": raw_text,
            "warning": "Input has fewer than 10 words — flagged for manual review (§8.2).",
        }

    cleaned = get_cleaned_text(raw_text)
    proba = pipeline.predict_proba([cleaned])[0]
    top_idx = int(np.argmax(proba))
    top_class = pipeline.classes_[top_idx]
    top_prob = float(proba[top_idx])

    return {
        "top_class": top_class,
        "probability": round(top_prob, 4),
        "cleaned_input": cleaned,
    }


def predict_top3(pipeline: Pipeline, raw_text: str) -> Dict:
    """
    Predict the top-3 most probable disease classes with confidence scores.
    This is the output format specified in §7.2 of the proposal.

    Returns
    -------
    dict with:
      - top_diseases      : list of top-3 disease names
      - confidence_scores : corresponding probabilities
      - cleaned_input     : preprocessed text
    """
    if len(raw_text.strip().split()) < 5:
        return {
            "top_diseases": [],
            "confidence_scores": [],
            "cleaned_input": raw_text,
            "warning": "Input has fewer than 10 words — flagged for manual review (§8.2).",
        }

    cleaned = get_cleaned_text(raw_text)
    proba = pipeline.predict_proba([cleaned])[0]
    top3_idx = np.argsort(proba)[::-1][:3]

    top_diseases = [pipeline.classes_[i] for i in top3_idx]
    confidence_scores = [round(float(proba[i]), 4) for i in top3_idx]

    return {
        "top_diseases": top_diseases,
        "confidence_scores": confidence_scores,
        "cleaned_input": cleaned,
    }


# ── Main: run full Week 1 pipeline ───────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "="*60)
    print("  MediAssist AI — Week 1 Baseline Classifier Training")
    print("="*60 + "\n")

    # 1. Load dataset
    df = load_dataset(DATA_PATH)

    # 2. Preprocess
    df = preprocess_dataset(df)

    # 3. Train + evaluate
    pipeline, results = train(df)

    # 4. Save model
    save_model(pipeline)

    # 5. Demo predictions
    test_cases = [
        "I have had a persistent dry cough, mild fever, and fatigue for five days.",
        "Sudden crushing chest pain radiating to the left arm, sweating, and shortness of breath.",
        "Burning sensation when urinating, frequent urge to urinate, and cloudy urine.",
        "Symmetric joint swelling in hands and feet, morning stiffness, and fatigue.",
        "Persistent sadness, loss of interest, fatigue, and sleep disturbance.",
    ]

    print("\n── Demo Predictions (TF-IDF Baseline) ───────────────────────")
    for tc in test_cases:
        result = predict_top3(pipeline, tc)
        print(f"\n  Input   : {tc[:70]}...")
        for rank, (disease, conf) in enumerate(
            zip(result["top_diseases"], result["confidence_scores"]), 1
        ):
            print(f"  Rank {rank}  : {disease:<35} (confidence: {conf:.4f})")
