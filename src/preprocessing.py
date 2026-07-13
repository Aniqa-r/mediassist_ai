"""
MediAssist AI — Text Preprocessing Pipeline
============================================
Week 1 Deliverable: Reusable preprocessing module returning cleaned tokens
and sentence lists.

Course  : Deep Natural Language Processing (DNLP) | DSAL3573
Uni     : University of Central Punjab — BS Data Science
Members : Hafiz M Abdullah | Syeda Aniqa Hammad Rizvi | Muaaz Asif Khan

Pipeline (in sequence, as specified in proposal §7.1):
  1. Lowercasing
  2. Tokenization
  3. Stop word removal
  4. Punctuation / special-character removal
  5. Lemmatization   (e.g.  'infections' → 'infection')
  6. Sentence boundary detection

Uses spaCy (en_core_web_sm). Falls back to a lightweight rule-based
processor if the model is not installed so the module is always importable.
"""

from __future__ import annotations

import re
import string
from typing import TypedDict

# ── spaCy setup ───────────────────────────────────────────────────────────────
try:
    import spacy

    _NLP = spacy.load("en_core_web_sm")
    _SPACY_AVAILABLE = True
except OSError:
    # en_core_web_sm not installed — use blank English model
    import spacy

    _NLP = spacy.blank("en")
    _SPACY_AVAILABLE = False
    print(
        "[preprocessing.py] WARNING: en_core_web_sm not found. "
        "Run: python -m spacy download en_core_web_sm\n"
        "Falling back to blank English model (no lemmatization)."
    )


# ── Common medical abbreviations to preserve ─────────────────────────────────
# These are expanded before tokenization so spaCy does not split them oddly.
MEDICAL_ABBREVIATIONS: dict[str, str] = {
    r"\bDr\.": "Doctor",
    r"\bPt\.": "Patient",
    r"\bHx\.?": "history",
    r"\bDx\.?": "diagnosis",
    r"\bRx\.?": "prescription",
    r"\bTx\.?": "treatment",
    r"\bSx\.?": "symptoms",
    r"\bH/O\b": "history of",
    r"\bC/O\b": "complains of",
    r"\bSOB\b": "shortness of breath",
    r"\bCP\b": "chest pain",
    r"\bHTN\b": "hypertension",
    r"\bDM\b": "diabetes mellitus",
    r"\bCAD\b": "coronary artery disease",
    r"\bUTI\b": "urinary tract infection",
    r"\bURI\b": "upper respiratory infection",
    r"\bBP\b": "blood pressure",
    r"\bHR\b": "heart rate",
    r"\bRR\b": "respiratory rate",
    r"\bO2\b": "oxygen",
    r"\bIV\b": "intravenous",
    r"\bPO\b": "by mouth",
    r"\bPRN\b": "as needed",
    r"\bQID\b": "four times daily",
    r"\bTID\b": "three times daily",
    r"\bBID\b": "twice daily",
    r"\bQD\b": "once daily",
}


# ── Output type ───────────────────────────────────────────────────────────────
class PreprocessedOutput(TypedDict):
    """Return value of preprocess_text()."""

    original_text: str
    cleaned_text: str
    tokens: list[str]
    lemmas: list[str]
    sentences: list[str]
    token_count: int
    sentence_count: int


# ── Core pipeline ─────────────────────────────────────────────────────────────

def _expand_medical_abbreviations(text: str) -> str:
    """Replace known medical abbreviations with their full forms."""
    for pattern, replacement in MEDICAL_ABBREVIATIONS.items():
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return text


def _remove_special_characters(text: str) -> str:
    """Remove punctuation and special chars while preserving spaces."""
    # Keep alphanumeric and spaces; drop everything else
    text = re.sub(r"[^\w\s]", " ", text)
    # Collapse multiple spaces
    text = re.sub(r"\s+", " ", text).strip()
    return text


def preprocess_text(raw_text: str) -> PreprocessedOutput:
    """
    Run the complete MediAssist AI preprocessing pipeline on *raw_text*.

    Steps (§7.1 of proposal):
        1. Lowercasing
        2. Medical abbreviation expansion
        3. Tokenization (via spaCy)
        4. Stop word removal
        5. Punctuation / special-character removal
        6. Lemmatization
        7. Sentence boundary detection

    Parameters
    ----------
    raw_text : str
        Raw clinical report or symptom description submitted via Streamlit.

    Returns
    -------
    PreprocessedOutput
        Dictionary with keys: original_text, cleaned_text, tokens, lemmas,
        sentences, token_count, sentence_count.
    """
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("Input text must be a non-empty string.")

    # ── Step 1: Lowercase ────────────────────────────────────────────────────
    text = raw_text.lower()

    # ── Step 2: Expand medical abbreviations ────────────────────────────────
    text = _expand_medical_abbreviations(text)

    # ── Step 3: Parse with spaCy (tokenization + sentence detection) ─────────
    doc = _NLP(text)

    # ── Step 4 & 5: Stop word removal + punctuation removal ─────────────────
    tokens: list[str] = []
    lemmas: list[str] = []

    for token in doc:
        # Skip stop words, punctuation, spaces, and very short tokens
        if token.is_stop:
            continue
        if token.is_punct:
            continue
        if token.is_space:
            continue
        if len(token.text) < 2:
            continue
        # Remove any remaining non-alphabetic characters from each token
        clean_token = re.sub(r"[^a-z]", "", token.text)
        if not clean_token:
            continue

        tokens.append(clean_token)

        # ── Step 6: Lemmatization ────────────────────────────────────────────
        if _SPACY_AVAILABLE and token.lemma_ != "-PRON-":
            lemma = re.sub(r"[^a-z]", "", token.lemma_.lower())
        else:
            lemma = clean_token  # fallback: use token as-is
        if lemma:
            lemmas.append(lemma)

    # ── Step 7: Sentence boundary detection ─────────────────────────────────
    if _SPACY_AVAILABLE:
        sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
    else:
        # Simple fallback: split on . ! ?
        sentences = [s.strip() for s in re.split(r"[.!?]+", raw_text) if s.strip()]

    # Cleaned text = join lemmas (best representation for downstream models)
    cleaned_text = " ".join(lemmas)

    return PreprocessedOutput(
        original_text=raw_text,
        cleaned_text=cleaned_text,
        tokens=tokens,
        lemmas=lemmas,
        sentences=sentences,
        token_count=len(tokens),
        sentence_count=len(sentences),
    )


def batch_preprocess(texts: list[str]) -> list[PreprocessedOutput]:
    """
    Preprocess a list of texts.  Uses spaCy's pipe() for efficiency.

    Parameters
    ----------
    texts : list[str]
        List of raw clinical texts.

    Returns
    -------
    list[PreprocessedOutput]
    """
    return [preprocess_text(t) for t in texts]


def get_cleaned_text(raw_text: str) -> str:
    """Convenience wrapper returning only the cleaned lemmatized string."""
    return preprocess_text(raw_text)["cleaned_text"]


def get_tokens(raw_text: str) -> list[str]:
    """Convenience wrapper returning only the token list."""
    return preprocess_text(raw_text)["tokens"]


# ── CLI demo ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    samples = [
        "I have had a persistent dry cough, mild fever, and fatigue for five days.",
        "Pt. c/o SOB, CP, and HTN. Hx of DM. Rx: metformin QD.",
        "Burning sensation when urinating, frequent urge to urinate, and cloudy urine.",
    ]

    for i, sample in enumerate(samples, 1):
        result = preprocess_text(sample)
        print(f"\n── Sample {i} ────────────────────────────────────────────────")
        print(f"  Original  : {result['original_text']}")
        print(f"  Cleaned   : {result['cleaned_text']}")
        print(f"  Tokens    : {result['tokens']}")
        print(f"  Lemmas    : {result['lemmas']}")
        print(f"  Sentences : {result['sentences']}")
        print(f"  Token cnt : {result['token_count']}  |  Sent cnt: {result['sentence_count']}")
