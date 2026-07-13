# MediAssist AI

**Agentic RAG System for Clinical Report Summarization & Symptom-to-Disease Classification**

---

**Course:** Deep Natural Language Processing (DNLP) | DSAL3573  
**University:** University of Central Punjab — BS Data Science  
**Submitted To:** Zishan Hussain Chuhan  

| Member | Roll No |
|--------|---------|
| Hafiz M Abdullah | L1F23BSDS0002 |
| Syeda Aniqa Hammad Rizvi | L1F23BSDS0010 |
| Muaaz Asif Khan | L1F23BSDS0018 |

---

## Overview

MediAssist AI is an AI-powered clinical NLP system built around a **multi-agent Agentic RAG pipeline**. It addresses two high-impact healthcare problems:

1. **Clinical Documentation Overload** — automatically summarizes lengthy clinical reports and discharge notes.
2. **Symptom-to-Disease Classification** — maps unstructured symptom descriptions to probable disease categories for triage support.

The system uses a **3-agent LangGraph workflow**:
- **Agent A** — Preprocessing & Classification (spaCy + BERT)
- **Agent B** — RAG Retrieval (Sentence-Transformers + FAISS)
- **Agent C** — LLM Report Generation (Groq API + Llama 3.1)

All outputs require **mandatory human approval** before being stored or used — ensuring safety and accuracy.

---

## Project Structure

```
mediassist_ai/
├── data/                        # Raw and processed datasets
├── notebooks/                   # EDA and experimentation notebooks
│   └── week1_eda.ipynb          # Week 1: EDA notebook
├── src/                         # Core source modules
│   ├── preprocessing.py         # Text preprocessing pipeline (spaCy)
│   ├── baseline_classifier.py   # TF-IDF + Logistic Regression classifier
│   ├── bert_classifier.py       # Fine-tuned BERT classifier (Week 2)
│   ├── rag_agent.py             # Agent B: RAG Retrieval (Week 2)
│   ├── llm_agent.py             # Agent C: LLM Report Generation (Week 3)
│   ├── langgraph_pipeline.py    # Full LangGraph multi-agent pipeline (Week 3)
│   └── memory_store.py          # FAISS memory system (Week 3)
├── models/                      # Saved model checkpoints
├── faiss_index/                 # FAISS vector index files
├── logs/                        # Run logs
├── requirements.txt             # All Python dependencies
└── README.md                    # This file
```

---

## Tech Stack

| Layer | Technology |
|-------|------------|
| UI / Frontend | Streamlit |
| Agent Workflow | LangGraph |
| LLM | Groq API + Llama 3.1 (llama-3.1-8b-instant) |
| RAG / Embeddings | Sentence-Transformers (all-MiniLM-L6-v2) |
| Vector Database | FAISS |
| NLP Preprocessing | spaCy (en_core_web_sm) |
| Baseline Classifier | Scikit-learn (TF-IDF + Logistic Regression) |
| Deep Classifier | Hugging Face Transformers (bert-base-uncased) |
| Training Framework | PyTorch 2.x |
| Evaluation | rouge-score, Scikit-learn |
| Backend | Python 3.10+ |

> ✅ **Entire stack is free and locally runnable. No paid subscriptions required.**

---

## Installation

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/mediassist_ai.git
cd mediassist_ai

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download spaCy model
python -m spacy download en_core_web_sm
```

### Environment Variables

Create a `.env` file in the project root:

```
GROQ_API_KEY=your_groq_api_key_here
```

Get your free Groq API key at: https://console.groq.com

---

## 4-Week Implementation Plan

| Week | Focus | Status |
|------|-------|--------|
| Week 1 | Environment Setup, Data Engineering & Preprocessing | ✅ Complete |
| Week 2 | RAG System & BERT Classifier Training | 🔲 Upcoming |
| Week 3 | Agent Pipeline, LLM Integration & Dashboard | 🔲 Upcoming |
| Week 4 | Testing, Refinement & Demo Preparation | 🔲 Upcoming |

---

## Week 1 Deliverables

- [x] Project repo initialized with `requirements.txt`, folder structure, and `README.md`
- [x] EDA notebook with class distribution charts and dataset statistics
- [x] Reusable preprocessing module (`src/preprocessing.py`)
- [x] Baseline TF-IDF + Logistic Regression classifier with F1-Score report on test split (target ≥ 0.70)

---

## Ethical Considerations

- All AI-generated outputs are clearly labelled: *"AI-Generated — For Decision Support Only. Not a Substitute for Professional Medical Advice."*
- **Human-in-the-loop approval** is mandatory before any output is stored or finalized.
- The system **never makes autonomous diagnoses** — it provides decision support only.
- No integration with live hospital systems in scope.

---

## Evaluation Metrics

- **Classification:** Precision, Recall, F1-Score per disease class + Confusion Matrix
- **Summarization:** ROUGE-1, ROUGE-2, ROUGE-L

---

*University of Central Punjab | Department of Data Science | DSAL3573*
