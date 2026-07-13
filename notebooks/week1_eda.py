"""
MediAssist AI — Week 1 EDA
===========================
Week 1 Deliverable: EDA with class distribution charts and dataset statistics.

Analyses performed (as specified in proposal §11, Week 1):
  1. Class distributions (disease label frequency)
  2. Text length analysis (word count per sample)
  3. Vocabulary analysis (top terms, vocabulary size)
  4. Train/test split summary

Course  : Deep Natural Language Processing (DNLP) | DSAL3573
Uni     : University of Central Punjab — BS Data Science
Members : Hafiz M Abdullah | Syeda Aniqa Hammad Rizvi | Muaaz Asif Khan
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from collections import Counter
from sklearn.model_selection import train_test_split

# Add src to path for preprocessing import
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))
from preprocessing import get_cleaned_text

DATA_PATH = os.path.join(BASE_DIR, "data", "symptom_disease_dataset.csv")
PLOTS_DIR = os.path.join(BASE_DIR, "notebooks", "eda_plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

# ── Styling ───────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#0f1117",
    "axes.facecolor": "#1a1d27",
    "axes.edgecolor": "#3a3d52",
    "axes.labelcolor": "#e0e0f0",
    "xtick.color": "#b0b0c8",
    "ytick.color": "#b0b0c8",
    "text.color": "#e0e0f0",
    "grid.color": "#2a2d3e",
    "grid.alpha": 0.6,
    "font.family": "DejaVu Sans",
    "font.size": 11,
})

PALETTE = sns.color_palette("mako", 30)
ACCENT = "#7c83fd"
ACCENT2 = "#56cfb2"

# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*65)
print("  MediAssist AI — Week 1: Exploratory Data Analysis")
print("="*65)

# ── Load ──────────────────────────────────────────────────────────────────────
df = pd.read_csv(DATA_PATH)
print(f"\n[1/6] Dataset loaded: {len(df)} records | {df['label'].nunique()} classes")

# ── Preprocessing ─────────────────────────────────────────────────────────────
print("[2/6] Applying preprocessing pipeline...")
from tqdm import tqdm
tqdm.pandas(desc="Preprocessing")
df["cleaned_text"] = df["text"].progress_apply(get_cleaned_text)
df["word_count_raw"] = df["text"].apply(lambda x: len(x.split()))
df["word_count_clean"] = df["cleaned_text"].apply(lambda x: len(x.split()))

# ── Dataset Statistics ────────────────────────────────────────────────────────
print("\n[3/6] Dataset Statistics:")
print(f"  Total samples       : {len(df)}")
print(f"  Unique diseases     : {df['label'].nunique()}")
print(f"  Avg raw word count  : {df['word_count_raw'].mean():.1f}")
print(f"  Min / Max word count: {df['word_count_raw'].min()} / {df['word_count_raw'].max()}")
vc = df["label"].value_counts()
print(f"  Most common class   : {vc.index[0]}  ({vc.iloc[0]} samples)")
print(f"  Least common class  : {vc.index[-1]}  ({vc.iloc[-1]} samples)")

# Vocabulary
all_tokens = " ".join(df["cleaned_text"]).split()
vocab = set(all_tokens)
token_freq = Counter(all_tokens)
print(f"\n  Total tokens (cleaned): {len(all_tokens)}")
print(f"  Vocabulary size       : {len(vocab)}")
print(f"  Top 20 tokens         : {[t for t, _ in token_freq.most_common(20)]}")

# ─────────────────────────────────────────────────────────────────────────────
# PLOT 1 — Class Distribution (horizontal bar)
# ─────────────────────────────────────────────────────────────────────────────
print("\n[4/6] Generating charts...")

fig, ax = plt.subplots(figsize=(13, 10), facecolor="#0f1117")
ax.set_facecolor("#1a1d27")
counts = df["label"].value_counts()
colors = sns.color_palette("mako", len(counts))
bars = ax.barh(counts.index[::-1], counts.values[::-1], color=colors[::-1], edgecolor="#0f1117", height=0.75)

for bar, val in zip(bars, counts.values[::-1]):
    ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
            str(val), va="center", ha="left", fontsize=9.5, color="#e0e0f0")

ax.set_xlabel("Number of Samples", fontsize=12, labelpad=10)
ax.set_title("MediAssist AI — Class Distribution\n(Symptom-Disease Dataset)", fontsize=14,
             fontweight="bold", color="#ffffff", pad=15)
ax.spines[:].set_visible(False)
ax.xaxis.grid(True, color="#2a2d3e", linewidth=0.7)
ax.set_axisbelow(True)
fig.tight_layout(pad=2)
p1 = os.path.join(PLOTS_DIR, "01_class_distribution.png")
fig.savefig(p1, dpi=150, bbox_inches="tight", facecolor="#0f1117")
plt.close()
print(f"  Saved: {p1}")

# ─────────────────────────────────────────────────────────────────────────────
# PLOT 2 — Text Length Distribution (raw vs cleaned)
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5), facecolor="#0f1117")
fig.suptitle("MediAssist AI — Text Length Analysis", fontsize=14,
             fontweight="bold", color="#ffffff", y=1.02)

for ax, col, title, color in zip(
    axes,
    ["word_count_raw", "word_count_clean"],
    ["Raw Text Word Count", "Cleaned (Post-Preprocessing) Word Count"],
    [ACCENT, ACCENT2],
):
    ax.set_facecolor("#1a1d27")
    ax.hist(df[col], bins=20, color=color, edgecolor="#0f1117", alpha=0.9)
    ax.axvline(df[col].mean(), color="#ff6b6b", linewidth=2, linestyle="--",
               label=f"Mean: {df[col].mean():.1f}")
    ax.axvline(df[col].median(), color="#ffd93d", linewidth=2, linestyle=":",
               label=f"Median: {df[col].median():.1f}")
    ax.set_title(title, fontsize=12, color="#e0e0f0", pad=10)
    ax.set_xlabel("Word Count", fontsize=11)
    ax.set_ylabel("Frequency", fontsize=11)
    ax.legend(fontsize=10)
    ax.spines[:].set_visible(False)
    ax.yaxis.grid(True, color="#2a2d3e", linewidth=0.7)
    ax.set_axisbelow(True)

fig.tight_layout(pad=2)
p2 = os.path.join(PLOTS_DIR, "02_text_length_distribution.png")
fig.savefig(p2, dpi=150, bbox_inches="tight", facecolor="#0f1117")
plt.close()
print(f"  Saved: {p2}")

# ─────────────────────────────────────────────────────────────────────────────
# PLOT 3 — Top 25 Most Frequent Tokens
# ─────────────────────────────────────────────────────────────────────────────
top_n = 25
top_tokens = token_freq.most_common(top_n)
tok_labels = [t for t, _ in top_tokens][::-1]
tok_counts = [c for _, c in top_tokens][::-1]

fig, ax = plt.subplots(figsize=(12, 9), facecolor="#0f1117")
ax.set_facecolor("#1a1d27")
colors_tok = sns.color_palette("flare", top_n)
bars = ax.barh(tok_labels, tok_counts, color=colors_tok, edgecolor="#0f1117", height=0.72)

for bar, val in zip(bars, tok_counts):
    ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
            str(val), va="center", ha="left", fontsize=9.5, color="#e0e0f0")

ax.set_xlabel("Frequency", fontsize=12, labelpad=10)
ax.set_title(f"MediAssist AI — Top {top_n} Most Frequent Tokens\n(After Preprocessing)",
             fontsize=14, fontweight="bold", color="#ffffff", pad=15)
ax.spines[:].set_visible(False)
ax.xaxis.grid(True, color="#2a2d3e", linewidth=0.7)
ax.set_axisbelow(True)
fig.tight_layout(pad=2)
p3 = os.path.join(PLOTS_DIR, "03_top_tokens.png")
fig.savefig(p3, dpi=150, bbox_inches="tight", facecolor="#0f1117")
plt.close()
print(f"  Saved: {p3}")

# ─────────────────────────────────────────────────────────────────────────────
# PLOT 4 — Per-class avg word count (box-style bars)
# ─────────────────────────────────────────────────────────────────────────────
class_wc = df.groupby("label")["word_count_raw"].mean().sort_values(ascending=False)

fig, ax = plt.subplots(figsize=(13, 9), facecolor="#0f1117")
ax.set_facecolor("#1a1d27")
colors_c = sns.color_palette("viridis", len(class_wc))
ax.barh(class_wc.index[::-1], class_wc.values[::-1], color=colors_c, edgecolor="#0f1117", height=0.75)
ax.axvline(class_wc.mean(), color="#ff6b6b", linewidth=2, linestyle="--",
           label=f"Overall Mean: {class_wc.mean():.1f}")
ax.set_xlabel("Avg Word Count (Raw Text)", fontsize=12, labelpad=10)
ax.set_title("MediAssist AI — Average Text Length per Disease Class",
             fontsize=14, fontweight="bold", color="#ffffff", pad=15)
ax.legend(fontsize=10)
ax.spines[:].set_visible(False)
ax.xaxis.grid(True, color="#2a2d3e", linewidth=0.7)
ax.set_axisbelow(True)
fig.tight_layout(pad=2)
p4 = os.path.join(PLOTS_DIR, "04_avg_word_count_per_class.png")
fig.savefig(p4, dpi=150, bbox_inches="tight", facecolor="#0f1117")
plt.close()
print(f"  Saved: {p4}")

# ─────────────────────────────────────────────────────────────────────────────
# PLOT 5 — Train/Test Split Pie
# ─────────────────────────────────────────────────────────────────────────────
X_train, X_test, _, _ = train_test_split(
    df["cleaned_text"], df["label"], test_size=0.20, random_state=42, stratify=df["label"]
)

fig, ax = plt.subplots(figsize=(7, 6), facecolor="#0f1117")
ax.set_facecolor("#0f1117")
sizes = [len(X_train), len(X_test)]
labels_pie = [f"Train\n({len(X_train)} samples)", f"Test\n({len(X_test)} samples)"]
wedge_colors = [ACCENT, ACCENT2]
wedges, texts, autotexts = ax.pie(
    sizes, labels=labels_pie, colors=wedge_colors, autopct="%1.1f%%",
    startangle=140, pctdistance=0.75,
    wedgeprops={"edgecolor": "#0f1117", "linewidth": 3},
)
for t in texts + autotexts:
    t.set_color("#e0e0f0")
    t.set_fontsize(12)
ax.set_title("Train / Test Split (80 / 20)", fontsize=14, fontweight="bold",
             color="#ffffff", pad=15)
fig.tight_layout()
p5 = os.path.join(PLOTS_DIR, "05_train_test_split.png")
fig.savefig(p5, dpi=150, bbox_inches="tight", facecolor="#0f1117")
plt.close()
print(f"  Saved: {p5}")

# ─────────────────────────────────────────────────────────────────────────────
# SUMMARY STATISTICS TABLE
# ─────────────────────────────────────────────────────────────────────────────
print("\n[5/6] Saving summary statistics...")
summary = {
    "Total Samples": len(df),
    "Unique Disease Classes": df["label"].nunique(),
    "Avg Raw Word Count": round(df["word_count_raw"].mean(), 2),
    "Avg Cleaned Word Count": round(df["word_count_clean"].mean(), 2),
    "Min Word Count": int(df["word_count_raw"].min()),
    "Max Word Count": int(df["word_count_raw"].max()),
    "Vocabulary Size (cleaned)": len(vocab),
    "Total Tokens (cleaned)": len(all_tokens),
    "Train Samples (80%)": len(X_train),
    "Test Samples (20%)": len(X_test),
    "Most Frequent Class": f"{vc.index[0]} ({vc.iloc[0]})",
    "Least Frequent Class": f"{vc.index[-1]} ({vc.iloc[-1]})",
}

summary_df = pd.DataFrame(list(summary.items()), columns=["Metric", "Value"])
summary_path = os.path.join(PLOTS_DIR, "eda_summary_statistics.csv")
summary_df.to_csv(summary_path, index=False)
print(f"  Saved: {summary_path}")

print("\n[6/6] EDA Complete!")
print(f"\n  Generated plots saved to: {PLOTS_DIR}/")
print("  - 01_class_distribution.png")
print("  - 02_text_length_distribution.png")
print("  - 03_top_tokens.png")
print("  - 04_avg_word_count_per_class.png")
print("  - 05_train_test_split.png")
print("  - eda_summary_statistics.csv")
print("\n" + "="*65)
print("  Week 1 EDA — All deliverables complete ✅")
print("="*65 + "\n")
