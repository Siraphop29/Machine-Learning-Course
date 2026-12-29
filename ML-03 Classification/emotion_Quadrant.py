import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

# 1. โหลดข้อมูลและสร้างกลุ่มอารมณ์ (proxy labels จาก Valence x Arousal)
df = pd.read_csv("eeg_clean.csv").drop_duplicates()

def map_emotion(row):
    if row["valence"] >= 2 and row["arousal"] >= 1:
        return "Happy_Excited"
    if row["valence"] == 0 and row["arousal"] >= 1:
        return "Stressed_Angry"
    if row["valence"] >= 1 and row["arousal"] == 0:
        return "Calm_Relaxed"
    return "Sad_Tired"

df["emotion_group"] = df.apply(map_emotion, axis=1)

# 2. เตรียม X, y (ไม่ใส่ valence/arousal ใน X เพื่อกัน data leakage)
feature_cols = ["age", "eeg_mean", "eeg_std", "eeg_max", "eeg_min"]
X = df[feature_cols]
y = df["emotion_group"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. เทรน Decision Tree
clf = DecisionTreeClassifier(max_depth=5, min_samples_leaf=10, random_state=42)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

acc = accuracy_score(y_test, y_pred)
macro_f1 = f1_score(y_test, y_pred, average="macro")
print(f"Accuracy: {acc:.4f}")
print(f"Macro F1: {macro_f1:.4f}")
print(classification_report(y_test, y_pred))

labels = list(clf.classes_)

# ==========================================
# ภาพที่ 1: Valence x Arousal Distribution
# ==========================================
ct = pd.crosstab(df["valence"], df["arousal"])
fig, ax = plt.subplots(figsize=(7, 5))
im = ax.imshow(ct.values, cmap="Blues")
ax.set_xticks(range(len(ct.columns)), [f"Arousal {c}" for c in ct.columns])
ax.set_yticks(range(len(ct.index)), [f"Valence {r}" for r in ct.index])
ax.set_title("Valence x Arousal Distribution (Counts)", fontsize=13, pad=12)
for r in range(ct.shape[0]):
    for c in range(ct.shape[1]):
        ax.text(c, r, int(ct.values[r, c]), ha="center", va="center", color="black", fontsize=11)
fig.colorbar(im, ax=ax, fraction=0.046)
plt.tight_layout()
plt.savefig("1_valence_arousal_distribution.png", dpi=300, bbox_inches="tight")
plt.close()

# ==========================================
# ภาพที่ 2: Decision Tree (Top 3 Levels)
# ==========================================
fig, ax = plt.subplots(figsize=(28, 12))
plot_tree(
    clf,
    feature_names=feature_cols,
    class_names=labels,
    filled=True,
    rounded=True,
    max_depth=3,
    impurity=False,
    proportion=True,
    fontsize=9,
    precision=2,
    ax=ax,
)
ax.set_title(
    f"EEG Emotion Decision Tree (Top 3 Levels) | Acc={acc:.3f}, Macro F1={macro_f1:.3f}",
    fontsize=16,
    pad=16,
)
plt.savefig("2_emotion_decision_tree.png", dpi=300, bbox_inches="tight", pad_inches=0.4)
plt.close()

# ==========================================
# ภาพที่ 3: Confusion Matrix
# ==========================================
fig, ax = plt.subplots(figsize=(7, 6))
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, labels=labels, ax=ax, cmap="Blues", colorbar=True
)
ax.set_title("Confusion Matrix - Emotion Groups", fontsize=13, pad=12)
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("3_emotion_confusion_matrix.png", dpi=300, bbox_inches="tight")
plt.close()

# ==========================================
# ภาพที่ 4: Precision / Recall / F1 ต่อคลาส
# ==========================================
prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, labels=labels, zero_division=0)
x = np.arange(len(labels))
w = 0.25

fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(x - w, prec, width=w, label="Precision")
ax.bar(x, rec, width=w, label="Recall")
ax.bar(x + w, f1, width=w, label="F1-score")
ax.set_xticks(x, labels, rotation=15)
ax.set_ylim(0, 1.0)
ax.set_ylabel("Score")
ax.set_title("Metrics by Emotion Group", fontsize=13, pad=12)
ax.legend()
ax.grid(axis="y", linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig("4_emotion_metrics_bar.png", dpi=300, bbox_inches="tight")
plt.close()

print("Saved all 4 images successfully!")
