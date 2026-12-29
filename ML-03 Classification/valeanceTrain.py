import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

# 1. โหลด eeg_clean.csv และตรวจคอลัมน์จำเป็น
file_path = "eeg_clean.csv"
target_col = "valence"
required_cols = [
    "age", "gender", "time_of_day",
    "eeg_mean", "eeg_std", "eeg_max", "eeg_min",
    "valence", "arousal", "stress",
]

df = pd.read_csv(file_path)
missing = set(required_cols) - set(df.columns)
if missing:
    raise ValueError(f"{file_path} ขาดคอลัมน์: {missing}")

df = df.dropna(subset=required_cols).drop_duplicates().copy()

# 2. แยก X, y (ตัด arousal, stress และคอลัมน์ ID ถ้ามี เพื่อกัน data leakage)
drop_cols = ["subject_id", "session_id", "arousal", "stress", target_col]
X = df.drop(columns=[c for c in drop_cols if c in df.columns])
y = df[target_col].astype(int)

num_cols = X.select_dtypes(include="number").columns.tolist()
cat_cols = X.select_dtypes(exclude="number").columns.tolist()

# 3. แบ่ง Train/Test แบบ stratify
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Pipeline เตรียมข้อมูล + Decision Tree
prep = ColumnTransformer(
    transformers=[
        ("num", "passthrough", num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ]
)

clf = Pipeline(
    steps=[
        ("prep", prep),
        (
            "model",
            DecisionTreeClassifier(
                max_depth=5,
                min_samples_leaf=10,
                random_state=42,
            ),
        ),
    ]
)

clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

acc = accuracy_score(y_test, y_pred)
macro_f1 = f1_score(y_test, y_pred, average="macro")
print(f"[Valence - eeg_clean.csv] Accuracy: {acc:.4f}, Macro F1: {macro_f1:.4f}")
print(classification_report(y_test, y_pred))

labels = [0, 1, 2]
class_names = ["Level 0 (Negative)", "Level 1 (Neutral)", "Level 2 (Positive)"]

# 5. ภาพที่ 1: Distribution
counts = y.value_counts().reindex(labels)
fig, ax = plt.subplots(figsize=(7, 5))
ax.bar(class_names, counts.values, color=["#6baed6", "#3182bd", "#08519c"])
ax.set_title(f"Valence Class Distribution (eeg_clean, N={len(y):,})")
ax.set_ylabel("Samples")
for i, v in enumerate(counts.values):
    ax.text(i, v + max(counts.values) * 0.02, str(int(v)), ha="center", fontweight="bold")
plt.tight_layout()
plt.savefig("1_valence_clean_distribution.png", dpi=300, bbox_inches="tight")
plt.close()

# 6. ภาพที่ 2: Decision Tree
raw_names = clf.named_steps["prep"].get_feature_names_out()
clean_names = [n.replace("num__", "").replace("cat__", "") for n in raw_names]
fig, ax = plt.subplots(figsize=(28, 12))
plot_tree(
    clf.named_steps["model"],
    feature_names=clean_names,
    class_names=class_names,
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
    f"EEG Valence Decision Tree (eeg_clean) | Acc={acc:.3f}, Macro F1={macro_f1:.3f}",
    fontsize=15,
)
plt.savefig("2_valence_clean_decision_tree.png", dpi=300, bbox_inches="tight", pad_inches=0.4)
plt.close()

# 7. ภาพที่ 3: Confusion Matrix
fig, ax = plt.subplots(figsize=(7, 6))
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, labels=labels, display_labels=class_names, ax=ax, cmap="Blues"
)
ax.set_title("Confusion Matrix - Valence (eeg_clean)")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("3_valence_clean_confusion_matrix.png", dpi=300, bbox_inches="tight")
plt.close()

# 8. ภาพที่ 4: Metrics Bar
prec, rec, f1, _ = precision_recall_fscore_support(
    y_test, y_pred, labels=labels, zero_division=0
)
x = np.arange(len(labels))
w = 0.25
fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(x - w, prec, width=w, label="Precision")
ax.bar(x, rec, width=w, label="Recall")
ax.bar(x + w, f1, width=w, label="F1-score")
ax.set_xticks(x, class_names)
ax.set_ylim(0, 1.0)
ax.set_ylabel("Score")
ax.set_title("Metrics by Valence Level (eeg_clean)")
ax.legend()
ax.grid(axis="y", linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig("4_valence_clean_metrics_bar.png", dpi=300, bbox_inches="tight")
plt.close()

print("\nDecision Tree Rules (Top 3 Levels):")
print(export_text(clf.named_steps["model"], feature_names=clean_names, max_depth=3))
