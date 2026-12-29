import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

# 1. โหลดข้อมูลและแยกฟีเจอร์ (X) กับป้ายกำกับ (y)
df = pd.read_csv("eeg_clean.csv")
target_col = "stress"

drop_cols = [c for c in ["subject_id", "session_id", target_col] if c in df.columns]
X = df.drop(columns=drop_cols)
y = df[target_col]

num_cols = X.select_dtypes(include="number").columns.tolist()
cat_cols = X.select_dtypes(exclude="number").columns.tolist()

# 2. แบ่ง Train/Test แบบ stratify
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. สร้าง Pipeline (ไม่ใช้ StandardScaler เพื่อคงหน่วยจริงในเงื่อนไขต้นไม้)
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

# 4. เทรนและประเมินผล
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
print("Macro F1:", round(f1_score(y_test, y_pred, average="macro"), 4))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# 5. บันทึกรูป Confusion Matrix
fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax, cmap="Blues")
ax.set_title("EEG Stress Classification - Confusion Matrix")
plt.tight_layout()
plt.savefig("eeg_confusion_matrix.png", dpi=300, bbox_inches="tight")
plt.close()

# 6. ล้างชื่อฟีเจอร์ให้สั้นลงและวาด Decision Tree แบบไม่ทับซ้อน
raw_names = clf.named_steps["prep"].get_feature_names_out()
clean_names = [name.replace("num__", "").replace("cat__", "") for name in raw_names]

fig, ax = plt.subplots(figsize=(20, 12))
plot_tree(
    clf.named_steps["model"],
    feature_names=clean_names,
    class_names=["Low", "Med", "High"],
    filled=True,
    rounded=True,
    max_depth=3,        # โชว์ 3 ชั้นบนสุดจะได้ไม่รก
    impurity=False,     # ซ่อนค่า gini เพื่อให้กล่องอ่านง่าย
    proportion=True,    # แสดงเป็นสัดส่วน % แทนจำนวนแถวดิบ
    fontsize=8,
    precision=2,
    ax=ax,
)
ax.set_title("EEG Stress Classification - Decision Tree (Top 3 Levels)", fontsize=16, pad=18)
plt.savefig("eeg_decision_tree_clean.png", dpi=300, bbox_inches="tight", pad_inches=0.4)
plt.close()

# 7. พิมพ์กติกาแบบข้อความสำหรับใส่ README.md
print("\nDecision Tree Rules (Top 3 Levels):")
print(export_text(clf.named_steps["model"], feature_names=clean_names, max_depth=3))
