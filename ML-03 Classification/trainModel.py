
import os
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
    train_test_split
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier


# 1. โหลดข้อมูล
df = pd.read_csv("eeg_clean.csv").dropna().drop_duplicates().copy()

target_col = "stress"

drop_cols = [
    c for c in ["subject_id", "session_id", "valence", "arousal", "stress"]
    if c in df.columns
]

X = df.drop(columns=drop_cols)
y = df[target_col].astype(int)

num_cols = X.select_dtypes(include="number").columns.tolist()
cat_cols = X.select_dtypes(exclude="number").columns.tolist()


# 2. แบ่งข้อมูล Train/Test
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# 3. สร้าง Pipeline
def make_pipe(model):
    prep = ColumnTransformer([
        ("num", "passthrough", num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])

    return Pipeline([
        ("prep", prep),
        ("model", model)
    ])


# 4. สร้างโฟลเดอร์ model
os.makedirs("model", exist_ok=True)


# 5. เทรนโมเดลตั้งต้น
dt_base = make_pipe(
    DecisionTreeClassifier(random_state=42)
)

dt_base.fit(X_train, y_train)

joblib.dump(
    dt_base,
    "model/dt_base.pkl"
)

print("Saved model/dt_base.pkl")


# 6. คัดเลือก Hyperparameters ด้วย Cross-Validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

candidates = [
    DecisionTreeClassifier(
        max_depth=3,
        min_samples_leaf=10,
        random_state=42
    ),

    DecisionTreeClassifier(
        max_depth=5,
        min_samples_leaf=10,
        random_state=42
    ),

    DecisionTreeClassifier(
        max_depth=6,
        min_samples_leaf=10,
        random_state=42
    ),

    DecisionTreeClassifier(
        max_depth=8,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42
    ),
]

best_pipe = None
best_score = -1.0

for model in candidates:

    pipe = make_pipe(model)

    score = cross_val_score(
        pipe,
        X_train,
        y_train,
        cv=cv,
        scoring="f1_macro"
    ).mean()

    print(
        f"Model: {model.get_params()['max_depth']} | "
        f"Macro F1: {score:.4f}"
    )

    if score > best_score:
        best_score = score
        best_pipe = pipe


# 7. เทรนโมเดลที่ดีที่สุด
best_pipe.fit(X_train, y_train)

joblib.dump(
    best_pipe,
    "model/dt_best.pkl"
)

print("\nSaved model/dt_best.pkl")


# 8. ประเมินผลบน Test Set
base_pred = dt_base.predict(X_test)
best_pred = best_pipe.predict(X_test)

print("\n========== Model Evaluation ==========")

print(
    f"Base Model -> "
    f"Accuracy: {accuracy_score(y_test, base_pred):.4f}, "
    f"Macro F1: {f1_score(y_test, base_pred, average='macro'):.4f}"
)

print(
    f"Best Model -> "
    f"Accuracy: {accuracy_score(y_test, best_pred):.4f}, "
    f"Macro F1: {f1_score(y_test, best_pred, average='macro'):.4f}"
)

print("\nBest Cross-Validation Macro F1:", round(best_score, 4))

print("\nTraining completed successfully!")
