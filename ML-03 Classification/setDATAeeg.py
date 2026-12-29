import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# 1. โหลดข้อมูล
df = pd.read_csv("eeg_dataset.csv").drop_duplicates()

target_col = "stress"  
drop_cols = ["subject_id", "session_id", target_col]

X = df.drop(columns=drop_cols).copy()
y = df[target_col].copy()

# 2. คลิปค่าผิดปกติแบบ IQR เฉพาะคอลัมน์ตัวเลข (fit จาก train เท่านั้นในขั้นถัดไปถ้าต้องการเข้มงวดขึ้น)
num_cols = ["age", "eeg_mean", "eeg_std", "eeg_max", "eeg_min", "valence", "arousal"]
cat_cols = ["gender", "time_of_day"]

# 3. แบ่ง Train/Test แบบ stratify
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Clip outlier ตามขอบเขตของ X_train เพื่อกัน ข้อมูลหลุด
q1 = X_train[num_cols].quantile(0.25)
q3 = X_train[num_cols].quantile(0.75)
iqr = q3 - q1
X_train[num_cols] = X_train[num_cols].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr, axis=1)
X_test[num_cols] = X_test[num_cols].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr, axis=1)

# 4. Pipeline เตรียมข้อมูล + Decision Tree
preprocess = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ]
)

clf = Pipeline(
    steps=[
        ("prep", preprocess),
        ("model", DecisionTreeClassifier(max_depth=6, min_samples_leaf=10, random_state=42)),
    ]
)

clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

# บันทึกชุดข้อมูลที่คลีนแล้วไว้ใช้ต่อหรือแนบอ้างอิงใน repo
X_clean = pd.concat([X_train, X_test]).sort_index()
y_clean = pd.concat([y_train, y_test]).sort_index()
pd.concat([X_clean, y_clean.rename(target_col)], axis=1).to_csv("eeg_clean.csv", index=False)

