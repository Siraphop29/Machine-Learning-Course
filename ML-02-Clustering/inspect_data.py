
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 1. โหลดข้อมูลที่ทำความสะอาดแล้ว
df = pd.read_csv("dataset/features_clean.csv")

# 2. สร้างรายการเก็บผลการตรวจสอบ
outlier_results = []

# 3. ตรวจสอบแต่ละช่องสัญญาณ EEG
for column in df.columns:

    # คำนวณ Q1 และ Q3
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)

    # คำนวณ IQR
    IQR = Q3 - Q1

    # กำหนดขอบเขต
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    # นับจำนวน Outlier
    outliers = df[
        (df[column] < lower) |
        (df[column] > upper)
    ]

    # เก็บผลลัพธ์
    outlier_results.append({
        "Channel": column,
        "Lower Bound": lower,
        "Upper Bound": upper,
        "Outlier Count": len(outliers)
    })

# 4. แสดงผลการตรวจสอบ
result = pd.DataFrame(outlier_results)

print("===== Outlier Detection Results =====")
print(result.to_string(index=False))

# 5. บันทึกผลการตรวจสอบ
result.to_csv(
    "dataset/outlier_report.csv",
    index=False
)

print("\nบันทึกผล Outlier Report สำเร็จ!")

# 6. สร้างกราฟ Boxplot
plt.figure(figsize=(16, 8))

df.boxplot(rot=90)

plt.title("EEG Data Outlier Detection")
plt.xlabel("EEG Channels")
plt.ylabel("Signal Values")
plt.tight_layout()

plt.savefig("dataset/eeg_boxplot.png")

plt.show()
