
import pandas as pd
from sklearn.preprocessing import StandardScaler, RobustScaler

# 1. Read cleaned dataset
df = pd.read_csv("dataset/features_clean.csv")

print("Original data shape:", df.shape)

# 2. Select numeric columns
numeric_data = df.select_dtypes(include=["number"])

# 3. Standard Scaling
standard_scaler = StandardScaler()
standard_scaled = standard_scaler.fit_transform(numeric_data)

standard_df = pd.DataFrame(
    standard_scaled,
    columns=numeric_data.columns
)

standard_df.to_csv(
    "dataset/eeg_standard.csv",
    index=False
)

# 4. Robust Scaling
robust_scaler = RobustScaler()
robust_scaled = robust_scaler.fit_transform(numeric_data)

robust_df = pd.DataFrame(
    robust_scaled,
    columns=numeric_data.columns
)

robust_df.to_csv(
    "dataset/eeg_robust.csv",
    index=False
)

# 5. Display results
print("\nFeature Scaling completed!")
print("Standard Scaling shape:", standard_df.shape)
print("Robust Scaling shape:", robust_df.shape)

print("\nStandard Scaling Preview:")
print(standard_df.head())

print("\nRobust Scaling Preview:")
print(robust_df.head())
