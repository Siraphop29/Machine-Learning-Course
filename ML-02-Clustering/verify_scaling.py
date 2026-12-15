
import pandas as pd

# Read scaled datasets
standard = pd.read_csv("dataset/eeg_standard.csv")
robust = pd.read_csv("dataset/eeg_robust.csv")

print("=== DATA SHAPE ===")
print("Standard:", standard.shape)
print("Robust:", robust.shape)

print("\n=== STANDARD SCALER ===")
print("Mean:")
print(standard.mean().round(4))

print("\n=== ROBUST SCALER ===")
print("Median:")
print(robust.median().round(4))

print("\nVerification completed!")
