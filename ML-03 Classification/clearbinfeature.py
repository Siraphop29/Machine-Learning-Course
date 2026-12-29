import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, iirnotch

raw = pd.read_csv("features_raw.csv")

# 1. ลบคอลัมน์ว่างล้วนและแถวซ้ำ
raw_clean = raw.drop(columns=[c for c in raw.columns if c.startswith("Unnamed:") or raw[c].isna().all()])
raw_clean = raw_clean.drop_duplicates().reset_index(drop=True)

# 2. กรองสัญญาณ (ตั้ง fs ให้ตรงกับข้อมูลจริงก่อนรัน)
def filter_eeg_df(df, fs=256.0, notch_freq=50.0, lowcut=0.5, highcut=45.0):
    data = df.to_numpy(dtype=float).T  # (n_channels, n_samples)
    b_n, a_n = iirnotch(notch_freq, Q=30.0, fs=fs)
    data = filtfilt(b_n, a_n, data, axis=-1)

    nyq = 0.5 * fs
    b_b, a_b = butter(4, [lowcut / nyq, highcut / nyq], btype="band")
    data = filtfilt(b_b, a_b, data, axis=-1)
    return pd.DataFrame(data.T, columns=df.columns)

raw_filtered = filter_eeg_df(raw_clean, fs=256.0, notch_freq=50.0)
raw_filtered.to_csv("features_raw_filtered.csv", index=False)
print("Saved features_raw_filtered.csv:", raw_filtered.shape)
