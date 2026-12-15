
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

datasets = {
    "Standard": "dataset/eeg_standard.csv",
    "Robust": "dataset/eeg_robust.csv"
}

results = []

for name, path in datasets.items():

    df = pd.read_csv(path)

    print(f"\n===== {name} Scaling =====")

    for k in [2, 3]:

        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        labels = model.fit_predict(df)

        score = silhouette_score(df, labels)

        results.append({
            "Scaling": name,
            "K": k,
            "Silhouette Score": score
        })

        print(f"\nK = {k}")
        print("Silhouette Score:", round(score, 4))
        print("Cluster Distribution:")
        print(pd.Series(labels).value_counts().sort_index())

result_df = pd.DataFrame(results)

result_df.to_csv(
    "dataset/final_comparison.csv",
    index=False
)

print("\n===== FINAL COMPARISON =====")
print(result_df)
