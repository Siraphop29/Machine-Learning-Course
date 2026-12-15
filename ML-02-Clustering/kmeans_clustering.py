
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# 1. Load scaled datasets
datasets = {
    "Standard": pd.read_csv("dataset/eeg_standard.csv"),
    "Robust": pd.read_csv("dataset/eeg_robust.csv")
}

# 2. Define K values
k_values = range(2, 11)

# Store evaluation results
all_results = []

# 3. Perform K-Means
for name, data in datasets.items():

    print(f"\n===== {name} Scaling =====")

    inertia_values = []
    silhouette_values = []

    for k in k_values:

        kmeans = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        labels = kmeans.fit_predict(data)

        inertia = kmeans.inertia_

        silhouette = silhouette_score(
            data,
            labels,
            sample_size=2000,
            random_state=42
        )

        inertia_values.append(inertia)
        silhouette_values.append(silhouette)

        all_results.append({
            "Scaling": name,
            "K": k,
            "Inertia": inertia,
            "Silhouette Score": silhouette
        })

        print(
            f"K={k} | "
            f"Inertia={inertia:.2f} | "
            f"Silhouette={silhouette:.4f}"
        )

    # 4. Plot evaluation graphs
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(list(k_values), inertia_values, marker="o")
    plt.title(f"Elbow Method - {name}")
    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Inertia")

    plt.subplot(1, 2, 2)
    plt.plot(list(k_values), silhouette_values, marker="o")
    plt.title(f"Silhouette Score - {name}")
    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Silhouette Score")

    plt.tight_layout()
    plt.savefig(f"dataset/kmeans_{name.lower()}.png")
    plt.close()

# 5. Save evaluation results
results_df = pd.DataFrame(all_results)

results_df.to_csv(
    "dataset/kmeans_evaluation.csv",
    index=False
)

# 6. Find the best K for each scaling method
print("\n===== BEST K RESULTS =====")

for name in datasets.keys():

    subset = results_df[
        results_df["Scaling"] == name
    ]

    best = subset.loc[
        subset["Silhouette Score"].idxmax()
    ]

    print(
        f"{name}: Best K = {int(best['K'])}, "
        f"Silhouette = {best['Silhouette Score']:.4f}"
    )

print("\nK-Means Clustering completed!")
