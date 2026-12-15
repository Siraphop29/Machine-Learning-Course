
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# 1. Load Robust Scaled data
df = pd.read_csv("dataset/eeg_robust.csv")

# 2. Compare K = 2 and K = 3
for k in [2, 3]:

    print(f"\n===== K = {k} =====")

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(df)

    # Calculate Silhouette Score using all data
    score = silhouette_score(df, labels)

    print("Silhouette Score:", round(score, 4))

    # Count data in each cluster
    cluster_counts = pd.Series(labels).value_counts().sort_index()

    print("\nCluster Distribution:")
    print(cluster_counts)

    # Save clustering results
    result = df.copy()
    result["Cluster"] = labels

    result.to_csv(
        f"dataset/eeg_cluster_k{k}.csv",
        index=False
    )

print("\nFinal clustering verification completed!")
