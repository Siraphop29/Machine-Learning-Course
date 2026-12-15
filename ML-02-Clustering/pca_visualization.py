
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# 1. Load Robust Scaled data
df = pd.read_csv("dataset/eeg_robust.csv")

# 2. Perform K-Means
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

labels = kmeans.fit_predict(df)

# 3. Reduce dimensions using PCA
pca = PCA(n_components=2)

pca_data = pca.fit_transform(df)

# 4. Create DataFrame
pca_df = pd.DataFrame({
    "PC1": pca_data[:, 0],
    "PC2": pca_data[:, 1],
    "Cluster": labels
})

# 5. Display explained variance
print("Explained Variance Ratio:")
print(pca.explained_variance_ratio_)

print(
    "Total Explained Variance:",
    round(sum(pca.explained_variance_ratio_) * 100, 2),
    "%"
)

# 6. Plot clusters
plt.figure(figsize=(10, 7))

for cluster in sorted(pca_df["Cluster"].unique()):

    cluster_data = pca_df[
        pca_df["Cluster"] == cluster
    ]

    plt.scatter(
        cluster_data["PC1"],
        cluster_data["PC2"],
        label=f"Cluster {cluster}",
        alpha=0.6,
        s=15
    )

plt.title("EEG Data Clustering using PCA")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    "dataset/eeg_pca_clusters.png",
    dpi=300
)

plt.show()

# 7. Save PCA results
pca_df.to_csv(
    "dataset/eeg_pca_results.csv",
    index=False
)

print("\nPCA Visualization completed!")
