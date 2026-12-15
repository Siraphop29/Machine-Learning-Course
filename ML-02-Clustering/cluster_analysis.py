
import pandas as pd

# 1. Load original cleaned data
original = pd.read_csv("dataset/features_clean.csv")

# 2. Load clustering results
clustered = pd.read_csv("dataset/eeg_cluster_k3.csv")

# 3. Check dataset consistency
if len(original) != len(clustered):
    raise ValueError("Dataset row counts do not match!")

if "Cluster" not in clustered.columns:
    raise ValueError("Cluster column not found!")

# 4. Select numeric features
features = original.select_dtypes(include="number")

# 5. Add cluster labels
features["Cluster"] = clustered["Cluster"].values

# 6. Count samples in each cluster
print("===== CLUSTER DISTRIBUTION =====")

distribution = features["Cluster"].value_counts().sort_index()

print(distribution)

# 7. Calculate percentage
percentage = (
    features["Cluster"].value_counts(normalize=True)
    .sort_index() * 100
)

print("\n===== CLUSTER PERCENTAGE =====")
print(percentage.round(2))

# 8. Calculate mean of each feature
cluster_mean = features.groupby("Cluster").mean()

print("\n===== CLUSTER FEATURE MEAN =====")
print(cluster_mean.round(4))

# 9. Calculate median of each feature
cluster_median = features.groupby("Cluster").median()

print("\n===== CLUSTER FEATURE MEDIAN =====")
print(cluster_median.round(4))

# 10. Save results
distribution_df = pd.DataFrame({
    "Cluster": distribution.index,
    "Samples": distribution.values,
    "Percentage": percentage.values
})

distribution_df.to_csv(
    "dataset/cluster_distribution.csv",
    index=False
)

cluster_mean.to_csv(
    "dataset/cluster_mean.csv"
)

cluster_median.to_csv(
    "dataset/cluster_median.csv"
)

print("\nCluster Analysis completed!")
