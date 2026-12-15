# ML-02-Clustering

EEG Clustering is a Python-based Machine Learning project that analyzes EEG (Electroencephalogram) signals using unsupervised learning techniques. The project focuses on data inspection, preprocessing, feature scaling, K-Means clustering, performance evaluation, and PCA visualization.

It compares StandardScaler and RobustScaler to study how different scaling methods affect clustering performance and the grouping of EEG signals.

## Dataset and Experiment Setup

| Setting | Value |
|---|---|
| Dataset | EEG Dataset |
| Samples | 8,064 |
| Features | 32 EEG signal features |
| Data format | CSV |
| Missing Values | 0 |
| Duplicate Rows | 0 |
| Preprocessing | Remove empty columns and inspect data |
| Scaling | StandardScaler and RobustScaler |
| Algorithm | K-Means Clustering |
| Clusters | k = 2 and k = 3 |
| Evaluation | Silhouette Score |
| Visualization | PCA (Principal Component Analysis) |

## Project Structure

```text
ML-02-Clustering/
│
├── dataset/
│   ├── Readme.md
│   └── requirements.txt
│
├── figures/
│   ├── eeg_boxplot.png
│   ├── eeg_pca_clusters.png
│   ├── kmeans_robust.png
│   └── kmeans_standard.png
│
├── results/
│   ├── cluster_distribution.csv
│   ├── cluster_mean.csv
│   ├── cluster_median.csv
│   ├── eeg_cluster_k2.csv
│   ├── eeg_cluster_k3.csv
│   ├── eeg_pca_results.csv
│   ├── eeg_robust.csv
│   ├── eeg_standard.csv
│   ├── features_clean.csv
│   ├── features_raw.csv
│   ├── final_comparison.csv
│   ├── kmeans_evaluation.csv
│   └── outlier_report.csv
│
├── cluster_analysis.py
├── compare_clustering.py
├── feature_scaling.py
├── final_clustering.py
├── inspect_data.py
├── kmeans_clustering.py
├── pca_visualization.py
└── verify_scaling.py
```

## Folder and File Description

| Folder / File | Description |
|---|---|
| `dataset/` | Dataset information and required libraries |
| `figures/` | Graphs and visualization results |
| `results/` | CSV files containing experimental results |
| `cluster_analysis.py` | Analyze clustering results |
| `compare_clustering.py` | Compare clustering performance |
| `feature_scaling.py` | Perform feature scaling |
| `final_clustering.py` | Perform final clustering analysis |
| `inspect_data.py` | Inspect and explore the dataset |
| `kmeans_clustering.py` | Apply K-Means clustering |
| `pca_visualization.py` | Visualize clustering results using PCA |
| `verify_scaling.py` | Verify feature scaling results |
| `requirements.txt` | Required Python packages |

## Clustering Performance

### Silhouette Score Comparison

| Scaling Method | k = 2 | k = 3 |
|---|---:|---:|
| StandardScaler | 0.5349 | 0.5536 |
| RobustScaler | 0.5873 | **0.6123** |

**Summary:** RobustScaler achieves higher Silhouette Scores than StandardScaler in both experiments. The highest score is 0.6123 with RobustScaler and k = 3, indicating better separation between clusters in this experiment.

### Cluster Distribution (RobustScaler, k = 3)

| Cluster | Samples | Percentage |
|---|---:|---:|
| Cluster 0 | 7,473 | 92.67% |
| Cluster 1 | 285 | 3.53% |
| Cluster 2 | 306 | 3.79% |
| **Total** | **8,064** | **100%** |

The clustering results show an imbalanced distribution, with most samples assigned to Cluster 0.

## Visualization

## Visualization

### 1. EEG Data Distribution

![EEG Boxplot](figures/eeg_boxplot.png)

The boxplot visualizes the distribution of EEG features and helps identify potential outliers.

### 2. PCA Clustering Visualization

![PCA Clustering](figures/eeg_pca_clusters.png)

PCA reduces the feature dimensions to two principal components, allowing the clustering results to be visualized in a 2D space.

### 3. K-Means with RobustScaler

![K-Means RobustScaler](figures/kmeans_robust.png)

This visualization shows the clustering results using RobustScaler, which reduces the influence of outliers during feature scaling.

### 4. K-Means with StandardScaler

![K-Means StandardScaler](figures/kmeans_standard.png)

This visualization shows the clustering results using StandardScaler, allowing comparison with the RobustScaler method.
## Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)

## Installation on Windows

Run the following PowerShell commands from the project root.

### 1. Set Up

```powershell
py --version
py -m venv .venv
```

### 2. Install Dependencies

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r dataset/requirements.txt
```

### 3. Prepare Dataset

Place the EEG dataset CSV files inside the `results/` folder.

The project uses:

```text
dataset/
├── features_raw.csv
└── features_clean.csv
```

### 4. Run the Project

Execute the Python scripts from the project root using the virtual environment.

```powershell
.\.venv\Scripts\python.exe inspect_data.py
.\.venv\Scripts\python.exe feature_scaling.py
.\.venv\Scripts\python.exe verify_scaling.py
.\.venv\Scripts\python.exe kmeans_clustering.py
.\.venv\Scripts\python.exe final_clustering.py
.\.venv\Scripts\python.exe pca_visualization.py
.\.venv\Scripts\python.exe cluster_analysis.py
.\.venv\Scripts\python.exe compare_clustering.py
```

## Conclusion

This project demonstrates how K-Means clustering can be applied to EEG data using different feature scaling techniques.

The experimental results show that RobustScaler performs better than StandardScaler based on the Silhouette Score. The best result is 0.6123 with k = 3.

However, the cluster distribution is highly imbalanced, indicating that most samples belong to one cluster. Further investigation of feature selection, data characteristics, and clustering techniques may help improve the results.

## References

- Scikit-learn Documentation: https://scikit-learn.org/
- Pandas Documentation: https://pandas.pydata.org/docs/
- NumPy Documentation: https://numpy.org/doc/
- Matplotlib Documentation: https://matplotlib.org/stable/

---

⭐ Machine Learning • Data Analysis • Clustering
