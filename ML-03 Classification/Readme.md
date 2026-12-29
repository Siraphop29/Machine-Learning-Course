# ML-03 Classification

## 📌 Project Overview

ML-03 Classification is a Machine Learning project that focuses on classifying human emotional states using EEG (Electroencephalogram) signals.

The project uses EEG features and Decision Tree classification algorithms to analyze and predict different emotional conditions based on three main classification tasks:

1. **Arousal Classification** – Classifies the level of emotional intensity.
2. **Valence Classification** – Classifies the emotional state from negative to positive.
3. **Emotion Classification** – Groups emotional states using the Valence-Arousal Quadrant Model.

Additionally, the project includes Stress Classification and Decision Tree model optimization to evaluate the performance of machine learning models.

---

## 🎯 Project Objectives

- Study and understand EEG signals for emotion classification.
- Prepare and clean EEG datasets before model training.
- Apply signal filtering techniques to EEG data.
- Analyze Arousal and Valence distributions.
- Develop Decision Tree classification models.
- Classify emotional states using the Quadrant Model.
- Evaluate model performance using classification metrics.
- Compare base and optimized Decision Tree models.
- Visualize classification results for analysis and interpretation.

---

## 📂 Project Structure

```text
ML-03 Classification/
│
├── Figures/
│   ├── 1_arousal_clean_distribution.png
│   ├── 1_valence_arousal_distribution.png
│   ├── 1_valence_clean_distribution.png
│   │
│   ├── 2_arousal_clean_decision_tree.png
│   ├── 2_emotion_decision_tree.png
│   ├── 2_valence_clean_decision_tree.png
│   │
│   ├── 3_arousal_clean_confusion_matrix.png
│   ├── 3_emotion_confusion_matrix.png
│   ├── 3_valence_clean_confusion_matrix.png
│   │
│   ├── 4_arousal_clean_metrics_bar.png
│   ├── 4_emotion_metrics_bar.png
│   ├── 4_valence_clean_metrics_bar.png
│   │
│   ├── eeg_confusion_matrix.png
│   └── eeg_decision_tree_clean.png
│
├── model/
│   ├── dt_base.pkl
│   └── dt_best.pkl
│
├── Results/
│   ├── eeg_clean.csv
│   ├── eeg_dataset.csv
│   ├── features_raw_filtered.csv
│   └── features_raw.csv
│
├── arousalTrain.py
├── clearbinfeature.py
├── emotion_Quadrant.py
├── setDATAeeg.py
├── trainModel.py
├── trainTestDecisionTree.py
├── valeanceTrain.py
│
└── README.md
```

---

## ⚙️ Project Workflow

The project is divided into five main stages.

### 1. Data Preparation

The EEG dataset is loaded and prepared for machine learning.

The `setDATAeeg.py` script performs the following operations:

- Loads the original EEG dataset.
- Removes duplicate records.
- Separates input features and target variables.
- Handles numerical and categorical features.
- Splits data into training and testing sets.
- Applies IQR-based outlier clipping using training data boundaries.
- Uses StandardScaler and OneHotEncoder for preprocessing.
- Trains an initial Decision Tree model.
- Exports the cleaned dataset as `eeg_clean.csv`.

**Input:** `eeg_dataset.csv`

**Output:** `eeg_clean.csv`

### 2. EEG Signal Filtering

The `clearbinfeature.py` script prepares raw EEG signals using signal processing techniques.

The main operations include:

- Removing empty columns.
- Removing duplicate records.
- Applying a Notch Filter to reduce 50 Hz power-line interference.
- Applying a Butterworth Bandpass Filter between 0.5–45 Hz.
- Exporting the filtered EEG dataset.

**Input:** `features_raw.csv`

**Output:** `features_raw_filtered.csv`

### 3. Feature Classification

The prepared EEG dataset is used to train different classification models.

Three main classification tasks are performed:

- Arousal Classification
- Valence Classification
- Emotion Classification

A separate Stress Classification model is also developed.

### 4. Model Evaluation

The classification models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Macro F1-Score
- Confusion Matrix

### 5. Model Optimization

The `trainModel.py` script compares different Decision Tree configurations using Stratified K-Fold Cross-Validation.

The selected model is saved for future use.

---

# 📊 Experimental Results

## 1. Arousal Classification

Arousal represents the level of emotional intensity or activation.

The classification model divides Arousal into three levels:

| Class | Description |
|---|---|
| Level 0 | Low |
| Level 1 | Medium |
| Level 2 | High |

### 1.1 Arousal Class Distribution

The following graph illustrates the distribution of EEG samples across the three Arousal levels.

![Arousal Distribution](Figures/1_arousal_clean_distribution.png)

**Explanation:**

This graph shows the number of samples belonging to each Arousal class. It helps identify the distribution of data and whether some classes contain significantly more samples than others.

### 1.2 Arousal Decision Tree

The Decision Tree model is used to classify EEG features into different Arousal levels.

![Arousal Decision Tree](Figures/2_arousal_clean_decision_tree.png)

**Explanation:**

The Decision Tree visualization illustrates how the model makes classification decisions based on EEG features and other input variables.

The displayed tree shows the top three levels to make the decision process easier to understand.

### 1.3 Arousal Confusion Matrix

![Arousal Confusion Matrix](Figures/3_arousal_clean_confusion_matrix.png)

**Explanation:**

The Confusion Matrix compares actual Arousal classes with predicted classes.

- Correct predictions appear along the diagonal.
- Incorrect predictions appear outside the diagonal.
- The matrix helps identify which Arousal levels are frequently confused by the model.

### 1.4 Arousal Performance Metrics

![Arousal Metrics](Figures/4_arousal_clean_metrics_bar.png)

**Explanation:**

This graph compares Precision, Recall, and F1-Score for each Arousal level.

These metrics help evaluate the classification performance of the model for individual classes.

---

## 2. Valence Classification

Valence represents the emotional direction, ranging from negative to positive.

The classification model divides Valence into three levels:

| Class | Description |
|---|---|
| Level 0 | Negative |
| Level 1 | Neutral |
| Level 2 | Positive |

### 2.1 Valence Class Distribution

![Valence Distribution](Figures/1_valence_clean_distribution.png)

**Explanation:**

This graph illustrates the distribution of EEG samples across the three Valence classes.

It helps understand how negative, neutral, and positive emotional labels are distributed within the dataset.

### 2.2 Valence Decision Tree

![Valence Decision Tree](Figures/2_valence_clean_decision_tree.png)

**Explanation:**

The Decision Tree visualization demonstrates how EEG features are used to classify Valence levels.

The model applies decision rules to separate negative, neutral, and positive classes.

### 2.3 Valence Confusion Matrix

![Valence Confusion Matrix](Figures/3_valence_clean_confusion_matrix.png)

**Explanation:**

The Confusion Matrix shows the relationship between actual and predicted Valence classes.

It helps evaluate the model's ability to distinguish between negative, neutral, and positive emotional states.

### 2.4 Valence Performance Metrics

![Valence Metrics](Figures/4_valence_clean_metrics_bar.png)

**Explanation:**

This graph presents Precision, Recall, and F1-Score for each Valence class.

The results can be used to identify which emotional categories are classified more accurately.

---

## 3. Emotion Classification Using the Quadrant Model

The project uses Valence and Arousal values to generate four emotional groups.

The emotion classification is based on the following rules:

| Emotional Group | Valence | Arousal |
|---|---|---|
| Happy / Excited | ≥ 2 | ≥ 1 |
| Stressed / Angry | 0 | ≥ 1 |
| Calm / Relaxed | ≥ 1 | 0 |
| Sad / Tired | Other combinations | Other combinations |

These groups are generated using rule-based labels from Valence and Arousal values.

### 3.1 Valence and Arousal Distribution

![Valence Arousal Distribution](Figures/1_valence_arousal_distribution.png)

**Explanation:**

This heatmap displays the relationship between Valence and Arousal values.

Each cell represents the number of samples belonging to a specific combination of Valence and Arousal.

This visualization helps explain how emotional states are distributed across the two dimensions.

### 3.2 Emotion Decision Tree

![Emotion Decision Tree](Figures/2_emotion_decision_tree.png)

**Explanation:**

The Decision Tree model uses EEG features to classify samples into four emotional groups.

The input features include:

- Age
- EEG Mean
- EEG Standard Deviation
- EEG Maximum
- EEG Minimum

Valence and Arousal are excluded from the model input because they are used to generate the emotion labels.

### 3.3 Emotion Confusion Matrix

![Emotion Confusion Matrix](Figures/3_emotion_confusion_matrix.png)

**Explanation:**

The Confusion Matrix evaluates how accurately the model predicts the four emotional groups.

It helps identify classification errors between different emotional categories.

### 3.4 Emotion Performance Metrics

![Emotion Metrics](Figures/4_emotion_metrics_bar.png)

**Explanation:**

This graph compares Precision, Recall, and F1-Score across the four emotional groups.

It provides an overview of the model's classification performance for each group.

---

## 4. Stress Classification

In addition to Arousal, Valence, and Emotion Classification, the project also includes Stress Classification using EEG features.

The model uses a Decision Tree Classifier to predict stress levels.

### 4.1 Stress Decision Tree

![Stress Decision Tree](Figures/eeg_decision_tree_clean.png)

**Explanation:**

The Decision Tree visualization illustrates the classification rules used to predict stress levels based on EEG features.

The visualization displays the top three levels of the tree to make the decision structure easier to interpret.

### 4.2 Stress Confusion Matrix

![Stress Confusion Matrix](Figures/eeg_confusion_matrix.png)

**Explanation:**

The Confusion Matrix evaluates the predicted stress levels against the actual stress labels.

It provides information about correct and incorrect predictions for each stress category.

---

# 🌳 Machine Learning Algorithm

## Decision Tree Classifier

Decision Tree is a supervised machine learning algorithm that classifies data by splitting it into smaller groups based on feature conditions.

In this project, Decision Tree is applied to:

- Arousal Classification
- Valence Classification
- Emotion Classification
- Stress Classification

### Model Parameters

The classification scripts use the following main parameters:

| Parameter | Value | Description |
|---|---:|---|
| max_depth | 5 | Maximum tree depth |
| min_samples_leaf | 10 | Minimum samples per leaf |
| random_state | 42 | Reproducibility |

The Stress Classification model uses a similar configuration, while the `trainModel.py` script evaluates multiple parameter combinations.

---

# 📈 Model Evaluation

The project evaluates classification models using the following metrics.

| Metric | Description |
|---|---|
| Accuracy | Measures the proportion of correct predictions. |
| Precision | Measures how many predicted positive samples are correct. |
| Recall | Measures how many actual positive samples are correctly identified. |
| F1-Score | Combines Precision and Recall. |
| Macro F1-Score | Calculates the average F1-Score across classes equally. |
| Confusion Matrix | Displays actual and predicted class relationships. |

The experimental figures are generated automatically by the Python scripts and saved as PNG images.

---

# 💾 Model Training and Optimization

The `trainModel.py` script performs model training and optimization.

### 1. Base Model

A standard Decision Tree model is trained as the baseline model.

Output:

`model/dt_base.pkl`

### 2. Hyperparameter Selection

Four Decision Tree configurations are compared:

| Model | max_depth | min_samples_leaf | class_weight |
|---|---:|---:|---|
| Model 1 | 3 | 10 | Default |
| Model 2 | 5 | 10 | Default |
| Model 3 | 6 | 10 | Default |
| Model 4 | 8 | 5 | Balanced |

The models are evaluated using 5-Fold Stratified Cross-Validation with Macro F1-Score.

### 3. Best Model

The configuration with the highest Cross-Validation Macro F1-Score is selected and trained.

Output:

`model/dt_best.pkl`

### 4. Model Comparison

The Base Model and Best Model are evaluated on the same test dataset using:

- Accuracy
- Macro F1-Score

The results are printed in the terminal after training.

---

# 🛠️ Tools and Technologies

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation |
| NumPy | Numerical computation |
| SciPy | EEG signal filtering |
| Scikit-learn | Machine Learning and evaluation |
| Matplotlib | Data visualization |
| Joblib | Model serialization |
| Visual Studio Code | Development environment |
| GitHub | Version control and project hosting |

---

# 📦 Installation

### 1. Clone the Repository

```bash
git clone https://github.com/USERNAME/ML-03-Classification.git
```

### 2. Navigate to the Project Directory

```bash
cd ML-03-Classification
```

### 3. Install Required Libraries

```bash
pip install numpy pandas scipy scikit-learn matplotlib joblib
```

---

# ▶️ How to Run

Run the scripts from the project directory.

### Step 1: Prepare the EEG Dataset

```bash
python setDATAeeg.py
```

This script prepares the dataset and generates `eeg_clean.csv`.

### Step 2: Train Arousal Classification

```bash
python arousalTrain.py
```

### Step 3: Train Valence Classification

```bash
python valeanceTrain.py
```

### Step 4: Train Emotion Classification

```bash
python emotion_Quadrant.py
```

### Step 5: Train and Test Stress Classification

```bash
python trainTestDecisionTree.py
```

### Step 6: Optimize and Save Models

```bash
python trainModel.py
```

### Optional: EEG Signal Filtering

```bash
python clearbinfeature.py
```

**Important Notes:**

- `setDATAeeg.py` requires `eeg_dataset.csv`.
- `clearbinfeature.py` requires `features_raw.csv`.
- The classification scripts require `eeg_clean.csv`.
- The scripts use relative file paths, so input CSV files must be placed where the scripts can access them.
- Generated PNG files should be organized in the `Figures/` directory to match the image paths used in this README.
- The `trainModel.py` script saves trained models in the `model/` directory.

---

# 📁 Output Files

The project generates three main types of outputs.

### 1. Figures

Contains visualizations of:

- Data Distribution
- Decision Tree
- Confusion Matrix
- Classification Performance Metrics

### 2. Results

Contains prepared and filtered EEG datasets:

- `eeg_clean.csv`
- `eeg_dataset.csv`
- `features_raw_filtered.csv`
- `features_raw.csv`

### 3. Model

Contains trained Decision Tree models:

- `dt_base.pkl`
- `dt_best.pkl`

---

# 📝 Conclusion

This project demonstrates the application of supervised machine learning techniques to EEG-based emotion classification.

By using Decision Tree algorithms, the project explores the classification of Arousal, Valence, Emotion Groups, and Stress levels.

Data visualization, Confusion Matrices, and classification metrics are used to analyze model performance and understand the classification results.

The project also includes model optimization using Stratified K-Fold Cross-Validation to select a suitable Decision Tree configuration.

---

## 👨‍💻 Author

**[Siraphop]**

Computer Engineering

Machine Learning Project – ML-03 Classification

**Tools:** Python | Scikit-learn | Pandas | NumPy | Matplotlib