# Heart Disease Risk Classification with Multilayer Perceptron (MLP)

Mini-project for **CM4311: Artificial Neural Networks & Evolutionary Computing**.

## Overview

This project builds, trains, and evaluates a feedforward **Multilayer Perceptron (MLP)** using **Keras / TensorFlow** in Python to classify patient heart disease risk on the [UCI Heart Disease Dataset (ID=45)](https://archive.ics.uci.edu/dataset/45/heart+disease) (303 instances, 13 clinical features, binarized target `num > 0`).

## Repository Contents

- `heart_disease_mlp.ipynb`: Standalone end-to-end notebook covering dependency installation, data inspection, preprocessing, Keras/TensorFlow MLP training, evaluation, and controlled experiments.

## Tasks Covered

1. **Data Quality Inspection**: Total instances (303), feature metadata and dtypes, missing value counts (`ca`: 4, `thal`: 2), and class distributions across all categorical/discrete columns.
2. **Missing Values & Outlier Analysis**: Median/mode imputation and numerical summary statistics, 1.5 x IQR analysis, and boxplot/histogram inspection.
3. **Categorical Encoding & Leak-Free Split**: Stratified 70% / 15% / 15% train/validation/test split (`random_state=42`) performed prior to fitting a `ColumnTransformer` (median imputation + `StandardScaler` for numerical/ordinal features, mode imputation for binary features, mode imputation + `OneHotEncoder` for nominal features -> 22 encoded features).
4. **MLP Model (Keras/TensorFlow)**: Feedforward `Sequential` MLP (22 -> 32 ReLU -> 1 Sigmoid, 769 parameters) trained with Adam (`lr=0.001`), binary cross-entropy loss, and `EarlyStopping(patience=15)`.
5. **Confusion Matrix & Evaluation Metrics**: Held-out test-set confusion matrix (`TN=18, FP=7, FN=2, TP=19`), Accuracy, Precision, Recall, F1-score, and clinical discussion of false negatives vs. false positives.
6. **Controlled Experiments**:
   - **Input Standardization**: Standardized vs. unscaled raw numerical features with fixed architecture `(32,)` and seed (`42`).
   - **Hidden Layer Width & Depth**: 15 architectures across 9 single-layer widths (`2, 4, 8, 16, 32, 64, 128, 256, 512`) and deeper 2-to-5 hidden-layer networks (`(32, 16)` through `(128, 64, 32, 16, 8)`) analyzing underfitting vs. overfitting.

## Key Results

- **MLP Test Performance (`n = 46`)**: Accuracy `80.43%`, Precision `73.08%`, Recall `90.48%`, F1-Score `80.85%` (converged in 34 epochs, best epoch 19, `Val Loss = 0.4037`).
- **Input Standardization**: Converged 4.4x faster (34 vs. 150 epochs) with lower validation loss (`0.4037` vs. `0.4502`) and higher validation accuracy (`82.61%` vs. `78.26%`).
- **Width & Depth Sweep (100 epochs)**: Compact single-layer models generalized best (`(4,)`: `Val Loss = 0.4335`, `Val Acc = 78.26%`; `(8,)`: `Test Acc = 89.13%`, `Test F1 = 0.8837`), while wide (`256`, `512`) and deep (2 to 5 hidden layers) networks reached `100%` training accuracy with severe overfitting (`Val Loss` up to `2.1160`).

## Setup & Usage

Open and run `heart_disease_mlp.ipynb` directly in Jupyter Notebook, VS Code, or Google Colab — the first code cell installs all required Python packages (`tensorflow`, `ucimlrepo`, `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `seaborn`) automatically.

```bash
jupyter notebook heart_disease_mlp.ipynb
```

## Reference

Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). *Heart Disease* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X
