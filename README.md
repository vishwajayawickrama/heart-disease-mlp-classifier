# Heart Disease Risk Classification with Multilayer Perceptron (MLP)

Mini-project for **CM4310 / CM4311 – Artificial Neural Networks & Evolutionary Computing**.

## Overview

This project builds, trains, and evaluates a feedforward **Multilayer Perceptron (MLP)** using **Keras / TensorFlow** in Python to classify patient heart disease risk on the [UCI Heart Disease Dataset (ID=45)](https://archive.ics.uci.edu/dataset/45/heart+disease).

## Structure

- `heart_disease_mlp.ipynb` – End-to-end analysis, preprocessing, Keras/TensorFlow MLP modeling, evaluation, and controlled experiments.
- `requirements.txt` – Python dependencies.

## Scope & Deliverables

1. **Data Quality Inspection** – Instance count, feature types, missing values per column, and class distribution.
2. **Missing Values & Outlier Handling** – Leak-free imputation and numerical distribution/IQR outlier analysis with justification.
3. **Encoding & Splitting** – Nominal/binary feature encoding and stratified train/validation/test splitting prior to fitting transformers.
4. **MLP Model (Keras/TensorFlow)** – Feedforward neural network with hidden layer(s), non-linear activation, and binary cross-entropy loss.
5. **Evaluation** – Test-set confusion matrix, accuracy, precision, recall, F1-score, and clinical interpretation of false negatives vs. false positives.
6. **Controlled Experiments**:
   - **Input Standardization**: Standardized vs. unscaled numerical features (fixed architecture and seed).
   - **Hidden Layer Width & Depth**: Varying neuron counts (8, 16, 32, 64, 128) and comparing 1 vs. 2 hidden layers to analyze underfitting and overfitting.

## Setup

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install tensorflow ucimlrepo scikit-learn pandas numpy matplotlib seaborn jupyter
```

## Reference

Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). *Heart Disease* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X
