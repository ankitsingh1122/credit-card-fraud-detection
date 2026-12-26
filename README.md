# Credit Card Fraud Prediction System

End-to-end preprocessing and classification pipeline designed to detect fraudulent credit card transactions across a highly imbalanced dataset (**0.17% fraud instances**).

## Key Features
- **Imbalanced Data Handling:** Preprocessing and classification workflow built for severely skewed transaction data (0.17% fraud rate).
- **PCA Dimensionality Reduction:** Transforms high-dimensional transaction features into orthogonal principal components while retaining **95%+ variance**.
- **Model Evaluation:** Focuses on metrics suited for imbalanced classification (precision, recall, F1-score, ROC-AUC).

## Tech Stack
Python | Scikit-learn | Pandas | NumPy | Jupyter Notebook

## Planned Project Structure
- notebooks/ — Data preprocessing, PCA & classification pipeline
- src/ — Reusable preprocessing and evaluation utilities
- requirements.txt

## Setup
Install dependencies from requirements.txt and open the pipeline notebook in Jupyter.
