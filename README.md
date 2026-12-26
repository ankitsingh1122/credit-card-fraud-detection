# Credit Card Fraud Prediction System

End-to-end preprocessing and classification pipeline designed to detect fraudulent credit card transactions across a highly imbalanced dataset (**0.17% fraud instances**).

## Key Features
- **Imbalanced Data Handling:** Preprocessing and classification workflow built for severely skewed transaction data (0.17% fraud rate).
- **PCA Dimensionality Reduction:** Transforms high-dimensional transaction features into orthogonal principal components while retaining **95%+ variance**.
- **Model Evaluation:** Focuses on metrics suited for imbalanced classification (precision, recall, F1-score, ROC-AUC).

## Tech Stack
Python | Scikit-learn | Pandas | NumPy | Jupyter Notebook

## Project Structure
- `train_pipeline.py` — End-to-end preprocessing, PCA, training, and evaluation pipeline
- `evaluate.py` — Reusable evaluation metrics and F1 threshold tuning utilities
- `requirements.txt` — Python package dependencies

## Setup
Install dependencies from `requirements.txt` and run the pipeline:
```bash
pip install -r requirements.txt
python train_pipeline.py --model logreg
```
To use a real dataset with Random Forest:
```bash
python train_pipeline.py --data creditcard.csv --model rf
```
