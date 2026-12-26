import argparse
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.datasets import make_classification
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from evaluate import evaluate_predictions, find_best_f1_threshold

def load_dataset(csv_path):
    if csv_path and Path(csv_path).exists():
        df = pd.read_csv(csv_path)
        return df.drop(columns=["Class"]), df["Class"].astype(int)
    X_arr, y_arr = make_classification(
        n_samples=20000, n_features=30, n_informative=12, n_redundant=8,
        weights=[0.9983, 0.0017], flip_y=0.0005, random_state=42,
    )
    cols = [f"V{i}" for i in range(1, 29)] + ["Time", "Amount"]
    return pd.DataFrame(X_arr, columns=cols), pd.Series(y_arr, name="Class")

def build_pipeline(model_name="logreg"):
    clf = (
        RandomForestClassifier(n_estimators=200, max_depth=12, class_weight="balanced", random_state=42, n_jobs=-1)
        if model_name == "rf"
        else LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    )
    return Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=0.95, random_state=42)),
        ("classifier", clf),
    ])

def main():
    parser = argparse.ArgumentParser(description="Credit Card Fraud Prediction Pipeline")
    parser.add_argument("--data", type=str, default=None, help="Path to creditcard.csv")
    parser.add_argument("--model", choices=["logreg", "rf"], default="logreg")
    parser.add_argument("--save-model", type=str, default="fraud_pipeline.joblib")
    args = parser.parse_args()

    X, y = load_dataset(args.data)
    print(f"Dataset shape: {X.shape} | Fraud rate: {y.mean()*100:.3f}% ({int(y.sum())} positive)")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    pipe = build_pipeline(args.model)
    pipe.fit(X_train, y_train)
    pca = pipe.named_steps["pca"]
    print(f"PCA components: {pca.n_components_} / {X.shape[1]} ({np.sum(pca.explained_variance_ratio_)*100:.2f}% variance)")

    y_prob = pipe.predict_proba(X_test)[:, 1]
    best_t = find_best_f1_threshold(y_test.to_numpy(), y_prob)
    m = evaluate_predictions(y_test.to_numpy(), y_prob, threshold=best_t)
    print(f"Metrics (t={m['threshold']}): ROC-AUC={m['roc_auc']} | PR-AUC={m['pr_auc']} | P={m['precision']} | R={m['recall']} | F1={m['f1']}")
    print(m["report"])
    joblib.dump(pipe, args.save_model)
    print(f"Saved model pipeline to {args.save_model}")

if __name__ == "__main__":
    main()
