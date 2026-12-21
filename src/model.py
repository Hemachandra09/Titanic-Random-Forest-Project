"""
model.py
--------
Train, predict and evaluate the Random Forest model, and draw the
confusion matrix and feature importance charts.
"""

import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from src import config
from src.preprocessing import build_preprocessor


def split_data(X, y):
    """Split into training set (80%) and testing set (20%)."""
    # stratify=y keeps the same survived/not-survived ratio in both sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y,
    )
    print(f"Training rows: {len(X_train)}   Testing rows: {len(X_test)}")
    return X_train, X_test, y_train, y_test


def train_model(X_train, y_train):
    """Build the full pipeline (preprocessing + Random Forest) and train it."""
    pipeline = Pipeline(steps=[
        ("preprocessor", build_preprocessor()),
        ("classifier", RandomForestClassifier(
            n_estimators=config.N_ESTIMATORS,
            max_depth=config.MAX_DEPTH,
            min_samples_leaf=config.MIN_SAMPLES_LEAF,
            random_state=config.RANDOM_STATE,
        )),
    ])
    pipeline.fit(X_train, y_train)   # <- the actual training happens here
    print("Random Forest model trained successfully.")
    return pipeline


def save_model(pipeline):
    """Save the trained pipeline to disk using Joblib."""
    config.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, config.MODEL_PATH)
    print(f"Model saved to: {config.MODEL_PATH}")


def evaluate_model(pipeline, X_train, y_train, X_test, y_test):
    """Predict on the test set and calculate all evaluation metrics."""
    y_pred = pipeline.predict(X_test)  # <- predictions

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
        "train_accuracy": pipeline.score(X_train, y_train),
    }

    # 5-fold cross-validation on the training data (extra reliability check)
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring="accuracy")
    metrics["cv_accuracy_mean"] = cv_scores.mean()
    metrics["cv_accuracy_std"] = cv_scores.std()

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    metrics["confusion_matrix"] = {"TN": int(tn), "FP": int(fp),
                                   "FN": int(fn), "TP": int(tp)}
    metrics["test_rows"] = int(len(y_test))

    print(f"Accuracy  : {metrics['accuracy']:.4f}")
    print(f"Precision : {metrics['precision']:.4f}")
    print(f"Recall    : {metrics['recall']:.4f}")
    print(f"F1-score  : {metrics['f1_score']:.4f}")
    print(f"Training accuracy (for over-fitting check): {metrics['train_accuracy']:.4f}")
    print(f"5-fold CV accuracy: {metrics['cv_accuracy_mean']:.4f} "
          f"(+/- {metrics['cv_accuracy_std']:.4f})")
    print("Confusion matrix [rows = actual, columns = predicted]:")
    print(cm)

    return metrics, cm


def plot_confusion_matrix(cm):
    """Draw and save the confusion matrix as a heatmap."""
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Not survived", "Survived"],
                yticklabels=["Not survived", "Survived"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix (Test Set)")
    plt.tight_layout()
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(config.FIGURES_DIR / "07_confusion_matrix.png", dpi=150)
    plt.close()


def get_feature_importance(pipeline):
    """Return a table of feature names and their importance scores."""
    names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    # remove the "num__" / "cat__" prefixes to make names readable
    names = [n.split("__", 1)[1] for n in names]
    importances = pipeline.named_steps["classifier"].feature_importances_
    table = pd.DataFrame({"Feature": names, "Importance": importances})
    return table.sort_values("Importance", ascending=False).reset_index(drop=True)


def plot_feature_importance(importance_table):
    """Draw and save the feature importance bar chart."""
    top = importance_table.head(10).iloc[::-1]  # top 10, biggest at the top
    plt.figure(figsize=(6.5, 4.5))
    plt.barh(top["Feature"], top["Importance"], color="#1b9e77")
    plt.xlabel("Importance score")
    plt.title("Top 10 Feature Importances (Random Forest)")
    plt.tight_layout()
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(config.FIGURES_DIR / "08_feature_importance.png", dpi=150)
    plt.close()


def save_metrics(metrics):
    """Save the real results to a JSON file (the PDF report reads this file)."""
    config.METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)

    def to_builtin(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        raise TypeError

    with open(config.METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, default=to_builtin)
    print(f"Metrics saved to: {config.METRICS_PATH}")
