"""
main.py  -  START HERE
----------------------
Run this one file to execute the WHOLE project:

    python main.py

Steps performed:
  1. Load and explore the data (+ save EDA charts)
  2. Feature engineering, separate X and y
  3. Train/test split
  4. Train the Random Forest and save it with Joblib
  5. Predict and evaluate (Accuracy, Precision, Recall, F1, Confusion Matrix)
  6. Feature importance chart
  7. Create the one-page PDF report
"""

from src import config
from src.eda import explore_data, plot_eda
from src.model import (evaluate_model, get_feature_importance,
                       plot_confusion_matrix, plot_feature_importance,
                       save_metrics, save_model, split_data, train_model)
from src.preprocessing import (add_new_features, load_data,
                               split_features_target)
from src.report import create_report


def main():
    # ---- Step 1: load + explore ------------------------------------------
    df = load_data()
    dataset_info = explore_data(df)
    plot_eda(df)

    # ---- Step 2: preprocessing preparation -------------------------------
    print("\n" + "=" * 60)
    print("STEP 2: PREPROCESSING")
    print("=" * 60)
    df = add_new_features(df)
    X, y = split_features_target(df)       # X = features, y = target
    print(f"X (features) shape: {X.shape}   y (target) shape: {y.shape}")
    print("Feature columns:", list(X.columns))
    # Missing values are filled and text is encoded INSIDE the pipeline
    # (see build_preprocessor in src/preprocessing.py).

    # ---- Step 3: train-test split ----------------------------------------
    print("\n" + "=" * 60)
    print("STEP 3: TRAIN-TEST SPLIT")
    print("=" * 60)
    X_train, X_test, y_train, y_test = split_data(X, y)

    # ---- Step 4: train + save model --------------------------------------
    print("\n" + "=" * 60)
    print("STEP 4: MODEL TRAINING")
    print("=" * 60)
    pipeline = train_model(X_train, y_train)
    save_model(pipeline)

    # ---- Step 5: predict + evaluate --------------------------------------
    print("\n" + "=" * 60)
    print("STEP 5: PREDICTION AND EVALUATION")
    print("=" * 60)
    metrics, cm = evaluate_model(pipeline, X_train, y_train, X_test, y_test)
    plot_confusion_matrix(cm)

    # ---- Step 6: feature importance --------------------------------------
    print("\n" + "=" * 60)
    print("STEP 6: FEATURE IMPORTANCE")
    print("=" * 60)
    importance = get_feature_importance(pipeline)
    print(importance.head(10).to_string(index=False))
    plot_feature_importance(importance)

    metrics["dataset"] = dataset_info
    metrics["top_features"] = [
        {"feature": r.Feature, "importance": float(r.Importance)}
        for r in importance.head(10).itertuples()
    ]
    save_metrics(metrics)

    # ---- Step 7: PDF report ----------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 7: PDF REPORT")
    print("=" * 60)
    create_report()

    print("\nALL DONE! Check the 'outputs', 'models' and 'reports' folders.")


if __name__ == "__main__":
    main()
