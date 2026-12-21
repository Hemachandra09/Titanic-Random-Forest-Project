"""
preprocessing.py
----------------
Everything related to loading and cleaning the data:
  1. load_data()            -> reads the CSV file
  2. add_new_features()     -> creates helpful new columns (Title, FamilySize...)
  3. split_features_target()-> separates X (inputs) and y (answer)
  4. build_preprocessor()   -> pipeline that fills missing values + encodes text
"""

import sys

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config


def load_data():
    """Read the Kaggle Titanic CSV file into a pandas DataFrame."""
    if not config.DATA_PATH.exists():
        print("\nERROR: Dataset file not found!")
        print(f"Expected location: {config.DATA_PATH}")
        print("Download 'train.csv' from Kaggle and place it inside the 'data' folder.")
        print(f"Dataset page: {config.DATASET_URL}\n")
        sys.exit(1)

    df = pd.read_csv(config.DATA_PATH)

    # College guideline: dataset must have at least 500 rows
    if len(df) < config.MIN_ROWS_REQUIRED:
        print(f"ERROR: Dataset has only {len(df)} rows. Need at least {config.MIN_ROWS_REQUIRED}.")
        print("Please make sure you downloaded 'train.csv' (not test.csv).")
        sys.exit(1)

    return df


def add_new_features(df):
    """
    Create extra useful columns from existing ones (called feature engineering).
    We work on a copy so the original data is never changed.
    """
    df = df.copy()

    # Title (Mr, Mrs, Miss, Master...) is hidden inside the Name column.
    df["Title"] = df["Name"].str.extract(r" ([A-Za-z]+)\.", expand=False)
    # Group rare titles together so the model is not confused by tiny groups
    df["Title"] = df["Title"].replace(
        {"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"}
    )
    common_titles = ["Mr", "Mrs", "Miss", "Master"]
    df["Title"] = df["Title"].where(df["Title"].isin(common_titles), "Rare")

    # Family size = siblings/spouses + parents/children + the passenger
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

    # Travelling alone? (1 = yes, 0 = no)
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

    # Cabin has many missing values, so we only keep "was a cabin recorded?"
    df["HasCabin"] = df["Cabin"].notna().astype(int)

    return df


def split_features_target(df):
    """
    Separate the data into:
      X = input columns (features) used to make the prediction
      y = the answer we want to predict (Survived)
    Columns that do not help prediction are dropped.
    """
    columns_to_drop = [
        config.TARGET_COLUMN,
        "PassengerId",  # just a row number
        "Name",         # replaced by Title
        "Ticket",       # random ticket codes
        "Cabin",        # replaced by HasCabin
    ]
    X = df.drop(columns=columns_to_drop)
    y = df[config.TARGET_COLUMN]
    return X, y


def build_preprocessor():
    """
    Build the preprocessing pipeline.

    Numeric columns     : fill missing values with the MEDIAN, then scale.
    Categorical columns : fill missing values with the MOST FREQUENT value,
                          then convert text to numbers using One-Hot Encoding.

    (Random Forest does not strictly need scaling, but it is a standard good
    practice and keeps the pipeline reusable with other algorithms.)
    """
    numeric_features = ["Pclass", "Age", "SibSp", "Parch", "Fare",
                        "FamilySize", "IsAlone", "HasCabin"]
    categorical_features = ["Sex", "Embarked", "Title"]

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features),
    ])
    return preprocessor
