# Titanic Survival Prediction Using Random Forest Algorithm

AIML Minor Project - a supervised machine learning (classification) project that predicts
whether a passenger survived the Titanic disaster.

## Dataset (real, from Kaggle)

- **Name:** Titanic - Machine Learning from Disaster
- **Source:** https://www.kaggle.com/c/titanic/data
- **File used:** `train.csv` (891 rows, 12 columns - satisfies the 500+ rows rule)
- The dataset is **not** included in this zip. Download `train.csv` from the link above
  (free Kaggle account needed) and place it in the `data/` folder.

## Folder structure

```
titanic_rf_project/
|-- main.py              <- run this file (does everything)
|-- predict.py           <- optional: predict one passenger with the saved model
|-- requirements.txt     <- list of libraries to install
|-- README.md            <- this file
|-- data/
|   `-- train.csv        <- YOU place the Kaggle file here
|-- src/
|   |-- __init__.py      <- makes 'src' a Python package (leave empty)
|   |-- config.py        <- settings: paths, student name, random seed
|   |-- preprocessing.py <- load data, new features, X/y split, cleaning pipeline
|   |-- eda.py           <- data exploration + analysis charts
|   |-- model.py         <- train, predict, evaluate, feature importance, save model
|   `-- report.py        <- builds the one-page PDF report
|-- models/              <- saved model (titanic_rf_model.joblib) appears here
|-- outputs/
|   |-- figures/         <- all charts (PNG) appear here
|   `-- metrics.json     <- real results from your run
`-- reports/             <- Titanic_Project_Report.pdf appears here
```

## What each file does

| File | Purpose |
|------|---------|
| `main.py` | Runs the full project from start to finish |
| `predict.py` | Loads the saved Joblib model and predicts for one passenger |
| `src/config.py` | All settings in one place (edit your name/roll number here) |
| `src/preprocessing.py` | Loading, feature engineering, missing values, encoding, scaling |
| `src/eda.py` | Dataset summary in terminal + 6 analysis charts |
| `src/model.py` | Random Forest training, evaluation, confusion matrix, feature importance, Joblib saving |
| `src/report.py` | Creates the 1-page PDF from the real results |
| `requirements.txt` | Libraries needed |

## How to run (Windows, VS Code terminal)

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

If PowerShell blocks activation, run once:
`Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`

## Before generating your final report

Open `src/config.py` and replace `STUDENT_NAME`, `ROLL_NUMBER` and `COLLEGE_NAME`,
then run `python main.py` again.

## Methodology

1. **Exploration:** shape, data types, missing values, statistics, 6 charts.
2. **Feature engineering:** Title (from Name), FamilySize, IsAlone, HasCabin.
3. **Missing values:** median for numeric columns, most frequent value for categorical columns.
4. **Encoding:** One-Hot Encoding for Sex, Embarked, Title. Numeric columns are scaled.
5. **X / y separation:** y = `Survived`, X = remaining useful columns.
6. **Train-test split:** 80% / 20%, stratified, `random_state=42`.
7. **Model:** `RandomForestClassifier` (300 trees, max_depth 8) inside a scikit-learn Pipeline.
8. **Evaluation:** Accuracy, Precision, Recall, F1-score, Confusion Matrix, 5-fold cross-validation.
9. **Feature importance:** bar chart of the top 10 features.
10. **Saved model:** `models/titanic_rf_model.joblib` (Joblib).

## Results

Results are **not hard-coded**. They are printed in the terminal, saved to
`outputs/metrics.json`, and automatically inserted into the PDF report every time you run
`python main.py`. Always quote the numbers from your own run.

## Output files

- `outputs/figures/01...06` - dataset analysis charts
- `outputs/figures/07_confusion_matrix.png`
- `outputs/figures/08_feature_importance.png`
- `models/titanic_rf_model.joblib`
- `reports/Titanic_Project_Report.pdf`

## Common errors

| Error | Fix |
|-------|-----|
| `Dataset file not found` | Put `train.csv` inside the `data` folder |
| `'python' is not recognized` | Reinstall Python from python.org and tick "Add Python to PATH" |
| `ModuleNotFoundError` | Activate the venv, then `pip install -r requirements.txt` |
| Activation blocked in PowerShell | See the `Set-ExecutionPolicy` command above |
| `PermissionError` on the PDF | Close the PDF if it is open, then run again |

## Technologies

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Joblib, ReportLab.
