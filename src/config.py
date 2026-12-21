"""
config.py
---------
Central place for all settings (file paths, random seed, student details).
If you want to change something (for example the test size), change it HERE.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Student details (shown in the PDF report). EDIT THESE THREE LINES.
# ---------------------------------------------------------------------------
STUDENT_NAME = "Sammiti Hemachandra"
ROLL_NUMBER = "20079"
COLLEGE_NAME = "srm university"

# ---------------------------------------------------------------------------
# Project paths (pathlib works on Windows, Mac and Linux)
# ---------------------------------------------------------------------------
# BASE_DIR = the main project folder (the one that contains main.py)
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "train.csv"          # Kaggle dataset file
MODEL_PATH = BASE_DIR / "models" / "titanic_rf_model.joblib"
FIGURES_DIR = BASE_DIR / "outputs" / "figures"
METRICS_PATH = BASE_DIR / "outputs" / "metrics.json"
REPORT_PATH = BASE_DIR / "reports" / "Titanic_Project_Report.pdf"

# ---------------------------------------------------------------------------
# Dataset information (for README and report)
# ---------------------------------------------------------------------------
DATASET_NAME = "Titanic - Machine Learning from Disaster (Kaggle)"
DATASET_URL = "https://www.kaggle.com/c/titanic/data"
MIN_ROWS_REQUIRED = 500   # college guideline: at least 500 rows

# ---------------------------------------------------------------------------
# Machine learning settings
# ---------------------------------------------------------------------------
TARGET_COLUMN = "Survived"   # 1 = survived, 0 = did not survive
TEST_SIZE = 0.20             # 20% of data is kept aside for testing
RANDOM_STATE = 42            # makes results repeatable every time you run

# Random Forest settings
N_ESTIMATORS = 300           # number of decision trees in the forest
MAX_DEPTH = 8                # limits tree depth to reduce over-fitting
MIN_SAMPLES_LEAF = 2
