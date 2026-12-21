"""
eda.py
------
EDA = Exploratory Data Analysis.
Prints a summary of the dataset in the terminal and saves charts (PNG images)
into outputs/figures/.
"""

import matplotlib
matplotlib.use("Agg")  # saves charts to files without opening pop-up windows
import matplotlib.pyplot as plt
import seaborn as sns

from src import config

sns.set_theme(style="whitegrid")
PALETTE = {0: "#d95f02", 1: "#1b9e77"}  # 0 = did not survive, 1 = survived


def _save(fig_name):
    """Helper: save the current chart and close it."""
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES_DIR / fig_name
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"   saved: {path.name}")


def explore_data(df):
    """Print dataset information and return a small dictionary of facts."""
    print("\n" + "=" * 60)
    print("STEP 1: DATA EXPLORATION")
    print("=" * 60)
    print(f"Rows: {df.shape[0]}   Columns: {df.shape[1]}\n")
    print("First 5 rows:")
    print(df.head().to_string())

    print("\nColumn data types:")
    print(df.dtypes.to_string())

    print("\nMissing values per column:")
    missing = df.isnull().sum()
    print(missing[missing > 0].to_string())

    print("\nStatistical summary of numeric columns:")
    print(df.describe().round(2).to_string())

    survival_rate = df[config.TARGET_COLUMN].mean() * 100
    print(f"\nOverall survival rate: {survival_rate:.1f}%")

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing": {k: int(v) for k, v in missing[missing > 0].items()},
        "survival_rate": round(float(survival_rate), 2),
    }


def plot_eda(df):
    """Create and save the dataset analysis charts."""
    print("\nSaving EDA charts...")

    # 1. Survived vs not survived
    plt.figure(figsize=(5, 4))
    ax = sns.countplot(data=df, x="Survived", hue="Survived",
                       palette=PALETTE, legend=False)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Did not survive", "Survived"])
    for container in ax.containers:
        ax.bar_label(container)
    plt.title("Passengers: Survived vs Not Survived")
    plt.ylabel("Number of passengers")
    _save("01_survival_count.png")

    # 2. Survival by gender
    plt.figure(figsize=(5, 4))
    ax = sns.barplot(data=df, x="Sex", y="Survived", hue="Sex",
                     palette=["#7570b3", "#e7298a"], errorbar=None, legend=False)
    ax.set_ylabel("Survival rate")
    plt.title("Survival Rate by Gender")
    plt.ylim(0, 1)
    _save("02_survival_by_sex.png")

    # 3. Survival by passenger class
    plt.figure(figsize=(5, 4))
    sns.barplot(data=df, x="Pclass", y="Survived", hue="Pclass",
                palette="Blues_d", errorbar=None, legend=False)
    plt.ylabel("Survival rate")
    plt.xlabel("Passenger class (1 = highest)")
    plt.title("Survival Rate by Passenger Class")
    plt.ylim(0, 1)
    _save("03_survival_by_class.png")

    # 4. Age distribution
    plt.figure(figsize=(6, 4))
    sns.histplot(data=df, x="Age", hue="Survived", bins=30, kde=True,
                 palette=PALETTE, multiple="layer")
    plt.title("Age Distribution by Survival")
    _save("04_age_distribution.png")

    # 5. Missing values
    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    plt.figure(figsize=(6, 4))
    sns.barplot(x=missing.index, y=missing.values, color="#66a61e")
    plt.title("Missing Values per Column")
    plt.ylabel("Number of missing values")
    _save("05_missing_values.png")

    # 6. Correlation heatmap (numeric columns only)
    numeric_df = df.select_dtypes(include="number").drop(columns=["PassengerId"])
    plt.figure(figsize=(7, 5.5))
    sns.heatmap(numeric_df.corr(), annot=True, fmt=".2f", cmap="coolwarm",
                center=0, square=True)
    plt.title("Correlation Heatmap (numeric columns)")
    _save("06_correlation_heatmap.png")
