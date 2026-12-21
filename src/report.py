"""
report.py
---------
Creates the one-page PDF project report.
IMPORTANT: every number in the report is read from outputs/metrics.json,
which was written by the real model run. Nothing is typed in by hand.
"""

import json
from datetime import date

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (Image, Paragraph, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

from src import config

NAVY = colors.HexColor("#1f3a5f")


def _styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("t", parent=base["Title"], fontSize=15,
                                leading=18, textColor=NAVY, spaceAfter=2),
        "sub": ParagraphStyle("s", parent=base["Normal"], fontSize=8,
                              alignment=1, textColor=colors.HexColor("#444444")),
        "h": ParagraphStyle("h", parent=base["Heading3"], fontSize=9.5,
                            leading=11, textColor=NAVY, spaceBefore=5,
                            spaceAfter=2),
        "body": ParagraphStyle("b", parent=base["Normal"], fontSize=8,
                               leading=10, alignment=4),
    }


def _pct(x):
    return f"{x * 100:.2f}%"


def create_report():
    """Build the PDF report from the saved metrics and figures."""
    with open(config.METRICS_PATH, encoding="utf-8") as f:
        m = json.load(f)

    st = _styles()
    config.REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(config.REPORT_PATH), pagesize=A4,
        leftMargin=14 * mm, rightMargin=14 * mm,
        topMargin=11 * mm, bottomMargin=10 * mm,
        title="Titanic Survival Prediction Using Random Forest",
        author=config.STUDENT_NAME,
    )
    story = []

    # ---- Title block ------------------------------------------------------
    story.append(Paragraph("Titanic Survival Prediction Using Random Forest Algorithm",
                           st["title"]))
    story.append(Paragraph(
        f"{config.STUDENT_NAME} | Roll No: {config.ROLL_NUMBER} | "
        f"{config.COLLEGE_NAME} | AIML Minor Project | {date.today():%d %B %Y}",
        st["sub"]))

    # ---- Objective + dataset ---------------------------------------------
    story.append(Paragraph("1. Objective", st["h"]))
    story.append(Paragraph(
        "To build a supervised machine learning classification model that predicts "
        "whether a Titanic passenger survived (1) or did not survive (0), using the "
        "Random Forest algorithm.", st["body"]))

    story.append(Paragraph("2. Dataset", st["h"]))
    missing_txt = ", ".join(f"{k} ({v})" for k, v in m["dataset"]["missing"].items())
    story.append(Paragraph(
        f"<b>Source:</b> Kaggle - {config.DATASET_NAME}, {config.DATASET_URL} "
        f"(file: train.csv). <b>Size:</b> {m['dataset']['rows']} rows x "
        f"{m['dataset']['columns']} columns. <b>Overall survival rate:</b> "
        f"{m['dataset']['survival_rate']}%. <b>Missing values:</b> {missing_txt}.",
        st["body"]))

    # ---- Methodology ------------------------------------------------------
    story.append(Paragraph("3. Methodology", st["h"]))
    story.append(Paragraph(
        "Python, Pandas, NumPy, Matplotlib, Seaborn and Scikit-learn were used. "
        "<b>Preprocessing:</b> new features were created (Title from Name, FamilySize, "
        "IsAlone, HasCabin); useless columns (PassengerId, Name, Ticket, Cabin) were "
        "dropped; missing numeric values were filled with the median and missing "
        "categorical values with the most frequent value; Sex, Embarked and Title were "
        "one-hot encoded; numeric columns were scaled. Features (X) were separated from "
        f"the target (y = Survived) and split {int((1 - config.TEST_SIZE) * 100)}/"
        f"{int(config.TEST_SIZE * 100)} (stratified, random_state={config.RANDOM_STATE}). "
        f"A Random Forest with {config.N_ESTIMATORS} trees (max_depth={config.MAX_DEPTH}) "
        "was trained inside a single Scikit-learn Pipeline and saved with Joblib.",
        st["body"]))

    # ---- Results table ----------------------------------------------------
    story.append(Paragraph(
        f"4. Results (test set of {m['test_rows']} passengers)", st["h"]))
    cm = m["confusion_matrix"]
    data = [
        ["Accuracy", "Precision", "Recall", "F1-score", "5-fold CV accuracy"],
        [_pct(m["accuracy"]), _pct(m["precision"]), _pct(m["recall"]),
         _pct(m["f1_score"]),
         f"{_pct(m['cv_accuracy_mean'])} (+/- {m['cv_accuracy_std'] * 100:.2f})"],
    ]
    table = Table(data, hAlign="CENTER")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    story.append(table)
    story.append(Spacer(1, 2 * mm))
    story.append(Paragraph(
        f"Confusion matrix: True Negatives = {cm['TN']}, False Positives = {cm['FP']}, "
        f"False Negatives = {cm['FN']}, True Positives = {cm['TP']}. "
        f"Training accuracy was {_pct(m['train_accuracy'])}.", st["body"]))

    # ---- Figures ----------------------------------------------------------
    figs = [config.FIGURES_DIR / "07_confusion_matrix.png",
            config.FIGURES_DIR / "08_feature_importance.png"]
    img_h = 58 * mm
    images = []
    for p in figs:
        img = Image(str(p))
        ratio = img.imageWidth / img.imageHeight
        img.drawHeight = img_h
        img.drawWidth = img_h * ratio
        images.append(img)
    fig_table = Table([images], hAlign="CENTER")
    story.append(Spacer(1, 2 * mm))
    story.append(fig_table)
    story.append(Paragraph(
        "Figure 1: Confusion matrix (left) and top feature importances (right).",
        st["sub"]))

    # ---- Feature importance explanation ----------------------------------
    top = m["top_features"][:3]
    story.append(Paragraph("5. Feature Importance", st["h"]))
    story.append(Paragraph(
        "Feature importance shows how much each input helped the forest make correct "
        "splits (higher = more useful). The three most important features were "
        + ", ".join(f"<b>{t['feature']}</b> ({t['importance'] * 100:.1f}%)" for t in top)
        + ".", st["body"]))

    # ---- Conclusion -------------------------------------------------------
    story.append(Paragraph("6. Conclusion", st["h"]))
    story.append(Paragraph(
        f"The Random Forest model reached {_pct(m['accuracy'])} accuracy, "
        f"{_pct(m['precision'])} precision, {_pct(m['recall'])} recall and "
        f"{_pct(m['f1_score'])} F1-score on unseen test data, so it predicts Titanic "
        "survival reasonably well. The most influential factors were "
        + ", ".join(t["feature"] for t in top)
        + (", which is consistent with the historical 'women and children first' "
           "policy and the differences between passenger classes. "
           if any(t["feature"].startswith(("Sex", "Title", "Fare", "Pclass"))
                  for t in top) else ". ")
        + "Limitations: the dataset is small "
        f"({m['dataset']['rows']} rows) and Age/Cabin had many missing values. "
        "Future work: hyper-parameter tuning and comparison with other algorithms.",
        st["body"]))

    doc.build(story)
    print(f"PDF report saved to: {config.REPORT_PATH}")
