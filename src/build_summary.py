from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
cleaned_path = BASE_DIR / "data" / "cleaned" / "train_cleaned.csv"
comparison_path = BASE_DIR / "report" / "model_comparison.csv"
report_md = BASE_DIR / "report" / "project_summary.md"
slides_md = BASE_DIR / "presentation" / "slides_outline.md"

slides_md.parent.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(cleaned_path)
comp = pd.read_csv(comparison_path)

total_rows, total_cols = df.shape
approved = int((df["Loan_Status"] == "Y").sum())
rejected = int((df["Loan_Status"] == "N").sum())
best_row = comp.sort_values(by="Accuracy", ascending=False).iloc[0]

# تحويل الجدول لـ Markdown من غير الحاجة لمكتبة tabulate
def df_to_markdown(dataframe):
    headers = "| " + " | ".join(dataframe.columns) + " |"
    separator = "| " + " | ".join(["---"] * len(dataframe.columns)) + " |"
    rows = [
        "| " + " | ".join(str(v) for v in row) + " |"
        for row in dataframe.itertuples(index=False, name=None)
    ]
    return "\n".join([headers, separator] + rows)

table_md = df_to_markdown(comp)

summary_text = f"""# Loan Prediction Project Summary

- **Dataset Shape:** {total_rows} rows, {total_cols} columns (0 missing values after cleaning)
- **Target Distribution:** Approved (Y) = {approved}, Rejected (N) = {rejected}
- **Best Overall Model:** {best_row['Model']} (Accuracy = {best_row['Accuracy']}, F1_Y = {best_row['F1_Y (Approved)']})

## Model Comparison (with Confusion Matrix Counts)
{table_md}

## Generated Visuals
- `report/loan_status_dist.png` — Distribution of `Loan_Status`
- `report/approval_by_credit.png` — Approval rate by `Credit_History`
- `report/confusion_matrix_logisticregression.png` — Confusion Matrix for Logistic Regression
- `report/confusion_matrix_randomforest.png` — Confusion Matrix for Random Forest

## Key Findings
- `Credit_History` is the strongest driver of loan approval.
- `Semiurban` applicants show the highest approval rate compared to `Urban` and `Rural`.
- `LogisticRegression` achieves the highest overall accuracy (**{best_row['Accuracy']}**) and approval F1-score, while `RandomForest` slightly improves rejection recall (`Recall_N`) at the cost of more false rejections.
"""

slides_text = f"""# Loan Prediction Presentation Outline

1. **Title & Objective:** Predicting loan approval using a reproducible Python pipeline.
2. **Data & Cleaning:** {total_rows} records, mode/median imputation, 0 missing values (`data/cleaned/train_cleaned.csv`).
3. **EDA Highlights:** Class balance ({approved} Y / {rejected} N), `loan_status_dist.png`, `approval_by_credit.png`.
4. **Modeling Pipeline:** Stratified 80/20 split, `ColumnTransformer`, `LogisticRegression` vs `RandomForest`.
5. **Results & Confusion Matrix:** Winner by accuracy is `{best_row['Model']}` ({best_row['Accuracy']}); show `confusion_matrix_logisticregression.png` & `confusion_matrix_randomforest.png`.
6. **Conclusion & Next Steps:** Cross-validation, threshold tuning, and final deployment considerations.
"""

report_md.write_text(summary_text, encoding="utf-8")
slides_md.write_text(slides_text, encoding="utf-8")

print("Generated:", report_md)
print("Generated:", slides_md)
