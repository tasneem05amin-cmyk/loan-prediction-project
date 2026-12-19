# Loan Prediction Project Summary

- **Dataset Shape:** 614 rows, 13 columns (0 missing values after cleaning)
- **Target Distribution:** Approved (Y) = 422, Rejected (N) = 192
- **Best Overall Model:** LogisticRegression (Accuracy = 0.8618, F1_Y = 0.9081)

## Model Comparison (with Confusion Matrix Counts)
| Model | Accuracy | Recall_N (Rejected) | F1_Y (Approved) | TN | FP | FN | TP |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LogisticRegression | 0.8618 | 0.5789 | 0.9081 | 22 | 16 | 1 | 84 |
| RandomForest | 0.7967 | 0.6316 | 0.8555 | 24 | 14 | 11 | 74 |

## Generated Visuals
- `report/loan_status_dist.png` — Distribution of `Loan_Status`
- `report/approval_by_credit.png` — Approval rate by `Credit_History`
- `report/confusion_matrix_logisticregression.png` — Confusion Matrix for Logistic Regression
- `report/confusion_matrix_randomforest.png` — Confusion Matrix for Random Forest

## Key Findings
- `Credit_History` is the strongest driver of loan approval.
- `Semiurban` applicants show the highest approval rate compared to `Urban` and `Rural`.
- `LogisticRegression` achieves the highest overall accuracy (**0.8618**) and approval F1-score, while `RandomForest` slightly improves rejection recall (`Recall_N`) at the cost of more false rejections.
