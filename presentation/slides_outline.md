# Loan Prediction Presentation Outline

1. **Title & Objective:** Predicting loan approval using a reproducible Python pipeline.
2. **Data & Cleaning:** 614 records, mode/median imputation, 0 missing values (`data/cleaned/train_cleaned.csv`).
3. **EDA Highlights:** Class balance (422 Y / 192 N), `loan_status_dist.png`, `approval_by_credit.png`.
4. **Modeling Pipeline:** Stratified 80/20 split, `ColumnTransformer`, `LogisticRegression` vs `RandomForest`.
5. **Results & Confusion Matrix:** Winner by accuracy is `LogisticRegression` (0.8618); show `confusion_matrix_logisticregression.png` & `confusion_matrix_randomforest.png`.
6. **Conclusion & Next Steps:** Cross-validation, threshold tuning, and final deployment considerations.
