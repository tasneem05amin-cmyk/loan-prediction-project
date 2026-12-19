# Loan Prediction Project

An end-to-end, reproducible machine learning pipeline to predict loan approval (`Loan_Status`) using Python and scikit-learn.

## Project Structure
- `data/raw/` — Original dataset (`train_u6lujuX_CVtuZ9i.csv`)
- `data/cleaned/` — Cleaned dataset (`train_cleaned.csv`)
- `src/` — Modular Python scripts (`clean_loan.py`, `eda_loan.py`, `train_model.py`, `build_summary.py`)
- `report/` — Visuals, model comparison table (`model_comparison.csv`), and summary (`project_summary.md`)
- `presentation/` — Presentation slide outline (`slides_outline.md`)

## How to Run
```bash
source .venv/bin/activate
python3 src/clean_loan.py
python3 src/eda_loan.py
python3 src/train_model.py
python3 src/build_summary.py

## Notebook
- `notebooks/loan_prediction.ipynb` — Executed end-to-end with `nbconvert` (data quality table, `ColumnTransformer` pipeline, `StratifiedKFold`, and baseline comparison).

## Model Results (Test Set, n = 123)
| Model | CV Acc (Mean) | Test Acc | F1 (Y) | F1 (N) |
| --- | --- | --- | --- | --- |
| KNN (baseline, k=5) | 0.7698 | 0.8699 | 0.9130 | 0.7419 |
| LogisticRegression (balanced) | 0.7290 | 0.8293 | 0.8772 | 0.7200 |
| RandomForest (balanced) | 0.7392 | 0.7967 | 0.8555 | 0.6575 |

Confusion Matrix (`LogisticRegression balanced`): `[[27, 11], [10, 75]]` (N recall: 0.71, Y recall: 0.88).

