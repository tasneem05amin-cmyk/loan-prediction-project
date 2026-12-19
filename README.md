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
