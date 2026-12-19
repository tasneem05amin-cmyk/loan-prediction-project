from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
raw_path = BASE_DIR / "data" / "raw" / "train_u6lujuX_CVtuZ9i.csv"
cleaned_dir = BASE_DIR / "data" / "cleaned"
cleaned_dir.mkdir(parents=True, exist_ok=True)
cleaned_path = cleaned_dir / "train_cleaned.csv"

df = pd.read_csv(raw_path)

# توحيد أسماء الأعمدة وإزالة المسافات الزائدة
df.columns = [c.strip() for c in df.columns]

categorical_cols = ["Gender", "Married", "Dependents", "Self_Employed", "Credit_History"]
for col in categorical_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

numeric_cols = ["LoanAmount", "Loan_Amount_Term"]
for col in numeric_cols:
    df[col] = df[col].fillna(df[col].median())

# إزالة أي تكرارات إن وجدت
df = df.drop_duplicates().reset_index(drop=True)

df.to_csv(cleaned_path, index=False)

print("Cleaned shape:", df.shape)
print("Total missing values after cleaning:", int(df.isna().sum().sum()))
print("Saved cleaned file to:", cleaned_path)
