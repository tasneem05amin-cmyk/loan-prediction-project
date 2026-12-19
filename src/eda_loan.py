from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
cleaned_path = BASE_DIR / "data" / "cleaned" / "train_cleaned.csv"
report_dir = BASE_DIR / "report"
report_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(cleaned_path)

print("Shape:", df.shape)
print("\nLoan_Status counts:")
print(df["Loan_Status"].value_counts())

print("\nApproval rate by Credit_History:")
print(pd.crosstab(df["Credit_History"], df["Loan_Status"], normalize="index").round(3))

print("\nApproval rate by Property_Area:")
print(pd.crosstab(df["Property_Area"], df["Loan_Status"], normalize="index").round(3))

print("\nNumeric summary:")
print(df[["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term"]].describe().round(1))

# رسم 1: توزيع Loan_Status
plt.figure(figsize=(6, 4))
df["Loan_Status"].value_counts().plot(kind="bar")
plt.title("Loan Status Distribution")
plt.xlabel("Loan_Status")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig(report_dir / "loan_status_dist.png", dpi=150)
plt.close()

# رسم 2: نسبة الموافقة حسب Credit_History
plt.figure(figsize=(6, 4))
ct = pd.crosstab(df["Credit_History"], df["Loan_Status"], normalize="index")
ct.plot(kind="bar", stacked=True)
plt.title("Approval Rate by Credit History")
plt.xlabel("Credit_History")
plt.ylabel("Proportion")
plt.tight_layout()
plt.savefig(report_dir / "approval_by_credit.png", dpi=150)
plt.close()

print("\nSaved charts to:", report_dir)
