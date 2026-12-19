from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
cleaned_path = BASE_DIR / "data" / "cleaned" / "train_cleaned.csv"
report_dir = BASE_DIR / "report"
report_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(cleaned_path)

target_col = "Loan_Status"
drop_cols = ["Loan_ID", target_col]

X = df.drop(columns=[c for c in drop_cols if c in df.columns])
y = (df[target_col] == "Y").astype(int)

numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

models = {
    "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
    "RandomForest": RandomForestClassifier(
        n_estimators=200, random_state=42, class_weight="balanced"
    ),
}

results = []

for name, clf in models.items():
    pipe = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", clf),
    ])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    acc = accuracy_score(y_test, y_pred)
    recall_n = recall_score(y_test, y_pred, pos_label=0)
    f1_y = f1_score(y_test, y_pred, pos_label=1)

    results.append({
        "Model": name,
        "Accuracy": round(acc, 4),
        "Recall_N (Rejected)": round(recall_n, 4),
        "F1_Y (Approved)": round(f1_y, 4),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    })

    # حفظ صورة الـ Confusion Matrix
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["N (0)", "Y (1)"])
    disp.plot(cmap="Blues")
    plt.title(f"Confusion Matrix - {name}")
    plt.tight_layout()
    plt.savefig(report_dir / f"confusion_matrix_{name.lower()}.png", dpi=150)
    plt.close()

    print(f"\n=== {name} ===")
    print("Accuracy:", round(acc, 4))
    print("Confusion Matrix:\n", cm)
    print(classification_report(y_test, y_pred, target_names=["N (0)", "Y (1)"]))

comparison_df = pd.DataFrame(results)
comparison_path = report_dir / "model_comparison.csv"
comparison_df.to_csv(comparison_path, index=False)

print("\n=== Model Comparison Summary ===")
print(comparison_df.to_string(index=False))
print("\nSaved comparison table and Confusion Matrix images to:", report_dir)


