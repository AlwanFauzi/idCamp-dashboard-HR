import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.inspection import permutation_importance


BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "model"

for p in [RAW_DIR, PROCESSED_DIR, MODEL_DIR]:
    p.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(RAW_DIR / "employee_data.csv")

labeled = df.dropna(subset=["Attrition"]).copy()
labeled["Attrition"] = labeled["Attrition"].astype(int)

constant_cols = [c for c in labeled.columns if c != "Attrition" and labeled[c].nunique(dropna=False) <= 1]
drop_candidates = ["EmployeeId"] + constant_cols

X = labeled.drop(columns=["Attrition"] + drop_candidates, errors="ignore")
y = labeled["Attrition"]

num_cols = X.select_dtypes(include=["number"]).columns.tolist()
cat_cols = X.select_dtypes(exclude=["number"]).columns.tolist()

preprocess = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), num_cols),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", drop="first"))
    ]), cat_cols)
])

model = Pipeline([
    ("prep", preprocess),
    ("clf", LogisticRegression(max_iter=2000))
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

model.fit(X_train, y_train)
proba = model.predict_proba(X_test)[:, 1]
pred = (proba >= 0.5).astype(int)

metrics = pd.DataFrame([{
    "accuracy": accuracy_score(y_test, pred),
    "precision": precision_score(y_test, pred),
    "recall": recall_score(y_test, pred),
    "f1_score": f1_score(y_test, pred),
    "roc_auc": roc_auc_score(y_test, proba),
    "labeled_rows": len(labeled),
    "unlabeled_rows": int(df["Attrition"].isna().sum()),
    "overall_rows": len(df),
    "attrition_rate": float(y.mean())
}])

perm = permutation_importance(
    model, X_test, y_test, n_repeats=12, random_state=42, scoring="roc_auc"
)

perm_df = pd.DataFrame({
    "feature": X.columns,
    "importance_mean": perm.importances_mean,
    "importance_std": perm.importances_std
}).sort_values("importance_mean", ascending=False)

dashboard_df = labeled.copy()
dashboard_df["AttritionLabel"] = dashboard_df["Attrition"].map({0: "No", 1: "Yes"})
dashboard_df["AgeGroup"] = pd.cut(
    dashboard_df["Age"],
    bins=[17, 25, 35, 45, 60],
    labels=["18-25", "26-35", "36-45", "46-60"]
)
dashboard_df["IncomeQuartile"] = pd.qcut(
    dashboard_df["MonthlyIncome"],
    4,
    labels=["Q1 Lowest", "Q2", "Q3", "Q4 Highest"]
)
dashboard_df["TenureGroup"] = pd.cut(
    dashboard_df["YearsAtCompany"],
    bins=[-1, 2, 5, 10, 40],
    labels=["0-2", "3-5", "6-10", ">10"]
)

labeled.to_csv(PROCESSED_DIR / "employee_attrition_labeled.csv", index=False)
dashboard_df.to_csv(PROCESSED_DIR / "employee_attrition_dashboard.csv", index=False)
metrics.to_csv(PROCESSED_DIR / "model_metrics.csv", index=False)
perm_df.to_csv(PROCESSED_DIR / "feature_importance_permutation.csv", index=False)

unlabeled = df[df["Attrition"].isna()].copy()
if len(unlabeled) > 0:
    X_unlabeled = unlabeled.drop(columns=[c for c in ["Attrition"] + drop_candidates if c in unlabeled.columns], errors="ignore")
    risk_score = model.predict_proba(X_unlabeled)[:, 1]
    unlabeled["attrition_risk_score"] = risk_score
    unlabeled["attrition_prediction"] = (risk_score >= 0.5).astype(int)
    unlabeled["risk_band"] = pd.cut(
        unlabeled["attrition_risk_score"],
        bins=[-0.01, 0.25, 0.5, 0.75, 1.0],
        labels=["Low", "Medium", "High", "Very High"]
    )
    risk_output = unlabeled[[
        "EmployeeId", "Age", "Department", "JobRole", "MaritalStatus", "OverTime",
        "MonthlyIncome", "TotalWorkingYears", "YearsAtCompany", "YearsInCurrentRole",
        "EnvironmentSatisfaction", "JobSatisfaction", "WorkLifeBalance",
        "attrition_risk_score", "attrition_prediction", "risk_band"
    ]].sort_values("attrition_risk_score", ascending=False)
    risk_output.to_csv(PROCESSED_DIR / "current_employee_risk.csv", index=False)

joblib.dump(model, MODEL_DIR / "attrition_model.joblib")

print("Rebuild selesai.")
print("Output disimpan ke:")
for path in sorted(PROCESSED_DIR.glob("*")):
    print("-", path.relative_to(BASE_DIR))
print("-", (MODEL_DIR / "attrition_model.joblib").relative_to(BASE_DIR))
