"""Train a telecom cancellation classifier using two models."""
import argparse
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ml_course import run_project

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Local Telco customer CSV")
    parser.add_argument("--max-rows", type=int)
    args = parser.parse_args()
    run_project(
        csv=args.data, project="03_customer_churn", target="Churn",
        numerical=["tenure", "MonthlyCharges", "TotalCharges"],
        categorical=["Contract", "InternetService", "PaymentMethod"],
        target_map={"No": 0, "Yes": 1},
        models={
            "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
            "Random Forest": RandomForestClassifier(n_estimators=60, max_depth=10, random_state=42),
        },
        task="classification", max_rows=args.max_rows,
    )

if __name__ == "__main__":
    main()
