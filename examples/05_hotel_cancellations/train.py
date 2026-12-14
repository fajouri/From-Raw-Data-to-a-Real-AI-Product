"""Predict hotel booking cancellation without leaking reservation outcomes."""
import argparse
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ml_course import run_project

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Local hotel_bookings.csv")
    parser.add_argument("--max-rows", type=int)
    args = parser.parse_args()
    # Do NOT include reservation_status or reservation_status_date:
    # these record information after a cancellation/no cancellation outcome.
    run_project(
        csv=args.data, project="05_hotel_cancellations", target="is_canceled",
        numerical=["lead_time", "adults", "children",
                   "stays_in_week_nights", "stays_in_weekend_nights"],
        categorical=["hotel", "deposit_type", "customer_type"],
        models={
            "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
            "Random Forest": RandomForestClassifier(n_estimators=60, max_depth=10, random_state=42),
        },
        task="classification", max_rows=args.max_rows,
    )

if __name__ == "__main__":
    main()
