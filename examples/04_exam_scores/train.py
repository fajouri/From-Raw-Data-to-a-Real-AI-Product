"""Predict exam scores from educational factors (educational use only)."""
import argparse
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ml_course import run_project

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Local StudentPerformanceFactors.csv")
    parser.add_argument("--max-rows", type=int)
    args = parser.parse_args()
    run_project(
        csv=args.data, project="04_exam_scores", target="Exam_Score",
        numerical=["Hours_Studied", "Attendance", "Sleep_Hours", "Previous_Scores"],
        categorical=["Motivation_Level", "Internet_Access"],
        models={
            "Linear Regression": LinearRegression(),
            "Random Forest": RandomForestRegressor(n_estimators=60, max_depth=10, random_state=42),
        },
        task="regression", max_rows=args.max_rows,
    )

if __name__ == "__main__":
    main()
