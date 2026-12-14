"""Train a used-car selling-price predictor with two regression models."""
import argparse
from sklearn.linear_model import LinearRegression, Ridge
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ml_course import run_project

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Local Car details v3.csv")
    parser.add_argument("--max-rows", type=int)
    args = parser.parse_args()
    run_project(
        csv=args.data, project="02_car_prices", target="selling_price",
        numerical=["year", "km_driven"],
        categorical=["fuel", "seller_type", "transmission", "owner"],
        models={"Linear Regression": LinearRegression(), "Ridge": Ridge(alpha=10.0)},
        task="regression", max_rows=args.max_rows,
    )

if __name__ == "__main__":
    main()
