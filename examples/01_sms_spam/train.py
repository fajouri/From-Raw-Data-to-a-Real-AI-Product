"""Train an SMS spam detector with TF-IDF and two classifiers."""
import argparse
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ml_course import run_project

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Local spam.csv from Kaggle")
    parser.add_argument("--max-rows", type=int)
    args = parser.parse_args()
    run_project(
        csv=args.data, project="01_sms_spam",
        target="label", numerical=[], categorical=[], text_column="text",
        renames={"v1": "label", "v2": "text"},
        target_map={"ham": 0, "spam": 1},
        models={
            "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
            "Multinomial Naive Bayes": MultinomialNB(),
        },
        task="classification", max_rows=args.max_rows,
    )

if __name__ == "__main__":
    main()
