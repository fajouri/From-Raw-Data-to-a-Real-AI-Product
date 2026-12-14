# Customer Churn Predictor

**Mission:** Predict subscriber churn. Observe class balance and missing numeric TotalCharges.

## Dataset
Download the original CSV from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), extract it and save it at `data/WA_Fn-UseC_-Telco-Customer-Churn.csv`. Datasets are not included in this repository.

## Run (from repository root)

```bash
pip install -r requirements.txt
python examples/03_customer_churn/train.py --data "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
```

For a quick experiment on large datasets, optionally add `--max-rows 3000`. Use the full dataset for final conclusions.

## What happens?

1. Load and validate the expected columns; remove duplicates and rows with missing labels.
2. Explore missing values, target distribution and one input distribution (three PNG charts).
3. Make an 80/20 split; keep the test set untouched during model selection.
4. Impute/encode/scale features within the pipeline (TF-IDF for SMS messages).
5. Compare Logistic Regression / Random Forest with five-fold cross-validation.
6. Fit the best algorithm, evaluate on unseen test data, and save `model.joblib`.
7. Reload the model and predict five held-out observations.

Find `cleaned_data.csv`, PNG charts, `metrics.json`, and `model.joblib` under `outputs/03_customer_churn/`.

## Make it your own

Explain the algorithm choices, investigate unusual records, add a visualization, try a third model, and describe at least two limitations. Optionally run `streamlit run app.py` to try the saved model in a browser.

These examples do not replace your own assessment analysis. [Back to project home](../../README.md).
