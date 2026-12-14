# Car Price Estimator

**Mission:** Estimate car selling prices. Investigate mileage and vehicle age. Prices are in Indian rupees (INR).

## Dataset
Download the original CSV from [Kaggle](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho), extract it and save it at `data/Car details v3.csv`. Datasets are not included in this repository.

## Run (from repository root)

```bash
pip install -r requirements.txt
python examples/02_car_prices/train.py --data "data/Car details v3.csv"
```

For a quick experiment on large datasets, optionally add `--max-rows 3000`. Use the full dataset for final conclusions.

## What happens?

1. Load and validate the expected columns; remove duplicates and rows with missing labels.
2. Explore missing values, target distribution and one input distribution (three PNG charts).
3. Make an 80/20 split; keep the test set untouched during model selection.
4. Impute/encode/scale features within the pipeline (TF-IDF for SMS messages).
5. Compare Linear Regression / Ridge with five-fold cross-validation.
6. Fit the best algorithm, evaluate on unseen test data, and save `model.joblib`.
7. Reload the model and predict five held-out observations.

Find `cleaned_data.csv`, PNG charts, `metrics.json`, and `model.joblib` under `outputs/02_car_prices/`.

## Make it your own

Explain the algorithm choices, investigate unusual records, add a visualization, try a third model, and describe at least two limitations. Optionally run `streamlit run app.py` to try the saved model in a browser.

These examples do not replace your own assessment analysis. [Back to project home](../../README.md).
