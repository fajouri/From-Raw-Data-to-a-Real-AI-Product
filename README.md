# From Raw Data to a Real AI Product 🚀

**Five simple machine learning projects for students** — from raw Kaggle datasets to trained, evaluated, reusable AI models.

Created by [Yamil Emmanuel Fajouri](https://github.com/fajouri). If you enjoy these examples, ⭐ star the repository, share it with classmates, and contribute improvements.

> These are learning templates, not full solutions to the assessment. Understand the code, extend it, and present **your own** experiments and conclusions.

## Choose a project

| Project | Task | Baseline models | Dataset |
| --- | --- | --- | --- |
| [01 · SMS Spam Detector](examples/01_sms_spam/README.md) | Text classification | Logistic Regression, Naive Bayes | [Kaggle SMS Spam](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) |
| [02 · Used Car Price](examples/02_car_prices/README.md) | Regression | Linear Regression, Ridge | [Kaggle CarDekho](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho) |
| [03 · Customer Churn](examples/03_customer_churn/README.md) | Classification | Logistic Regression, Random Forest | [Kaggle Telco Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) |
| [04 · Exam Scores](examples/04_exam_scores/README.md) | Regression | Linear Regression, Random Forest | [Kaggle Student Performance](https://www.kaggle.com/datasets/lainguyn123/student-performance-factors) |
| [05 · Hotel Cancellations](examples/05_hotel_cancellations/README.md) | Classification | Logistic Regression, Random Forest | [Kaggle Hotel Booking](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) |

## Quick start (Python 3.10+)

1. Clone and set up Python:

```bash
git clone https://github.com/fajouri/From-Raw-Data-to-a-Real-AI-Product.git
cd From-Raw-Data-to-a-Real-AI-Product
python -m venv .venv
# Activate it: Windows PowerShell .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

2. Download **one** dataset from its Kaggle page, extract the CSV, and place it in a local `data/` folder. Data is intentionally not stored in Git.
3. Run its training script from the **repository root**. For example:

```bash
python examples/01_sms_spam/train.py --data data/spam.csv
```

4. Inspect the corresponding `outputs/01_sms_spam/` directory: cleaned CSV, 3 exploratory plots, `metrics.json`, and the saved `model.joblib`.
5. Optional: open a simple prediction form in your browser:

```bash
streamlit run app.py
```

For faster experimentation with large datasets, append `--max-rows 3000` (omit it for your final study). This chooses a reproducible random subset; there must still be enough data for five-fold CV.

## The learning path

1. **Understand & validate** — inspect dataset structure, target, missing values and duplicates.
2. **Clean & explore** — remove exact duplicates, handle missing/invalid inputs and save three plots.
3. **Prepare** — 80/20 split; handle nulls, encoding and standardization **within a pipeline** (TF-IDF for SMS text).
4. **Train** — compare two different algorithms using 5-fold cross-validation **only on training data**.
5. **Test** — evaluate the chosen model one time on the untouched 20% test set.
6. **Save** — persist and reload the complete preprocessing + model pipeline using Joblib.
7. **Demo** — optionally run the Streamlit predictor.

Classification compares models using F1. Regression compares using mean absolute error. Real performance depends on the dataset and is never hardcoded.

## Your assessment should go further

These intentionally small templates are a starting point. Add feature engineering, stronger data-quality validation, additional visualization, extra algorithms/hyperparameters, error analysis, limitations, and a short presentation. Explain **why** you chose each transformation and metric.

## Files

```text
ml_course.py                        # readable shared Python workflow
examples/01_sms_spam/train.py       # one entry point per project
examples/02_car_prices/train.py
examples/03_customer_churn/train.py
examples/04_exam_scores/train.py
examples/05_hotel_cancellations/train.py
app.py                              # optional local Streamlit interface
tests/test_training.py              # offline synthetic smoke tests
data/                               # student-downloaded CSVs (not committed)
outputs/                            # model and reports (not committed)
```

Run `pytest -q` for offline tests (which do not download Kaggle data).

## Important notes

- **No leakage:** preprocessing is fitted within each CV training fold. The final test set is excluded from model selection. Hotel features exclude `reservation_status` and `reservation_status_date`, which reveal the outcome.
- **Dataset rights:** use the original Kaggle sources, respect their respective licenses, and do not upload private data.
- **Security:** only load a Joblib file you created or obtained from a trusted source; loading an untrusted file can execute code.
- **Educational use:** student performance and cancellation predictions should not be used to make consequential real-world decisions.
- **Feedback:** open an issue or pull request with your experiment, learning notes, or improvements.
