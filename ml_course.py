"""Reusable, beginner-friendly dataset -> pipeline -> CV -> Joblib workflow."""
import json
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                             confusion_matrix, mean_absolute_error, mean_squared_error, r2_score)
from sklearn.model_selection import train_test_split, StratifiedKFold, KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def run_project(csv, project, target, numerical, categorical, models, task,
                text_column=None, renames=None, target_map=None, max_rows=None):
    """Fit preprocessing only on training folds; keep the final test set untouched."""
    output = Path("outputs") / project
    output.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(csv, encoding="latin-1" if text_column else "utf-8")
    if renames:
        data = data.rename(columns=renames)
    features = [text_column] if text_column else numerical + categorical
    required = features + [target]
    missing = sorted(set(required) - set(data.columns))
    if missing:
        raise ValueError(f"Dataset missing columns: {missing}. Check the Kaggle version.")
    df = data[required].copy()
    print("Original dataset shape:", data.shape)
    for col in numerical:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in categorical + ([text_column] if text_column else []):
        df[col] = df[col].replace(r"^\s*$", np.nan, regex=True)
    if target_map is not None:
        df[target] = df[target].map(target_map)
    df = df.dropna(subset=[target])
    if text_column:
        df = df.dropna(subset=[text_column])
        df[text_column] = df[text_column].astype(str).str.strip()
    before = len(df)
    df = df.drop_duplicates()
    print("Duplicate rows removed:", before - len(df))
    if max_rows and len(df) > max_rows:
        if task == "classification":
            df, _ = train_test_split(df, train_size=max_rows, stratify=df[target], random_state=42)
        else:
            df = df.sample(n=max_rows, random_state=42)
    if df.empty:
        raise ValueError("No rows remain after cleaning.")
    if task == "classification" and (df[target].nunique() != 2 or df[target].value_counts().min() < 7):
        raise ValueError("Binary classification needs two classes with at least 7 rows per class.")
    if task == "regression" and len(df) < 20:
        raise ValueError("Regression needs at least 20 clean rows.")
    print("Missing values:\n", df.isna().sum())
    print("Target distribution:\n", df[target].value_counts().head(10))
    df.to_csv(output / "cleaned_data.csv", index=False)

    # Three simple EDA charts to inspect before training.
    fig, ax = plt.subplots(figsize=(8, 3))
    missing_counts = df.isna().sum()
    if (missing_counts > 0).any():
        missing_counts[missing_counts > 0].plot.barh(ax=ax)
    else:
        ax.text(0.5, 0.5, "No missing values in selected columns",
                ha="center", va="center", transform=ax.transAxes)
    ax.set_title("Missing values")
    fig.tight_layout()
    fig.savefig(output / "01_missing_values.png")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 3))
    if df[target].nunique() <= 15:
        df[target].value_counts().plot.bar(ax=ax)
    else:
        df[target].hist(ax=ax, bins=20)
    ax.set_title("Target distribution")
    fig.tight_layout()
    fig.savefig(output / "02_target_distribution.png")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 3))
    if numerical:
        df[numerical[0]].dropna().hist(ax=ax, bins=20)
        ax.set_title(numerical[0])
    else:
        df[text_column].str.len().hist(ax=ax, bins=20)
        ax.set_title("Message length")
    fig.tight_layout()
    fig.savefig(output / "03_input_distribution.png")
    plt.close(fig)

    if text_column:
        X = df[text_column]
        def make_pipeline(estimator):
            return Pipeline([("tfidf", TfidfVectorizer(max_features=3000, stop_words="english")),
                             ("model", estimator)])
    else:
        X = df[features]
        preprocess = ColumnTransformer([
            ("numerical", Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler())]), numerical),
            ("categorical", Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("encode", OneHotEncoder(handle_unknown="ignore"))]), categorical)
        ])
        def make_pipeline(estimator):
            return Pipeline([("preprocess", preprocess), ("model", estimator)])
    y = df[target]
    stratify = y if task == "classification" else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=stratify, random_state=42)
    folds = (StratifiedKFold(5, shuffle=True, random_state=42) if stratify is not None
             else KFold(5, shuffle=True, random_state=42))
    if task == "classification" and y_train.value_counts().min() < 5:
        raise ValueError("Not enough training records per class for 5-fold CV.")
    scoring = "f1" if task == "classification" else "neg_mean_absolute_error"
    cv_results = {}
    for name, estimator in models.items():
        scores = cross_val_score(make_pipeline(estimator), X_train, y_train,
                                 scoring=scoring, cv=folds)
        cv_results[name] = float(scores.mean())
        print(f"{name}: 5-fold {scoring} = {scores.mean():.3f} ± {scores.std():.3f}")
    best_name = max(cv_results, key=cv_results.get)
    best = make_pipeline(models[best_name])
    best.fit(X_train, y_train)
    predicted = best.predict(X_test)
    if task == "classification":
        metrics = {"accuracy": float(accuracy_score(y_test, predicted)),
                   "f1": float(f1_score(y_test, predicted, zero_division=0))}
        print("Confusion matrix:\n", confusion_matrix(y_test, predicted))
        print(classification_report(y_test, predicted, zero_division=0))
    else:
        metrics = {"mae": float(mean_absolute_error(y_test, predicted)),
                   "rmse": float(np.sqrt(mean_squared_error(y_test, predicted))),
                   "r2": float(r2_score(y_test, predicted))}
        print("Test metrics:", metrics)
    joblib.dump(best, output / "model.joblib")
    metadata = {
        "project": project, "model": best_name, "task": task,
        "text_column": text_column, "numerical": numerical, "categorical": categorical,
        "numeric_defaults": {c: float(df[c].median()) for c in numerical},
        "category_options": {c: sorted(df[c].dropna().astype(str).unique().tolist())[:100]
                             for c in categorical},
        "cv_scores": cv_results, "test_metrics": metrics,
    }
    (output / "metrics.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    # Only load Joblib artifacts created locally and trusted.
    reloaded = joblib.load(output / "model.joblib")
    print("Best model:", best_name)
    print("Five predictions from reloaded pipeline:", reloaded.predict(X_test.iloc[:5]).tolist())
    print("Results:", output.resolve())
