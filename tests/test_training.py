"""Offline synthetic smoke tests. Real Kaggle CSVs are not required."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from ml_course import run_project

@pytest.mark.parametrize("kind", ["classification", "regression", "text"])
def test_train_evaluate_and_reload(tmp_path: Path, monkeypatch, kind: str):
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(42)
    n = 80
    if kind == "text":
        frame = pd.DataFrame({
            "text": [("urgent free prize win" if i % 2 else "see you at meeting")
                     + f" unique{i}" for i in range(n)],
            "label": [i % 2 for i in range(n)],
        })
        settings = dict(
            target="label", numerical=[], categorical=[], text_column="text",
            models={"NB": MultinomialNB()}, task="classification",
        )
    elif kind == "classification":
        frame = pd.DataFrame({
            "number": rng.normal(size=n),
            "category": ["A" if i % 2 else "B" for i in range(n)],
            "label": [i % 2 for i in range(n)],
        })
        frame.loc[3, "number"] = np.nan
        settings = dict(
            target="label", numerical=["number"], categorical=["category"],
            models={"LR": LogisticRegression(max_iter=500)}, task="classification",
        )
    else:
        frame = pd.DataFrame({
            "number": np.arange(n, dtype=float),
            "category": ["A" if i % 2 else "B" for i in range(n)],
            "price": np.arange(n) * 2.5 + rng.normal(size=n),
        })
        frame.loc[3, "number"] = np.nan
        settings = dict(
            target="price", numerical=["number"], categorical=["category"],
            models={"Linear": LinearRegression()}, task="regression",
        )
    frame.to_csv("input.csv", index=False)
    run_project(csv="input.csv", project="test", **settings)
    output = Path("outputs/test")
    assert (output / "model.joblib").is_file()
    assert (output / "cleaned_data.csv").is_file()
    assert (output / "metrics.json").is_file()
    assert len(list(output.glob("*.png"))) == 3
    saved = joblib.load(output / "model.joblib")
    X = (frame["text"].iloc[:5] if kind == "text"
         else frame[settings["numerical"] + settings["categorical"]].iloc[:5])
    assert len(saved.predict(X)) == 5
