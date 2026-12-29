"""Reconstruct and save the exact StandardScaler used in Customer _Churn.ipynb.

The original notebook fitted StandardScaler on the training split of
Churn_Modelling.csv (test_size=0.2, random_state=1) after dropping
['RowNumber', 'CustomerId', 'Surname'] and applying:
    pd.get_dummies(df, columns=['Geography', 'Gender'], drop_first=True)

Because customer.pkl saved only the Keras Sequential model (not the scaler),
this helper rebuilds the identical scaler deterministically and verifies it
against the saved model's predictions on the test split.
"""

from pathlib import Path
import os
import pickle

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR.parent / "Churn_Modelling.csv"
MODEL_PATH = BASE_DIR / "customer.pkl"
SCALER_PATH = BASE_DIR / "scaler.pkl"

FEATURE_COLUMNS = [
    "CreditScore",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
    "Geography_Germany",
    "Geography_Spain",
    "Gender_Male",
]


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    df = df.drop(columns=["RowNumber", "CustomerId", "Surname"])
    df = pd.get_dummies(df, columns=["Geography", "Gender"], drop_first=True)

    x = df.drop(columns=["Exited"])
    y = df["Exited"]

    # Sanity-check exact training column order
    assert list(x.columns) == FEATURE_COLUMNS, (
        f"Unexpected columns: {list(x.columns)}"
    )

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=1
    )

    scaler = StandardScaler()
    scaler.fit(x_train)
    x_test_scaled = scaler.transform(x_test)

    joblib.dump(scaler, SCALER_PATH)
    print(f"Saved StandardScaler to {SCALER_PATH}")
    print("Feature order:", list(scaler.feature_names_in_))
    print("Means:", np.round(scaler.mean_, 4).tolist())
    print("Scales:", np.round(scaler.scale_, 4).tolist())

    # Verify accuracy against the existing saved model without altering it
    if MODEL_PATH.exists():
        try:
            with open(MODEL_PATH, "rb") as f:
                model = pickle.load(f)
            loader = "pickle"
        except (ModuleNotFoundError, ImportError):
            from main import PickledKerasNumpyRunner

            model = PickledKerasNumpyRunner(MODEL_PATH)
            loader = "embedded-h5py-numpy"

        y_prob = model.predict(x_test_scaled.astype(np.float32), verbose=0).ravel()
        y_pred = np.where(y_prob >= 0.5, 1, 0)
        acc = accuracy_score(y_test, y_pred)
        print(
            f"Verified saved model ({loader}) test accuracy: "
            f"{acc:.4f} (n={len(y_test)})"
        )
        print(
            f"Sample probs [min={y_prob.min():.4f}, max={y_prob.max():.4f}, "
            f"mean={y_prob.mean():.4f}]"
        )
    else:
        print(f"Warning: {MODEL_PATH} not found; skipped model verification.")


if __name__ == "__main__":
    main()
