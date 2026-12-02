from hashlib import sha256
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.calibration import CalibrationDisplay
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score, brier_score_loss,
    f1_score, make_scorer, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path("dane_poprawione.xlsx")
PREPARED_DATA = Path("outputs/cleaned_survey.xlsx")
LOGISTIC_PREDICTIONS = Path("outputs/logistic/shared_test_predictions.csv")
TARGET = "win_binary"
RANDOM_STATE = 42
CV_SCORING = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
    "roc_auc": "roc_auc",
}
NUMERIC_FEATURES = [
    "age", "training_years", "trainings_per_week", "tournaments_3m",
    "tournaments_12m", "medals_per_tournament", "waiting_time",
    "sleep_quality", "energy", "fatigue", "stress", "confidence",
    "concentration", "technical_preparation", "physical_preparation",
    "mental_preparation", "weight_cut_kg",
]
CATEGORICAL_FEATURES = [
    "sex", "sport_grouped", "experience_level", "fight_formula",
    "competition_rank", "first_fight_that_day", "fight_time_of_day",
    "preferred_time_of_day", "injury_discomfort", "tactical_plan",
    "opponent_known", "opponent_level", "weight_cut",
]


def load_prepared():
    return pd.read_excel(PREPARED_DATA)


def model_data(data, include_total_medals=False):
    numeric_features = NUMERIC_FEATURES + (["medals_total_12m"] if include_total_medals else [])
    columns = numeric_features + CATEGORICAL_FEATURES + [TARGET]
    result = data[columns].dropna().copy()
    result[TARGET] = result[TARGET].astype(int)
    return result


def split_model_data(data):
    return train_test_split(
        data, test_size=0.25, stratify=data[TARGET], random_state=RANDOM_STATE
    )


def stratified_cv():
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def model_pipeline(classifier, numeric, categorical, scale_numeric=False):
    numeric_transform = StandardScaler() if scale_numeric else "passthrough"
    preprocessing = ColumnTransformer([
        ("numeric", numeric_transform, numeric),
        ("categorical", OneHotEncoder(drop="first", handle_unknown="ignore"), categorical),
    ], sparse_threshold=0, verbose_feature_names_out=False)
    return Pipeline([("preprocessor", preprocessing), ("classifier", classifier)])


def classification_metrics(actual, predicted, probability):
    return {
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision_score(actual, predicted, zero_division=0),
        "recall": recall_score(actual, predicted, zero_division=0),
        "f1": f1_score(actual, predicted, zero_division=0),
        "roc_auc": roc_auc_score(actual, probability),
        "brier_score": brier_score_loss(actual, probability),
    }


def cv_summary(scores, best_index=None):
    summary = {}
    for metric in CV_SCORING:
        if best_index is None:
            values = scores[f"test_{metric}"]
            mean, std = values.mean(), values.std()
        else:
            mean = scores[f"mean_test_{metric}"][best_index]
            std = scores[f"std_test_{metric}"][best_index]
        summary[f"cv_{metric}_mean"] = mean
        summary[f"cv_{metric}_std"] = std
    return summary


def prepared_data_id():
    return sha256(PREPARED_DATA.read_bytes()).hexdigest()


def prediction_table(model, test, label):
    return pd.DataFrame({
        "row_id": test.index,
        TARGET: test[TARGET].to_numpy(),
        "model": label,
        "prediction": model.predict(test),
        "probability": model.predict_proba(test)[:, 1],
        "dataset_id": prepared_data_id(),
    })


def save_figure(path):
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.show()
    plt.close()


def plot_model_diagnostics(model, train, test, label, directory, stem):
    ConfusionMatrixDisplay.from_estimator(
        model, test, test[TARGET], labels=[0, 1], display_labels=["Loss", "Win"],
        cmap="Blues", colorbar=False,
    )
    plt.title(label)
    save_figure(directory / f"{stem}_confusion_matrix.png")

    _, ax = plt.subplots(figsize=(6, 5))
    for name, data in [("Train", train), ("Test", test)]:
        RocCurveDisplay.from_estimator(model, data, data[TARGET], name=name, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_title(label)
    save_figure(directory / f"{stem}_train_test_roc.png")


def plot_calibration(predictions, path):
    _, ax = plt.subplots(figsize=(7, 6))
    for name, group in predictions.groupby("model", sort=False):
        CalibrationDisplay.from_predictions(
            group[TARGET], group["probability"], n_bins=8, strategy="uniform",
            name=name, ax=ax, ref_line=False,
        )
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_title("Calibration on the test set")
    save_figure(path)


def cramers_v(contingency):
    rows, cols = contingency.shape
    n = contingency.to_numpy().sum()
    if n <= 1 or min(rows, cols) < 2:
        return np.nan
    chi2 = chi2_contingency(contingency)[0]
    phi2 = max(0, chi2 / n - (cols - 1) * (rows - 1) / (n - 1))
    rows_corrected = rows - (rows - 1) ** 2 / (n - 1)
    cols_corrected = cols - (cols - 1) ** 2 / (n - 1)
    denominator = min(rows_corrected - 1, cols_corrected - 1)
    return np.sqrt(phi2 / denominator) if denominator > 0 else np.nan
