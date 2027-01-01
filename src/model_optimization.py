"""Optimisation des modèles de détection de fraude.

Les hyperparamètres et seuils sont choisis sur une validation séparée de
l'ensemble d'entraînement. L'ensemble de test n'est jamais utilisé ici.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DEFAULT_MODELS_DIR = Path("models")
DEFAULT_RESULTS_DIR = Path("results")
RANDOM_STATE = 42


def _best_threshold(y_true: Any, probabilities: np.ndarray) -> tuple[float, float]:
    """Choisit le seuil maximisant le F1 sur la validation uniquement."""
    thresholds = np.linspace(0.05, 0.95, 37)
    scores = [f1_score(y_true, probabilities >= t, zero_division=0) for t in thresholds]
    index = int(np.argmax(scores))
    return float(thresholds[index]), float(scores[index])


def optimize_models(
    X_train: Any,
    y_train: Any,
    models_dir: str | Path = DEFAULT_MODELS_DIR,
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
) -> dict[str, dict[str, float]]:
    """Compare des configurations, ajuste les seuils et sauvegarde les modèles.

    La validation provient uniquement de X_train/y_train. Les modèles retenus
    sont ensuite réentraînés sur la totalité de l'entraînement.
    """
    model_path = Path(models_dir)
    result_path = Path(results_dir)
    model_path.mkdir(parents=True, exist_ok=True)
    result_path.mkdir(parents=True, exist_ok=True)
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=RANDOM_STATE, stratify=y_train
    )

    candidates: dict[str, list[tuple[str, Any]]] = {
        "logistic_regression": [
            ("balanced_C_0.1", Pipeline([("scaler", StandardScaler()), ("classifier", LogisticRegression(max_iter=1500, class_weight="balanced", C=0.1, random_state=RANDOM_STATE))])),
            ("balanced_C_1", Pipeline([("scaler", StandardScaler()), ("classifier", LogisticRegression(max_iter=1500, class_weight="balanced", C=1.0, random_state=RANDOM_STATE))])),
            ("balanced_C_10", Pipeline([("scaler", StandardScaler()), ("classifier", LogisticRegression(max_iter=1500, class_weight="balanced", C=10.0, random_state=RANDOM_STATE))])),
            ("unbalanced_C_1", Pipeline([("scaler", StandardScaler()), ("classifier", LogisticRegression(max_iter=1500, class_weight=None, C=1.0, random_state=RANDOM_STATE))])),
        ],
        "random_forest": [
            (f"trees_{n}_depth_{d}_balanced", RandomForestClassifier(n_estimators=n, max_depth=d, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1))
            for n, d in [(100, 10), (200, 15), (200, None)]
        ] + [
            ("trees_200_depth_15_subsample", RandomForestClassifier(n_estimators=200, max_depth=15, class_weight="balanced_subsample", random_state=RANDOM_STATE, n_jobs=-1))
        ],
    }

    chosen: dict[str, dict[str, float]] = {}
    for name, configurations in candidates.items():
        best: tuple[float, str, Any, float] | None = None
        for label, estimator in configurations:
            estimator.fit(X_fit, y_fit)
            probabilities = estimator.predict_proba(X_val)[:, 1]
            threshold, score = _best_threshold(y_val, probabilities)
            print(f"{name} / {label}: F1 validation={score:.4f}, seuil={threshold:.2f}")
            if best is None or score > best[0]:
                best = (score, label, estimator, threshold)
        assert best is not None
        _, label, estimator, threshold = best
        estimator.fit(X_train, y_train)
        joblib.dump(estimator, model_path / f"{name}_optimized.joblib")
        chosen[name] = {"threshold": float(threshold), "validation_f1": float(best[0]), "configuration": label}

    with (result_path / "optimized_thresholds.json").open("w", encoding="utf-8") as file:
        json.dump(chosen, file, indent=2, ensure_ascii=False)
    return chosen


if __name__ == "__main__":
    from src.data_preprocessing import load_and_split_data
    X_train, _, y_train, _ = load_and_split_data(Path("data") / "creditcard.csv")
    optimize_models(X_train, y_train)
