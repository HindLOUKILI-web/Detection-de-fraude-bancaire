"""Évaluation et comparaison des modèles de référence et optimisés."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score


def evaluate_model(model: Any, X_test: Any, y_test: Any, threshold: float = 0.5) -> dict[str, Any]:
    """Calcule les métriques sur des données de test non rééquilibrées."""
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1_score": f1_score(y_test, predictions, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=[0, 1]),
        "predictions": predictions,
        "threshold": threshold,
    }


def compare_models(
    X_test: Any,
    y_test: Any,
    models_dir: str | Path = "models",
    results_dir: str | Path = "results",
) -> pd.DataFrame:
    """Charge les quatre modèles, évalue le test et écrit le CSV comparatif."""
    models_dir, results_dir = Path(models_dir), Path(results_dir)
    threshold_file = results_dir / "optimized_thresholds.json"
    thresholds = json.loads(threshold_file.read_text(encoding="utf-8")) if threshold_file.exists() else {}
    rows = []
    for family, label in [("logistic_regression", "Logistic Regression"), ("random_forest", "Random Forest")]:
        for version in ("baseline", "optimized"):
            path = models_dir / f"{family}_{version}.joblib"
            if not path.exists():
                print(f"Modèle ignoré, fichier absent : {path}")
                continue
            threshold = thresholds.get(family, {}).get("threshold", 0.5) if version == "optimized" else 0.5
            model = joblib.load(path)
            metrics = evaluate_model(model, X_test, y_test, float(threshold))
            print(f"\n{label} ({version}, seuil={threshold:.2f})")
            print(classification_report(y_test, metrics["predictions"], target_names=["Normale", "Fraude"], zero_division=0))
            rows.append({"model": label, "version": version, "threshold": threshold, **{k: metrics[k] for k in ("accuracy", "precision", "recall", "f1_score")}, "tn": int(metrics["confusion_matrix"][0, 0]), "fp": int(metrics["confusion_matrix"][0, 1]), "fn": int(metrics["confusion_matrix"][1, 0]), "tp": int(metrics["confusion_matrix"][1, 1])})
    if not rows:
        raise FileNotFoundError(f"Aucun modèle trouvé dans {models_dir}. Entraînez les modèles de référence et optimisés d'abord.")
    results_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(results_dir / "model_comparison.csv", index=False)
    return frame


if __name__ == "__main__":
    from src.data_preprocessing import load_and_split_data
    X_train, X_test, y_train, y_test = load_and_split_data(Path("data") / "creditcard.csv")
    compare_models(X_test, y_test)
