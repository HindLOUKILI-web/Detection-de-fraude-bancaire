"""Entraînement et sauvegarde des modèles de référence.

Les modèles sont sauvegardés dans ``models/`` et peuvent être rechargés par
le membre chargé de l'évaluation avec ``joblib.load``. Aucun échantillon de
test n'est utilisé pour ajuster les modèles.
"""

from pathlib import Path
import sys
from typing import Dict

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.data_preprocessing import load_and_split_data
else:
    from .data_preprocessing import load_and_split_data


DEFAULT_DATASET = Path("data") / "creditcard.csv"
DEFAULT_MODELS_DIR = Path("models")


def build_logistic_regression_pipeline() -> Pipeline:
    """Construit la régression logistique avec son scaler dans un pipeline."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


def build_random_forest() -> RandomForestClassifier:
    """Construit une forêt aléatoire reproductible pour le modèle baseline."""
    return RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )


def train_and_save_models(
    csv_path: str | Path = DEFAULT_DATASET,
    models_dir: str | Path = DEFAULT_MODELS_DIR,
) -> Dict[str, Path]:
    """Entraîne les deux modèles et sauvegarde leurs pipelines.

    Args:
        csv_path: Chemin vers ``data/creditcard.csv``.
        models_dir: Dossier de destination des fichiers Joblib.

    Returns:
        Dictionnaire associant chaque nom de modèle à son chemin sauvegardé.
        Les fichiers sont ``logistic_regression_baseline.joblib`` et
        ``random_forest_baseline.joblib``.
    """
    X_train, X_test, y_train, y_test = load_and_split_data(csv_path)
    destination = Path(models_dir)
    destination.mkdir(parents=True, exist_ok=True)

    models = {
        "logistic_regression": build_logistic_regression_pipeline(),
        "random_forest": build_random_forest(),
    }
    filenames = {
        "logistic_regression": "logistic_regression_baseline.joblib",
        "random_forest": "random_forest_baseline.joblib",
    }

    saved_paths: Dict[str, Path] = {}
    for name, model in models.items():
        print(f"\nEntraînement : {name}")
        model.fit(X_train, y_train)
        first_predictions = model.predict(X_test.head(10))
        print(f"Premières prédictions : {first_predictions}")
        print(f"Nombre d'observations d'entraînement : {len(X_train)}")
        print(f"Nombre d'observations de test : {len(X_test)}")

        model_path = destination / filenames[name]
        joblib.dump(model, model_path)
        saved_paths[name] = model_path
        print(f"Modèle sauvegardé dans : {model_path}")

    return saved_paths


if __name__ == "__main__":
    train_and_save_models()

