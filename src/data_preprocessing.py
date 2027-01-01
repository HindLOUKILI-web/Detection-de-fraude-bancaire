"""Chargement, contrôle et séparation du jeu de données de fraude.

Le module ne normalise pas les données avant la séparation train/test. Les
transformations qui apprennent des paramètres sont intégrées aux pipelines
des modèles dans :mod:`model_training` afin d'éviter toute fuite de données.
"""

from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split


TARGET_COLUMN = "Class"


def load_and_split_data(csv_path: str | Path) -> Tuple[
    pd.DataFrame, pd.DataFrame, pd.Series, pd.Series
]:
    """Charge le CSV, affiche les contrôles de base et sépare les données.

    Args:
        csv_path: Chemin vers le fichier ``creditcard.csv``.

    Returns:
        Un tuple ``(X_train, X_test, y_train, y_test)``. Les caractéristiques
        sont retournées brutes : leur mise à l'échelle est réalisée dans le
        pipeline de régression logistique après la séparation.

    Raises:
        FileNotFoundError: Si le fichier CSV n'existe pas.
        ValueError: Si la colonne cible ``Class`` est absente.
    """
    csv_file = Path(csv_path)
    if not csv_file.is_file():
        raise FileNotFoundError(f"Dataset introuvable : {csv_file}")

    data = pd.read_csv(csv_file)
    if TARGET_COLUMN not in data.columns:
        raise ValueError(f"La colonne cible obligatoire '{TARGET_COLUMN}' est absente.")

    print("\nPremières lignes du dataset :")
    print(data.head())
    print("\nInformations générales :")
    data.info()
    print("\nValeurs manquantes par colonne :")
    print(data.isna().sum())
    print(f"\nNombre de doublons : {data.duplicated().sum()}")
    print("\nDistribution de la colonne Class :")
    print(data[TARGET_COLUMN].value_counts(dropna=False))
    print("\nDistribution en proportions :")
    print(data[TARGET_COLUMN].value_counts(normalize=True, dropna=False))

    if data[TARGET_COLUMN].isna().any():
        raise ValueError("La colonne cible contient des valeurs manquantes.")

    X = data.drop(columns=[TARGET_COLUMN])
    y = data[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    print(
        f"\nSéparation effectuée : {len(X_train)} lignes d'entraînement, "
        f"{len(X_test)} lignes de test."
    )
    return X_train, X_test, y_train, y_test

