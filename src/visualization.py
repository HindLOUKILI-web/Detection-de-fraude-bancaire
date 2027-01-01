"""Graphiques des performances et matrices de confusion."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay


def create_visualizations(comparison: pd.DataFrame, results_dir: str | Path = "results") -> list[Path]:
    """Crée les graphiques à partir des métriques réellement calculées."""
    output = Path(results_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    if comparison.empty:
        raise ValueError("Le tableau de comparaison ne contient aucun modèle.")

    labels = comparison["model"] + "\n" + comparison["version"]
    metrics = ["accuracy", "precision", "recall", "f1_score"]
    figure, axis = plt.subplots(figsize=(10, 5))
    x = np.arange(len(comparison))
    width = 0.2
    for index, metric in enumerate(metrics):
        axis.bar(x + (index - 1.5) * width, comparison[metric], width, label=metric.replace("_", " ").title())
    axis.set(title="Comparaison des performances des modèles", ylabel="Score", xlabel="Modèle", ylim=(0, 1.05))
    axis.set_xticks(x, labels)
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    path = output / "model_performance_comparison.png"
    figure.savefig(path, dpi=150)
    plt.close(figure)
    paths.append(path)

    selected = ["precision", "recall", "f1_score"]
    figure, axis = plt.subplots(figsize=(9, 5))
    comparison.set_index(labels)[selected].plot(kind="bar", ax=axis)
    axis.set(title="Precision, Recall et F1-score", ylabel="Score", xlabel="Modèle", ylim=(0, 1.05))
    axis.tick_params(axis="x", rotation=20)
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    path = output / "precision_recall_f1_comparison.png"
    figure.savefig(path, dpi=150)
    plt.close(figure)
    paths.append(path)

    for _, row in comparison.iterrows():
        matrix = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]], dtype=int)
        figure, axis = plt.subplots(figsize=(5, 4))
        ConfusionMatrixDisplay(matrix, display_labels=["Normale", "Fraude"]).plot(ax=axis, cmap="Blues", values_format="d", colorbar=False)
        axis.set_title(f"Matrice de confusion — {row['model']} ({row['version']})")
        figure.tight_layout()
        filename = f"confusion_matrix_{str(row['model']).lower().replace(' ', '_')}_{row['version']}.png"
        path = output / filename
        figure.savefig(path, dpi=150)
        plt.close(figure)
        paths.append(path)
    return paths


def visualize_results(csv_path: str | Path = "results/model_comparison.csv", results_dir: str | Path = "results") -> list[Path]:
    """Charge le CSV de comparaison et produit les graphiques demandés."""
    comparison = pd.read_csv(csv_path)
    return create_visualizations(comparison, results_dir)


if __name__ == "__main__":
    visualize_results()
