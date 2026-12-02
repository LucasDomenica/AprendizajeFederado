"""Cálculo de métricas reales de desempeño sobre conjuntos de evaluación."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    device: torch.device | str = "cpu",
) -> dict[str, float]:
    """Evalúa el modelo sobre un conjunto completo y devuelve métricas estándar.

    Args:
        model: Modelo entrenado (devuelve logits binarios de forma ``(N, 1)``).
        X: Matriz de características ya preprocesadas.
        y: Vector de etiquetas verdaderas ``{0, 1}``.
        device: Dispositivo de ejecución.

    Returns:
        Diccionario con ``loss``, ``accuracy``, ``f1_binary``, ``f1_macro``,
        ``precision``, ``recall`` y ``roc_auc``.
    """
    was_training = model.training
    model.eval()

    x_tensor = torch.tensor(X, dtype=torch.float32, device=device)
    y_tensor = torch.tensor(y, dtype=torch.float32, device=device).unsqueeze(1)

    logits = model(x_tensor)
    criterion = nn.BCEWithLogitsLoss()
    loss = float(criterion(logits, y_tensor).item())

    probs = torch.sigmoid(logits).detach().cpu().numpy().ravel()
    preds = (probs >= 0.5).astype(np.int64)
    y_true = np.asarray(y, dtype=np.int64)

    roc_auc = (
        float(roc_auc_score(y_true, probs))
        if len(np.unique(y_true)) > 1
        else float("nan")
    )

    if was_training:
        model.train()

    return {
        "loss": loss,
        "accuracy": float(accuracy_score(y_true, preds)),
        "f1_binary": float(f1_score(y_true, preds, average="binary", zero_division=0)),
        "f1_macro": float(f1_score(y_true, preds, average="macro", zero_division=0)),
        "precision": float(
            precision_score(y_true, preds, average="binary", zero_division=0)
        ),
        "recall": float(recall_score(y_true, preds, average="binary", zero_division=0)),
        "roc_auc": roc_auc,
    }


@torch.no_grad()
def compute_per_sample_losses(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    device: torch.device | str = "cpu",
) -> np.ndarray:
    """Calcula la pérdida BCE individual por muestra (sin reducción)."""
    was_training = model.training
    model.eval()

    x_tensor = torch.tensor(X, dtype=torch.float32, device=device)
    y_tensor = torch.tensor(y, dtype=torch.float32, device=device).unsqueeze(1)

    logits = model(x_tensor)
    losses = nn.BCEWithLogitsLoss(reduction="none")(logits, y_tensor)

    if was_training:
        model.train()

    return losses.detach().cpu().numpy().ravel()
