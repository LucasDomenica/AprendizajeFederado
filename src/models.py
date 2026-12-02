"""Definición de arquitecturas comparables entre esquema centralizado y federado."""

from __future__ import annotations

import torch
from torch import nn


class LogisticRegressionNet(nn.Module):
    """Regresión logística binaria sobre ``in_features`` variables (salida en logits)."""

    def __init__(self, in_features: int = 30) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class MLPNet(nn.Module):
    """Perceptrón multicapa compacto (30 -> 32 -> 16 -> 1) compatible con DP-SGD."""

    def __init__(
        self,
        in_features: int = 30,
        hidden_dims: tuple[int, int] = (32, 16),
    ) -> None:
        super().__init__()
        h1, h2 = hidden_dims
        self.net = nn.Sequential(
            nn.Linear(in_features, h1),
            nn.ReLU(),
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Linear(h2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model(model_name: str, in_features: int = 30) -> nn.Module:
    """Instancia el modelo solicitado garantizando la misma arquitectura base."""
    normalized = model_name.strip().lower()
    if normalized == "logreg":
        return LogisticRegressionNet(in_features=in_features)
    if normalized == "mlp":
        return MLPNet(in_features=in_features)
    raise ValueError(f"Modelo no soportado: {model_name}. Use 'logreg' o 'mlp'.")


def get_criterion() -> nn.Module:
    """Función de pérdida binaria numéricamente estable sobre logits."""
    return nn.BCEWithLogitsLoss()
