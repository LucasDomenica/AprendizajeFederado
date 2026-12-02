"""Carga, preprocesamiento sin fuga de datos y partición federada del dataset de salud.

Dataset utilizado:
    Breast Cancer Wisconsin (Diagnostic)
    - Fuente: UCI Machine Learning Repository (Street et al., 1993), cargado mediante
      ``sklearn.datasets.load_breast_cancer``.
    - Muestras totales: 569 instancias (212 malignas = clase 0, 357 benignas = clase 1).
    - Variables predictoras: 30 características numéricas continuas calculadas a partir
      de imágenes digitalizadas de biopsias por punción con aguja fina (media, error
      estándar y peor valor de 10 descriptores morfológicos del núcleo celular).
    - Tarea: clasificación binaria supervisada.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import TensorDataset


PartitionStrategy = Literal["iid", "non_iid"]


@dataclass(frozen=True)
class DatasetSplit:
    """Contenedor inmutable para los conjuntos train/test ya estandarizados."""

    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    feature_names: tuple[str, ...]
    target_names: tuple[str, ...]
    scaler: StandardScaler
    split_seed: int = 42

    @property
    def n_train(self) -> int:
        return int(self.X_train.shape[0])

    @property
    def n_test(self) -> int:
        return int(self.X_test.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.X_train.shape[1])


def load_and_split_breast_cancer(
    test_size: float = 0.2,
    split_seed: int = 42,
) -> DatasetSplit:
    """Carga Breast Cancer Wisconsin y aplica split estratificado y escalado sin fuga.

    El ajuste del ``StandardScaler`` se realiza exclusivamente sobre ``X_train``
    antes de transformar ``X_train`` y ``X_test``, evitando cualquier fuga de
    información estadística del conjunto de evaluación.
    """
    dataset = load_breast_cancer()
    X = np.asarray(dataset.data, dtype=np.float32)
    y = np.asarray(dataset.target, dtype=np.int64)

    if np.isnan(X).any() or np.isnan(y).any():
        raise ValueError("El dataset contiene valores faltantes inesperados.")

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=split_seed,
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw).astype(np.float32)
    X_test = scaler.transform(X_test_raw).astype(np.float32)

    return DatasetSplit(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        feature_names=tuple(str(name) for name in dataset.feature_names),
        target_names=tuple(str(name) for name in dataset.target_names),
        scaler=scaler,
        split_seed=int(split_seed),
    )


def partition_client_data(
    y_train: np.ndarray,
    num_clients: int,
    strategy: PartitionStrategy,
    seed: int,
    dirichlet_alpha: float = 0.5,
    min_samples_per_client: int = 20,
) -> list[np.ndarray]:
    """Particiona los índices de entrenamiento entre ``K`` clientes sin solapamiento.

    Args:
        y_train: Vector de etiquetas binarias del conjunto de entrenamiento.
        num_clients: Número de clientes federados (``K``).
        strategy: ``"iid"`` (estratificado balanceado) o ``"non_iid"`` (Dirichlet).
        seed: Semilla del generador aleatorio para reproducibilidad.
        dirichlet_alpha: Parámetro de concentración de Dirichlet para ``non_iid``.
        min_samples_per_client: Tamaño mínimo requerido por cliente en ``non_iid``.

    Returns:
        Lista de ``num_clients`` arreglos de índices enteros que particionan
        exactamente ``0..len(y_train)-1``.
    """
    n_samples = len(y_train)
    if num_clients < 2:
        raise ValueError("Se requieren al menos 2 clientes para aprendizaje federado.")
    if min_samples_per_client * num_clients > n_samples:
        raise ValueError(
            "min_samples_per_client * num_clients supera el tamaño de train."
        )

    rng = np.random.default_rng(seed)
    classes = np.unique(y_train)

    if strategy == "iid":
        client_buckets: list[list[int]] = [[] for _ in range(num_clients)]
        for cls in classes:
            cls_indices = np.where(y_train == cls)[0].copy()
            rng.shuffle(cls_indices)
            splits = np.array_split(cls_indices, num_clients)
            for client_id, chunk in enumerate(splits):
                client_buckets[client_id].extend(chunk.tolist())

        partitions: list[np.ndarray] = []
        for bucket in client_buckets:
            arr = np.asarray(bucket, dtype=np.int64)
            rng.shuffle(arr)
            partitions.append(arr)
        return partitions

    if strategy == "non_iid":
        if dirichlet_alpha <= 0:
            raise ValueError("dirichlet_alpha debe ser estrictamente positivo.")

        for _ in range(500):
            client_buckets = [[] for _ in range(num_clients)]
            for cls in classes:
                cls_indices = np.where(y_train == cls)[0].copy()
                rng.shuffle(cls_indices)
                proportions = rng.dirichlet(
                    np.full(num_clients, dirichlet_alpha, dtype=np.float64)
                )
                split_points = (np.cumsum(proportions)[:-1] * len(cls_indices)).astype(int)
                chunks = np.split(cls_indices, split_points)
                for client_id, chunk in enumerate(chunks):
                    client_buckets[client_id].extend(chunk.tolist())

            if all(len(bucket) >= min_samples_per_client for bucket in client_buckets):
                partitions = []
                for bucket in client_buckets:
                    arr = np.asarray(bucket, dtype=np.int64)
                    rng.shuffle(arr)
                    partitions.append(arr)
                return partitions

        raise RuntimeError(
            f"No se pudo obtener una partición Dirichlet (alpha={dirichlet_alpha}) "
            f"con al menos {min_samples_per_client} muestras por cliente."
        )

    raise ValueError(f"Estrategia de partición desconocida: {strategy}")


def make_tensor_dataset(X: np.ndarray, y: np.ndarray) -> TensorDataset:
    """Convierte arreglos NumPy en un ``TensorDataset`` listo para ``BCEWithLogitsLoss``."""
    x_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
    return TensorDataset(x_tensor, y_tensor)
