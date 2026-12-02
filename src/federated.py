"""Entrenamiento centralizado y federado (FedAvg con y sin DP-SGD)."""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.data import DatasetSplit, PartitionStrategy, make_tensor_dataset, partition_client_data
from src.metrics import evaluate_model
from src.models import build_model, get_criterion
from src.privacy import (
    RDPPrivacyAccountant,
    calibrate_noise_multiplier,
    dp_sgd_step,
    load_dp_state_dict,
    unwrap_dp_state_dict,
    wrap_dp_model,
)


def set_deterministic_seed(seed: int, deterministic: bool = True) -> None:
    """Fija las semillas de Python, NumPy y PyTorch y activa modo determinista."""
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


def federated_averaging(
    client_states: list[dict[str, torch.Tensor]],
    client_weights: list[int],
) -> dict[str, torch.Tensor]:
    """Promedia pesos de clientes ponderando por la cantidad de muestras locales.

    Implementa ``w_global = sum_k (n_k / N) * w_k`` según McMahan et al. (2017).
    """
    if not client_states or len(client_states) != len(client_weights):
        raise ValueError("client_states y client_weights deben tener igual longitud > 0.")

    total_weight = float(sum(client_weights))
    if total_weight <= 0.0:
        raise ValueError("La suma de pesos de clientes debe ser positiva.")
    if any(w <= 0 for w in client_weights):
        raise ValueError("Todos los tamaños locales de cliente deben ser positivos.")

    aggregated: dict[str, torch.Tensor] = {}
    first_state = client_states[0]
    for key in first_state:
        acc = torch.zeros_like(first_state[key], dtype=torch.float64)
        for state, weight in zip(client_states, client_weights):
            acc += state[key].detach().to(dtype=torch.float64) * (float(weight) / total_weight)
        aggregated[key] = acc.to(dtype=first_state[key].dtype)
    return aggregated


def _train_local_standard(
    model: nn.Module,
    loader: DataLoader,
    epochs: int,
    learning_rate: float,
    momentum: float,
    weight_decay: float,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Entrenamiento local estándar con mini-batches SGD sin privacidad diferencial."""
    model.train()
    criterion = get_criterion()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=learning_rate,
        momentum=momentum,
        weight_decay=weight_decay,
    )

    for _ in range(epochs):
        for x_b, y_b in loader:
            x_b = x_b.to(device)
            y_b = y_b.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x_b)
            loss = criterion(logits, y_b)
            loss.backward()
            optimizer.step()

    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _train_local_dp(
    dp_model: nn.Module,
    x_all: torch.Tensor,
    y_all: torch.Tensor,
    epochs: int,
    sample_rate: float,
    steps_per_epoch: int,
    learning_rate: float,
    momentum: float,
    weight_decay: float,
    max_grad_norm: float,
    noise_multiplier: float,
    accountant: RDPPrivacyAccountant,
    sampling_generator: torch.Generator,
    noise_generator: torch.Generator,
) -> dict[str, torch.Tensor]:
    """Entrenamiento local con DP-SGD (submuestreo de Poisson y contabilidad RDP)."""
    dp_model.train()
    n_local = x_all.shape[0]
    expected_batch_size = sample_rate * n_local

    optimizer = torch.optim.SGD(
        dp_model.parameters(),
        lr=learning_rate,
        momentum=momentum,
        weight_decay=weight_decay,
    )

    for _ in range(epochs):
        for _ in range(steps_per_epoch):
            probs = torch.rand(
                n_local,
                generator=sampling_generator,
                device=sampling_generator.device,
            )
            mask = (probs < sample_rate).to(x_all.device)
            x_b = x_all[mask]
            y_b = y_all[mask]
            dp_sgd_step(
                model=dp_model,
                optimizer=optimizer,
                x_batch=x_b,
                y_batch=y_b,
                max_grad_norm=max_grad_norm,
                noise_multiplier=noise_multiplier,
                expected_batch_size=expected_batch_size,
                generator=noise_generator,
            )
            accountant.step(
                noise_multiplier=noise_multiplier,
                sample_rate=sample_rate,
                num_steps=1,
            )

    return unwrap_dp_state_dict(dp_model)


def train_centralized(
    split: DatasetSplit,
    model_name: str,
    num_rounds: int,
    local_epochs: int,
    batch_size: int,
    learning_rate: float,
    momentum: float = 0.0,
    weight_decay: float = 0.0,
    seed: int = 42,
    deterministic: bool = True,
    device: str = "cpu",
) -> tuple[nn.Module, list[dict[str, Any]]]:
    """Entrena el modelo centralizado durante ``num_rounds * local_epochs`` épocas.

    Evalúa el conjunto de test completo cada ``local_epochs`` épocas para alinear
    sus puntos de evaluación con las rondas federadas ``1..num_rounds``.
    """
    set_deterministic_seed(seed, deterministic=deterministic)
    torch_device = torch.device(device)
    model = build_model(model_name, in_features=split.n_features).to(torch_device)
    dataset = make_tensor_dataset(split.X_train, split.y_train)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=min(batch_size, len(dataset)),
        shuffle=True,
        generator=generator,
    )
    criterion = get_criterion()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=learning_rate,
        momentum=momentum,
        weight_decay=weight_decay,
    )

    total_epochs = num_rounds * local_epochs
    history: list[dict[str, Any]] = []

    for epoch in range(1, total_epochs + 1):
        model.train()
        for x_b, y_b in loader:
            x_b = x_b.to(torch_device)
            y_b = y_b.to(torch_device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x_b)
            loss = criterion(logits, y_b)
            loss.backward()
            optimizer.step()

        if epoch % local_epochs == 0:
            round_idx = epoch // local_epochs
            metrics = evaluate_model(model, split.X_test, split.y_test, device=torch_device)
            history.append(
                {
                    "round": round_idx,
                    "epsilon_achieved": float("inf"),
                    "noise_multiplier": 0.0,
                    **metrics,
                }
            )

    return model, history


def train_federated(
    split: DatasetSplit,
    model_name: str,
    partition_strategy: PartitionStrategy,
    num_clients: int,
    num_rounds: int,
    local_epochs: int,
    batch_size: int,
    learning_rate: float,
    momentum: float = 0.0,
    weight_decay: float = 0.0,
    dirichlet_alpha: float = 0.5,
    min_samples_per_client: int = 20,
    target_epsilon: float | None = None,
    delta: float = 1e-5,
    max_grad_norm: float = 1.0,
    seed: int = 42,
    deterministic: bool = True,
    device: str = "cpu",
) -> tuple[nn.Module, list[dict[str, Any]]]:
    """Ejecuta FedAvg ponderado con o sin privacidad diferencial por cliente (DP-SGD).

    Cuando ``target_epsilon`` es ``None``, ejecuta FedAvg estándar (``epsilon = inf``).
    Cuando ``target_epsilon`` es un número finito, calibra ``sigma`` por cliente
    mediante el contador RDP para satisfacer ``(target_epsilon, delta)``-DP a nivel
    de registro dentro de cada nodo (composición paralela entre nodos disjuntos).
    """
    set_deterministic_seed(seed, deterministic=deterministic)
    torch_device = torch.device(device)
    global_model = build_model(model_name, in_features=split.n_features).to(torch_device)

    client_indices = partition_client_data(
        y_train=split.y_train,
        num_clients=num_clients,
        strategy=partition_strategy,
        seed=seed,
        dirichlet_alpha=dirichlet_alpha,
        min_samples_per_client=min_samples_per_client,
    )
    client_sizes = [int(len(idxs)) for idxs in client_indices]

    sampling_generators = [
        torch.Generator(device="cpu").manual_seed(seed + 1000 + k)
        for k in range(num_clients)
    ]
    noise_generators = [
        torch.Generator(device=torch_device).manual_seed(seed + 2000 + k)
        for k in range(num_clients)
    ]

    use_dp = target_epsilon is not None and math.isfinite(float(target_epsilon))
    client_sigmas: list[float] = []
    client_sample_rates: list[float] = []
    client_steps_per_epoch: list[int] = []
    accountants: list[RDPPrivacyAccountant] = []

    if use_dp:
        assert target_epsilon is not None
        client_tensors = [
            (
                torch.tensor(split.X_train[idxs], dtype=torch.float32, device=torch_device),
                torch.tensor(split.y_train[idxs], dtype=torch.float32, device=torch_device).unsqueeze(1),
            )
            for idxs in client_indices
        ]
        dp_model = wrap_dp_model(
            build_model(model_name, in_features=split.n_features).to(torch_device)
        )
        client_loaders: list[DataLoader] = []
        std_model: nn.Module | None = None

        for n_k in client_sizes:
            eff_batch = min(batch_size, n_k)
            q_k = float(eff_batch) / float(n_k)
            steps_epoch_k = max(1, math.ceil(n_k / eff_batch))
            total_steps_k = num_rounds * local_epochs * steps_epoch_k
            sigma_k = calibrate_noise_multiplier(
                sample_rate=q_k,
                steps=total_steps_k,
                target_epsilon=float(target_epsilon),
                delta=delta,
            )
            client_sample_rates.append(q_k)
            client_steps_per_epoch.append(steps_epoch_k)
            client_sigmas.append(sigma_k)
            accountants.append(RDPPrivacyAccountant())
    else:
        client_tensors = []
        dp_model = None
        std_model = build_model(model_name, in_features=split.n_features).to(torch_device)
        client_loaders = [
            DataLoader(
                make_tensor_dataset(split.X_train[idxs], split.y_train[idxs]),
                batch_size=min(batch_size, len(idxs)),
                shuffle=True,
                generator=sampling_generators[k],
            )
            for k, idxs in enumerate(client_indices)
        ]

    history: list[dict[str, Any]] = []

    for round_idx in range(1, num_rounds + 1):
        global_state = {
            k: v.detach().clone() for k, v in global_model.state_dict().items()
        }
        local_states: list[dict[str, torch.Tensor]] = []

        for k in range(num_clients):
            if use_dp:
                assert dp_model is not None
                load_dp_state_dict(dp_model, global_state)
                x_all, y_all = client_tensors[k]
                local_state = _train_local_dp(
                    dp_model=dp_model,
                    x_all=x_all,
                    y_all=y_all,
                    epochs=local_epochs,
                    sample_rate=client_sample_rates[k],
                    steps_per_epoch=client_steps_per_epoch[k],
                    learning_rate=learning_rate,
                    momentum=momentum,
                    weight_decay=weight_decay,
                    max_grad_norm=max_grad_norm,
                    noise_multiplier=client_sigmas[k],
                    accountant=accountants[k],
                    sampling_generator=sampling_generators[k],
                    noise_generator=noise_generators[k],
                )
            else:
                assert std_model is not None
                std_model.load_state_dict(global_state)
                local_state = _train_local_standard(
                    model=std_model,
                    loader=client_loaders[k],
                    epochs=local_epochs,
                    learning_rate=learning_rate,
                    momentum=momentum,
                    weight_decay=weight_decay,
                    device=torch_device,
                )
            local_states.append(local_state)

        aggregated_state = federated_averaging(local_states, client_sizes)
        global_model.load_state_dict(aggregated_state)

        test_metrics = evaluate_model(
            global_model, split.X_test, split.y_test, device=torch_device
        )
        if use_dp:
            eps_achieved = max(acc.get_epsilon(delta) for acc in accountants)
            sigma_mean = float(np.mean(client_sigmas))
        else:
            eps_achieved = float("inf")
            sigma_mean = 0.0

        history.append(
            {
                "round": round_idx,
                "epsilon_achieved": float(eps_achieved),
                "noise_multiplier": sigma_mean,
                **test_metrics,
            }
        )

    return global_model, history
