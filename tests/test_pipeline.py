"""Suite de pruebas unitarias para verificar invariantes críticos del experimento."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.attacks import (
    _fast_roc_auc_from_scores,
    evaluate_membership_inference_attack,
    fit_shadow_attack_model,
)
from src.data import load_and_split_breast_cancer, partition_client_data
from src.federated import federated_averaging, train_centralized
from src.make_report_assets import _compare_means_2sd, build_table1, build_table2
from src.models import build_model
from src.privacy import (
    RDPPrivacyAccountant,
    calibrate_noise_multiplier,
    clip_per_sample_gradients,
    compute_epsilon_for_schedule,
    compute_per_sample_gradients,
    dp_sgd_step,
)
from src.run_experiments import ProjectConfig, TrainingConfig, validate_config


def test_client_partitions_disjoint_and_complete() -> None:
    """Verifica que las particiones IID y No-IID cubren todo train sin solapamiento."""
    split = load_and_split_breast_cancer(test_size=0.2, split_seed=42)
    n_train = split.n_train
    expected_indices = set(range(n_train))

    for strategy in ("iid", "non_iid"):
        parts = partition_client_data(
            y_train=split.y_train,
            num_clients=5,
            strategy=strategy,
            seed=42,
            dirichlet_alpha=0.5,
            min_samples_per_client=20,
        )
        assert len(parts) == 5

        seen: set[int] = set()
        total_count = 0
        for client_idx in parts:
            assert len(client_idx) >= 20
            unique_client = set(client_idx.tolist())
            assert len(unique_client) == len(client_idx), "Duplicados dentro de un cliente"
            assert seen.isdisjoint(unique_client), f"Solapamiento detectado en {strategy}"
            seen.update(unique_client)
            total_count += len(client_idx)

        assert total_count == n_train
        assert seen == expected_indices


def test_split_depends_on_seed_without_leakage() -> None:
    """Verifica que distintas semillas producen splits distintos y sin fuga de escalado."""
    split_a = load_and_split_breast_cancer(test_size=0.2, split_seed=42)
    split_b = load_and_split_breast_cancer(test_size=0.2, split_seed=123)

    assert split_a.split_seed == 42
    assert split_b.split_seed == 123
    assert not np.array_equal(split_a.y_test, split_b.y_test) or not np.allclose(
        split_a.X_test, split_b.X_test
    )

    for seed, sp in ((42, split_a), (123, split_b)):
        assert np.allclose(sp.X_train.mean(axis=0), 0.0, atol=1e-5)
        assert np.allclose(sp.X_train.std(axis=0, ddof=0), 1.0, atol=1e-4)

        raw = load_breast_cancer()
        X_tr_raw, X_te_raw, _, _ = train_test_split(
            raw.data.astype(np.float32),
            raw.target,
            test_size=0.2,
            stratify=raw.target,
            random_state=seed,
        )
        leaky_scaler = StandardScaler().fit(raw.data.astype(np.float32))
        assert np.allclose(sp.scaler.mean_, X_tr_raw.mean(axis=0), atol=1e-5)
        assert not np.allclose(sp.scaler.mean_, leaky_scaler.mean_, atol=1e-4)
        assert np.allclose(sp.X_test, sp.scaler.transform(X_te_raw), atol=1e-5)


def test_federated_averaging_weighted_exact() -> None:
    """Verifica que FedAvg pondera exactamente por el tamaño de muestra local."""
    state_a = {
        "weight": torch.tensor([[1.0, 2.0]], dtype=torch.float32),
        "bias": torch.tensor([0.0], dtype=torch.float32),
    }
    state_b = {
        "weight": torch.tensor([[5.0, 6.0]], dtype=torch.float32),
        "bias": torch.tensor([4.0], dtype=torch.float32),
    }
    state_c = {
        "weight": torch.tensor([[9.0, 10.0]], dtype=torch.float32),
        "bias": torch.tensor([8.0], dtype=torch.float32),
    }
    weights = [10, 30, 60]

    avg = federated_averaging([state_a, state_b, state_c], weights)

    expected_w = torch.tensor([[0.1 * 1 + 0.3 * 5 + 0.6 * 9, 0.1 * 2 + 0.3 * 6 + 0.6 * 10]])
    expected_b = torch.tensor([0.1 * 0 + 0.3 * 4 + 0.6 * 8])

    assert torch.allclose(avg["weight"], expected_w, atol=1e-6)
    assert torch.allclose(avg["bias"], expected_b, atol=1e-6)


@pytest.mark.parametrize("model_name", ["logreg", "mlp"])
def test_per_sample_gradient_clipping_respects_max_norm(model_name: str) -> None:
    """Verifica que el recorte por muestra acota cada norma L2 a <= max_grad_norm."""
    torch.manual_seed(7)
    model = build_model(model_name, in_features=30)
    x_batch = torch.randn(12, 30) * 15.0
    y_batch = torch.randint(0, 2, (12, 1), dtype=torch.float32)

    per_sample_grads = compute_per_sample_gradients(model, x_batch, y_batch)

    raw_sq_norms = torch.zeros(12)
    for g in per_sample_grads.values():
        raw_sq_norms += g.reshape(12, -1).pow(2).sum(dim=1)
    raw_norms = raw_sq_norms.sqrt()
    assert torch.any(raw_norms > 1.0)

    max_norm = 1.0
    clipped_grads, clipped_norms = clip_per_sample_gradients(
        per_sample_grads, max_grad_norm=max_norm
    )

    recomputed_sq = torch.zeros(12)
    for g in clipped_grads.values():
        recomputed_sq += g.reshape(12, -1).pow(2).sum(dim=1)
    recomputed_norms = recomputed_sq.sqrt()

    assert torch.all(clipped_norms <= max_norm + 1e-5)
    assert torch.all(recomputed_norms <= max_norm + 1e-5)
    assert torch.allclose(clipped_norms, recomputed_norms, atol=1e-5)


def test_dp_sgd_step_with_explicit_generator() -> None:
    """Verifica paso DP-SGD reproducible con generador explícito."""
    torch.manual_seed(11)
    model = build_model("logreg", in_features=30)
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    x_b = torch.randn(8, 30)
    y_b = torch.randint(0, 2, (8, 1), dtype=torch.float32)
    gen = torch.Generator(device="cpu").manual_seed(99)

    w_before = model.linear.weight.detach().clone()
    dp_sgd_step(
        model=model,
        optimizer=opt,
        x_batch=x_b,
        y_batch=y_b,
        max_grad_norm=1.0,
        noise_multiplier=1.5,
        expected_batch_size=8.0,
        generator=gen,
    )
    assert not torch.allclose(model.linear.weight, w_before)


def test_dp_calibration_and_accountant() -> None:
    """Verifica calibración de sigma y consistencia del contador RDP."""
    delta = 1e-5
    sample_rate = 16 / 91
    steps = 360
    sigmas = []
    for target_eps in (0.5, 1.0, 5.0, 20.0):
        sigma = calibrate_noise_multiplier(
            sample_rate=sample_rate,
            steps=steps,
            target_epsilon=target_eps,
            delta=delta,
        )
        achieved = compute_epsilon_for_schedule(
            sample_rate=sample_rate,
            noise_multiplier=sigma,
            steps=steps,
            delta=delta,
        )
        assert achieved <= target_eps + 1e-4
        assert achieved >= target_eps * 0.95
        sigmas.append(sigma)

        acc = RDPPrivacyAccountant()
        acc.step(noise_multiplier=sigma, sample_rate=sample_rate, num_steps=steps)
        assert acc.get_epsilon(delta=delta) == pytest.approx(achieved, rel=1e-4)

    assert sigmas[0] > sigmas[1] > sigmas[2] > sigmas[3]


def test_membership_inference_attack_bootstrap_and_shadow() -> None:
    """Verifica MIA con IC bootstrap 1000 remuestreos y shadow models (sin mia_advantage)."""
    split = load_and_split_breast_cancer(test_size=0.2, split_seed=42)
    model, _ = train_centralized(
        split=split,
        model_name="logreg",
        num_rounds=5,
        local_epochs=2,
        batch_size=32,
        learning_rate=0.05,
        seed=42,
    )
    shadow_clf = fit_shadow_attack_model(
        X_train=split.X_train,
        y_train=split.y_train,
        model_name="logreg",
        n_shadows=5,
        epochs=10,
        batch_size=32,
        learning_rate=0.05,
        seed=42,
    )
    mia = evaluate_membership_inference_attack(
        model=model,
        X_train=split.X_train,
        y_train=split.y_train,
        X_test=split.X_test,
        y_test=split.y_test,
        seed=42,
        bootstrap_resamples=1000,
        shadow_attack_model=shadow_clf,
    )
    assert "mia_advantage" not in mia
    assert 0.0 <= mia["mia_auc_ci_low"] <= mia["mia_auc"] <= mia["mia_auc_ci_high"] <= 1.0
    assert 0.0 <= mia["mia_accuracy"] <= 1.0
    assert 0.0 <= mia["mia_shadow_auc"] <= 1.0
    assert np.isfinite(mia["mean_train_loss"])
    assert np.isfinite(mia["mean_test_loss"])


def test_validate_config_rejects_non_multiple_centralized_epochs() -> None:
    """Verifica que centralized_epochs debe ser múltiplo entero de num_rounds."""
    bad_cfg = ProjectConfig(
        training=TrainingConfig(num_rounds=30, local_epochs=2, centralized_epochs=50)
    )
    with pytest.raises(ValueError, match="múltiplo"):
        validate_config(bad_cfg)


def test_report_tables_and_2sd_rule() -> None:
    """Verifica columnas de Tabla 1/2 y regla conservadora de 2 DE combinadas."""
    import pandas as pd

    verdict_eq, is_sig_eq = _compare_means_2sd(0.95, 0.02, 0.94, 0.02, "A", "B")
    assert not is_sig_eq
    assert "sin diferencia concluyente" in verdict_eq

    verdict_diff, is_sig_diff = _compare_means_2sd(0.97, 0.005, 0.85, 0.01, "A", "B")
    assert is_sig_diff
    assert "A supera a B" in verdict_diff

    cfg = ProjectConfig()
    summary = pd.DataFrame(
        [
            {
                "config_id": "logreg__centralized",
                "model": "logreg",
                "scheme": "centralized",
                "partition": "centralized",
                "dp_enabled": False,
                "target_epsilon": float("inf"),
                "n_seeds": 10,
                "n_distinct_splits": 10,
                "n_train": 455,
                "n_test": 114,
                "epsilon_achieved_mean": float("inf"),
                "epsilon_achieved_std": 0.0,
                "noise_multiplier_mean": 0.0,
                "accuracy_mean": 0.97,
                "accuracy_std": 0.01,
                "f1_binary_mean": 0.975,
                "f1_binary_std": 0.01,
                "f1_macro_mean": 0.968,
                "f1_macro_std": 0.01,
                "roc_auc_mean": 0.99,
                "roc_auc_std": 0.002,
                "loss_mean": 0.09,
                "loss_std": 0.01,
                "mia_auc_mean": 0.52,
                "mia_auc_std": 0.02,
                "mia_auc_ci_low_mean": 0.44,
                "mia_auc_ci_high_mean": 0.60,
                "mia_shadow_auc_mean": 0.51,
                "mia_shadow_auc_std": 0.02,
                "mia_accuracy_mean": 0.52,
                "mia_accuracy_std": 0.02,
            },
            {
                "config_id": "logreg__fedavg_dp__iid__eps_1",
                "model": "logreg",
                "scheme": "fedavg_dp",
                "partition": "iid",
                "dp_enabled": True,
                "target_epsilon": 1.0,
                "n_seeds": 10,
                "n_distinct_splits": 10,
                "n_train": 455,
                "n_test": 114,
                "epsilon_achieved_mean": 1.0,
                "epsilon_achieved_std": 0.0,
                "noise_multiplier_mean": 13.6,
                "accuracy_mean": 0.95,
                "accuracy_std": 0.01,
                "f1_binary_mean": 0.96,
                "f1_binary_std": 0.01,
                "f1_macro_mean": 0.945,
                "f1_macro_std": 0.01,
                "roc_auc_mean": 0.985,
                "roc_auc_std": 0.004,
                "loss_mean": 0.12,
                "loss_std": 0.01,
                "mia_auc_mean": 0.65,
                "mia_auc_std": 0.02,
                "mia_auc_ci_low_mean": 0.57,
                "mia_auc_ci_high_mean": 0.73,
                "mia_shadow_auc_mean": 0.62,
                "mia_shadow_auc_std": 0.02,
                "mia_accuracy_mean": 0.60,
                "mia_accuracy_std": 0.02,
            },
        ]
    )
    t1 = build_table1(summary, cfg)
    assert "n errores test (media)" in t1.columns
    assert float(t1.iloc[0]["n errores test (media)"]) == pytest.approx((1.0 - 0.97) * 114, abs=0.02)

    t2 = build_table2(summary, cfg)
    assert "MIA IC95% (boot.)" in t2.columns
    assert "Distinguible del azar" in t2.columns
    assert t2.iloc[0]["Distinguible del azar"] == "Sí"

