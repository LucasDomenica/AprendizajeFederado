"""Test de humo para la generación del reporte HTML autocontenido."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.make_dashboard import NOTICE_TEXT, generate_dashboard


def test_make_dashboard_smoke(tmp_path: Path) -> None:
    results_dir = tmp_path / "resultados"
    results_dir.mkdir(parents=True, exist_ok=True)

    minimal_summary = pd.DataFrame(
        [
            {
                "config_id": "logreg__centralized",
                "model": "logreg",
                "scheme": "centralized",
                "partition": "centralized",
                "dp_enabled": False,
                "target_epsilon": float("inf"),
                "n_seeds": 1,
                "n_distinct_splits": 1,
                "n_train": 455,
                "n_test": 114,
                "epsilon_achieved_mean": float("inf"),
                "epsilon_achieved_std": 0.0,
                "noise_multiplier_mean": 0.0,
                "noise_multiplier_std": 0.0,
                "accuracy_mean": 0.97,
                "accuracy_std": 0.01,
                "f1_binary_mean": 0.97,
                "f1_binary_std": 0.01,
                "f1_macro_mean": 0.96,
                "f1_macro_std": 0.01,
                "roc_auc_mean": 0.99,
                "roc_auc_std": 0.005,
                "loss_mean": 0.09,
                "loss_std": 0.02,
                "mia_auc_mean": 0.52,
                "mia_auc_std": 0.02,
                "mia_auc_ci_low_mean": 0.46,
                "mia_auc_ci_high_mean": 0.58,
                "mia_accuracy_mean": 0.51,
                "mia_accuracy_std": 0.02,
                "mia_shadow_auc_mean": 0.50,
                "mia_shadow_auc_std": 0.02,
            },
            {
                "config_id": "logreg__fedavg_dp__iid__eps_5",
                "model": "logreg",
                "scheme": "fedavg_dp",
                "partition": "iid",
                "dp_enabled": True,
                "target_epsilon": 5.0,
                "n_seeds": 1,
                "n_distinct_splits": 1,
                "n_train": 455,
                "n_test": 114,
                "epsilon_achieved_mean": 5.0,
                "epsilon_achieved_std": 0.0,
                "noise_multiplier_mean": 3.32,
                "noise_multiplier_std": 0.0,
                "accuracy_mean": 0.96,
                "accuracy_std": 0.01,
                "f1_binary_mean": 0.97,
                "f1_binary_std": 0.01,
                "f1_macro_mean": 0.95,
                "f1_macro_std": 0.01,
                "roc_auc_mean": 0.99,
                "roc_auc_std": 0.005,
                "loss_mean": 0.11,
                "loss_std": 0.02,
                "mia_auc_mean": 0.51,
                "mia_auc_std": 0.02,
                "mia_auc_ci_low_mean": 0.45,
                "mia_auc_ci_high_mean": 0.57,
                "mia_accuracy_mean": 0.51,
                "mia_accuracy_std": 0.02,
                "mia_shadow_auc_mean": 0.50,
                "mia_shadow_auc_std": 0.02,
            },
        ]
    )
    minimal_summary.to_csv(results_dir / "resumen.csv", index=False)

    out_html = generate_dashboard(
        results_dir=results_dir,
        config_path=Path("config.yaml"),
    )

    assert out_html.exists()
    content = out_html.read_text(encoding="utf-8")
    assert NOTICE_TEXT in content
    assert "Test de 114 pacientes: diferencias menores a ~1 % equivalen a 1-2 pacientes." in content
