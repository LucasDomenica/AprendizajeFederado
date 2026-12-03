"""Pruebas para src/explain.py y verificación de importación sin torch."""

from __future__ import annotations

import builtins
import importlib
import math
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

from src.explain import (
    build_informe,
    format_console_summary,
    format_streamlit_summary,
    render_html,
    render_pdf,
    resumen_semillas,
)


def _sample_config() -> dict:
    return {
        "models": ["logreg", "mlp"],
        "federated": {"partitions": ["iid", "non_iid"]},
        "privacy": {"target_epsilons": [0.5, 1.0, 2.0, 5.0, 10.0, 20.0]},
        "experiment": {"seconds_per_run": 3.0},
    }


def test_resumen_semillas_labels_and_error_margins() -> None:
    cfg = _sample_config()

    s2 = resumen_semillas(2, cfg, resultados_previos=None)
    assert s2.etiqueta == "Vista rápida"
    assert s2.color == "gris"
    assert s2.error_margen_pct is None

    s5 = resumen_semillas(5, cfg, resultados_previos=None)
    assert s5.etiqueta == "Orientativa"
    assert s5.color == "ámbar"
    assert s5.error_margen_pct == 35
    assert "~35 %" in s5.texto_precision_variacion

    s10 = resumen_semillas(10, cfg, resultados_previos=None)
    assert s10.etiqueta == "Confiable"
    assert s10.color == "verde"
    assert s10.error_margen_pct == 24
    assert "~24 %" in s10.texto_precision_variacion


def test_detectable_difference_formula() -> None:
    cfg = _sample_config()
    s10 = resumen_semillas(10, cfg, resultados_previos=None)
    assert s10.desviacion == pytest.approx(0.02)
    assert round(s10.d_proporcion, 3) == pytest.approx(0.025)


def test_n_below_5_omits_error_del_margen() -> None:
    cfg = _sample_config()
    for n in (2, 3, 4):
        s = resumen_semillas(n, cfg, resultados_previos=None)
        console_txt = format_console_summary(s)
        st_txt = format_streamlit_summary(s)
        assert "error del margen" not in console_txt.lower()
        assert "error del margen" not in st_txt.lower()
        assert "error de ~" not in s.texto_precision_variacion.lower()
        assert "no se puede medir bien" in s.texto_precision_variacion.lower()


def test_estimated_time_scales_linearly_with_n() -> None:
    cfg = _sample_config()
    s2 = resumen_semillas(2, cfg, resultados_previos=None)
    s5 = resumen_semillas(5, cfg, resultados_previos=None)
    s10 = resumen_semillas(10, cfg, resultados_previos=None)

    assert s5.tiempo_segundos == pytest.approx(2.5 * s2.tiempo_segundos)
    assert s10.tiempo_segundos == pytest.approx(2.0 * s5.tiempo_segundos)
    assert s10.tiempo_segundos == pytest.approx(5.0 * s2.tiempo_segundos)


def test_missing_resumen_uses_default_std_and_marks_estimacion(tmp_path: Path) -> None:
    cfg = _sample_config()
    missing_csv = tmp_path / "resumen.csv"

    s_none = resumen_semillas(5, cfg, resultados_previos=None)
    s_missing = resumen_semillas(5, cfg, resultados_previos=missing_csv)

    for s in (s_none, s_missing):
        assert s.desviacion == pytest.approx(0.02)
        assert s.desviacion_es_estimacion is True
        assert "estimación" in s.texto_diferencia_detectable.lower()
        assert "estimación" in format_console_summary(s).lower()
        assert "estimación" in format_streamlit_summary(s).lower()

    # Con resumen.csv presente usa la mediana real de accuracy_std y no marca estimación
    df = pd.DataFrame({"accuracy_std": [0.01, 0.03, 0.05], "n_test": [114, 114, 114]})
    s_real = resumen_semillas(5, cfg, resultados_previos=df)
    assert s_real.desviacion == pytest.approx(0.03)
    assert s_real.desviacion_es_estimacion is False
    assert "estimación" not in s_real.texto_diferencia_detectable.lower()


def test_explain_and_app_importable_without_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "torch" or name.startswith("torch."):
            raise ImportError("torch bloqueado en prueba")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.delitem(sys.modules, "src.explain", raising=False)
    monkeypatch.delitem(sys.modules, "src.run_experiments", raising=False)
    monkeypatch.delitem(sys.modules, "src.make_report_assets", raising=False)
    monkeypatch.delitem(sys.modules, "src.make_dashboard", raising=False)
    monkeypatch.delitem(sys.modules, "app", raising=False)

    if "streamlit" not in sys.modules:
        try:
            real_import("streamlit")
        except ImportError:
            st_mock = MagicMock()
            st_mock.columns.side_effect = lambda n: [MagicMock() for _ in range(n)]
            st_mock.slider.return_value = 5
            st_mock.selectbox.return_value = "all"
            monkeypatch.setitem(sys.modules, "streamlit", st_mock)

    explain_mod = importlib.import_module("src.explain")
    app_mod = importlib.import_module("app")

    assert hasattr(explain_mod, "resumen_semillas")
    assert hasattr(app_mod, "resumen_semillas")


def _synthetic_summary(n_seeds: int, overlap: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Genera resumen y crudos sintéticos para N=2 o N=5."""
    rows_sum = [
        {
            "config_id": "logreg__centralized",
            "model": "logreg",
            "scheme": "centralized",
            "partition": "centralized",
            "dp_enabled": False,
            "target_epsilon": float("inf"),
            "n_seeds": n_seeds,
            "n_distinct_splits": n_seeds,
            "n_train": 455,
            "n_test": 114,
            "epsilon_achieved_mean": float("inf"),
            "epsilon_achieved_std": 0.0,
            "noise_multiplier_mean": 0.0,
            "noise_multiplier_std": 0.0,
            "accuracy_mean": 0.96,
            "accuracy_std": 0.015,
            "f1_binary_mean": 0.96,
            "f1_binary_std": 0.015,
            "f1_macro_mean": 0.95,
            "f1_macro_std": 0.015,
            "roc_auc_mean": 0.99,
            "roc_auc_std": 0.005,
            "loss_mean": 0.10,
            "loss_std": 0.02,
            "mia_auc_mean": 0.51,
            "mia_auc_std": 0.02,
            "mia_auc_ci_low_mean": float("nan") if n_seeds < 5 else 0.46,
            "mia_auc_ci_high_mean": float("nan") if n_seeds < 5 else 0.56,
            "mia_accuracy_mean": 0.51,
            "mia_accuracy_std": 0.02,
            "mia_shadow_auc_mean": 0.50,
            "mia_shadow_auc_std": 0.02,
        },
        {
            "config_id": "logreg__fedavg__iid",
            "model": "logreg",
            "scheme": "fedavg",
            "partition": "iid",
            "dp_enabled": False,
            "target_epsilon": float("inf"),
            "n_seeds": n_seeds,
            "n_distinct_splits": n_seeds,
            "n_train": 455,
            "n_test": 114,
            "epsilon_achieved_mean": float("inf"),
            "epsilon_achieved_std": 0.0,
            "noise_multiplier_mean": 0.0,
            "noise_multiplier_std": 0.0,
            "accuracy_mean": 0.955 if overlap else 0.92,
            "accuracy_std": 0.015,
            "f1_binary_mean": 0.96,
            "f1_binary_std": 0.015,
            "f1_macro_mean": 0.95,
            "f1_macro_std": 0.015,
            "roc_auc_mean": 0.99,
            "roc_auc_std": 0.005,
            "loss_mean": 0.11,
            "loss_std": 0.02,
            "mia_auc_mean": 0.515,
            "mia_auc_std": 0.02,
            "mia_auc_ci_low_mean": float("nan") if n_seeds < 5 else 0.46,
            "mia_auc_ci_high_mean": float("nan") if n_seeds < 5 else 0.57,
            "mia_accuracy_mean": 0.51,
            "mia_accuracy_std": 0.02,
            "mia_shadow_auc_mean": 0.50,
            "mia_shadow_auc_std": 0.02,
        },
        {
            "config_id": "logreg__fedavg_dp__iid__eps_1",
            "model": "logreg",
            "scheme": "fedavg_dp",
            "partition": "iid",
            "dp_enabled": True,
            "target_epsilon": 1.0,
            "n_seeds": n_seeds,
            "n_distinct_splits": n_seeds,
            "n_train": 455,
            "n_test": 114,
            "epsilon_achieved_mean": 1.0,
            "epsilon_achieved_std": 0.0,
            "noise_multiplier_mean": 13.6,
            "noise_multiplier_std": 0.0,
            "accuracy_mean": 0.94,
            "accuracy_std": 0.02,
            "f1_binary_mean": 0.95,
            "f1_binary_std": 0.02,
            "f1_macro_mean": 0.94,
            "f1_macro_std": 0.02,
            "roc_auc_mean": 0.98,
            "roc_auc_std": 0.01,
            "loss_mean": 0.14,
            "loss_std": 0.03,
            "mia_auc_mean": 0.505,
            "mia_auc_std": 0.02,
            "mia_auc_ci_low_mean": float("nan") if n_seeds < 5 else 0.45,
            "mia_auc_ci_high_mean": float("nan") if n_seeds < 5 else 0.56,
            "mia_accuracy_mean": 0.50,
            "mia_accuracy_std": 0.02,
            "mia_shadow_auc_mean": 0.50,
            "mia_shadow_auc_std": 0.02,
        },
        {
            "config_id": "mlp__fedavg_dp__iid__eps_1",
            "model": "mlp",
            "scheme": "fedavg_dp",
            "partition": "iid",
            "dp_enabled": True,
            "target_epsilon": 1.0,
            "n_seeds": n_seeds,
            "n_distinct_splits": n_seeds,
            "n_train": 455,
            "n_test": 114,
            "epsilon_achieved_mean": 1.0,
            "epsilon_achieved_std": 0.0,
            "noise_multiplier_mean": 13.6,
            "noise_multiplier_std": 0.0,
            "accuracy_mean": 0.91,
            "accuracy_std": 0.03,
            "f1_binary_mean": 0.93,
            "f1_binary_std": 0.03,
            "f1_macro_mean": 0.90,
            "f1_macro_std": 0.03,
            "roc_auc_mean": 0.96,
            "roc_auc_std": 0.02,
            "loss_mean": 0.25,
            "loss_std": 0.05,
            "mia_auc_mean": 0.502,
            "mia_auc_std": 0.02,
            "mia_auc_ci_low_mean": float("nan") if n_seeds < 5 else 0.45,
            "mia_auc_ci_high_mean": float("nan") if n_seeds < 5 else 0.55,
            "mia_accuracy_mean": 0.50,
            "mia_accuracy_std": 0.02,
            "mia_shadow_auc_mean": 0.50,
            "mia_shadow_auc_std": 0.02,
        },
    ]
    raw_rows = []
    for r in rows_sum:
        for s_idx in range(n_seeds):
            delta = -0.015 if s_idx % 2 == 0 else 0.015
            for rnd in (1, 2):
                raw_rows.append(
                    {
                        "config_id": r["config_id"],
                        "model": r["model"],
                        "scheme": r["scheme"],
                        "partition": r["partition"],
                        "target_epsilon": r["target_epsilon"],
                        "seed": 42 + s_idx,
                        "round": rnd,
                        "is_final_round": rnd == 2,
                        "accuracy": max(0.5, min(0.99, r["accuracy_mean"] + delta)),
                    }
                )
    return pd.DataFrame(rows_sum), pd.DataFrame(raw_rows)


def test_build_informe_n2_and_n5_no_nan_and_offline_html() -> None:
    import re

    for n_seeds in (2, 5):
        sum_df, raw_df = _synthetic_summary(n_seeds=n_seeds, overlap=True)
        informe = build_informe(
            resultados_demo={"summary_df": sum_df, "raw_df": raw_df, "elapsed": 12.3, "n_seeds": n_seeds},
            resultados_completos=sum_df,
            meta={"config_path": Path("config.yaml"), "n_seeds": n_seeds},
        )
        assert len(informe["a_resumen_publico"]) == 4
        assert len(informe["d_graficos"]) == 4
        for g in informe["d_graficos"]:
            assert g["titulo"]
            assert g["que_estoy_viendo"]
            assert g["como_se_lee"]
            assert g["que_significa"]
            assert g["ojo_con_esto"]

        # Con N=2 y rangos solapados no debe afirmar que "supera"
        if n_seeds == 2:
            assert "supera" not in informe["a_resumen_publico"][0]["respuesta"].lower()
            assert "se solapan" in informe["a_resumen_publico"][0]["respuesta"].lower()

        html_out = render_html(informe)
        assert not re.search(r"\bnan\b", html_out, flags=re.IGNORECASE)
        assert "NaN" not in html_out
        # Sin src/href externos (solo data:image/... o #anclas)
        external_refs = re.findall(r'(?:src|href)=["\'](https?://[^"\']+)["\']', html_out, flags=re.IGNORECASE)
        assert external_refs == []
        # Contiene glosario y los 5 bloques de explicación de los 4 gráficos
        assert "h) Glosario" in html_out
        assert html_out.count("¿Qué estoy viendo?") == 4
        assert html_out.count("¿Cómo se lee?") == 4
        assert html_out.count("Qué significa en este caso:") == 4
        assert html_out.count("Ojo con esto:") == 4

        pdf_bytes = render_pdf(informe)
        assert pdf_bytes.startswith(b"%PDF-")
        assert len(pdf_bytes) > 5000
