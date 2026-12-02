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
    format_console_summary,
    format_streamlit_summary,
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
