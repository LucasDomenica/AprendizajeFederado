"""Aplicación interactiva en Streamlit para visualizar los resultados del experimento."""

from __future__ import annotations

import base64
from pathlib import Path

import pandas as pd
import streamlit as st

from src.make_dashboard import (
    NOTICE_TEXT,
    _plot_mia_vs_epsilon,
    _plot_round_curves,
    _plot_utility_vs_epsilon,
)
from src.make_report_assets import (
    MODEL_LABELS,
    _partition_label,
    build_table1,
    build_table2,
)
from src.run_experiments import load_config


RESULTS_DIR = Path("resultados")
CONFIG_PATH = Path("config.yaml")

st.set_page_config(
    page_title="Aprendizaje Federado con Privacidad Diferencial",
    layout="wide",
)

st.title("Aprendizaje Federado con Privacidad Diferencial en Datos de Salud")

summary_path = RESULTS_DIR / "resumen.csv"
raw_path = RESULTS_DIR / "resultados_crudos.csv"

if not summary_path.exists():
    st.error(
        f"No se encontró '{summary_path}'. Ejecutá primero 'python main.py --run'."
    )
    st.stop()

summary_df = pd.read_csv(summary_path)
raw_df = pd.read_csv(raw_path) if raw_path.exists() else None
cfg = load_config(CONFIG_PATH)

n_train = int(summary_df["n_train"].iloc[0]) if "n_train" in summary_df.columns else 455
n_test = int(summary_df["n_test"].iloc[0]) if "n_test" in summary_df.columns else 114
n_seeds = int(summary_df["n_seeds"].max()) if "n_seeds" in summary_df.columns else len(cfg.experiment.seeds)

st.markdown(
    f"""
- **Dataset:** Breast Cancer Wisconsin (569 pacientes: {n_train} entrenamiento / {n_test} test, {n_seeds} semillas).
- **Esquemas comparados:** Centralizado, FedAvg sin DP y FedAvg + DP-SGD.
- **Qué es ε:** presupuesto de privacidad diferencial (ε, δ)-DP; menor ε implica más ruido y mayor privacidad.
"""
)

st.warning(NOTICE_TEXT)

models = ["all"] + sorted(summary_df["model"].dropna().astype(str).unique().tolist())
fed_parts = [
    p
    for p in sorted(summary_df["partition"].dropna().astype(str).unique().tolist())
    if p != "centralized"
]
partitions = ["all"] + fed_parts

col1, col2 = st.columns(2)
with col1:
    selected_model = st.selectbox(
        "Modelo",
        options=models,
        format_func=lambda m: "Todos los modelos" if m == "all" else MODEL_LABELS.get(m, m),
    )
with col2:
    selected_part = st.selectbox(
        "Partición",
        options=partitions,
        format_func=lambda p: (
            "Todas las particiones"
            if p == "all"
            else _partition_label(p, cfg.federated.dirichlet_alpha)
        ),
    )

for title, b64 in [
    ("Desempeño en Test vs. ε", _plot_utility_vs_epsilon(summary_df, selected_model, selected_part)),
    ("Curvas de Aprendizaje por Ronda", _plot_round_curves(raw_df, selected_model, selected_part)),
    ("Ataque MIA AUC vs. ε", _plot_mia_vs_epsilon(summary_df, selected_model, selected_part)),
]:
    if b64:
        st.subheader(title)
        st.image(base64.b64decode(b64), use_container_width=True)


def _filter_table(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if selected_model != "all":
        lbl = MODEL_LABELS.get(selected_model, selected_model)
        out = out[out["Modelo"] == lbl]
    if selected_part != "all":
        plbl = _partition_label(selected_part, cfg.federated.dirichlet_alpha)
        out = out[out["Partición"].isin([plbl, "Centralizado"])]
    return out


st.subheader("Tabla 1 — Comparación de Modelos y Esquemas")
st.dataframe(_filter_table(build_table1(summary_df, cfg)), use_container_width=True, hide_index=True)

st.subheader("Tabla 2 — Efecto de ε en Utilidad y Privacidad (MIA)")
st.dataframe(_filter_table(build_table2(summary_df, cfg)), use_container_width=True, hide_index=True)
