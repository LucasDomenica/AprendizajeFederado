"""Aplicación interactiva en Streamlit para visualizar y ejecutar el experimento."""

from __future__ import annotations

import base64
from dataclasses import replace
from pathlib import Path

import pandas as pd
import streamlit as st

from src.explain import (
    NOTICE_TEXT,
    SEED_EXPLANATION,
    build_informe,
    format_streamlit_summary,
    inject_responsive_chart_css,
    read_measured_seconds_per_run,
    render_html,
    render_pdf,
    render_streamlit,
    resumen_semillas,
)
from src.make_dashboard import (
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
from src.run_experiments import ProjectConfig, load_config


RESULTS_DIR = Path("resultados")
DEMO_DIR = Path("resultados_demo")
CONFIG_PATH = Path("config.yaml")

st.set_page_config(
    page_title="Aprendizaje Federado con Privacidad Diferencial",
    layout="wide",
)
inject_responsive_chart_css()


def _ir_a_informe() -> None:
    st.session_state["vista"] = "informe"
    st.session_state["auto_descargar_pdf"] = True


def _volver_a_demo() -> None:
    st.session_state["vista"] = "demo"


def _ejecutar_entrenamiento_demo(n_semillas: int, cfg_base: ProjectConfig) -> None:
    """Importa torch y src.federated solo al presionar el botón de entrenamiento."""
    import torch  # noqa: F401
    import src.federated  # noqa: F401
    from src.run_experiments import _build_experiment_specs, run_demo_experiments

    st.session_state["estado"] = "entrenando"
    specs = _build_experiment_specs(cfg_base)
    total_runs = len(specs) * n_semillas
    completed = 0
    log_lines: list[str] = []

    estado_box = st.empty()
    progress_bar = st.progress(0.0, text=f"0 / {total_runs} corridas")
    status_box = st.status("Entrenando desde cero…", expanded=True)
    log_placeholder = status_box.empty()

    def _on_run(spec: dict, seed_index: int, total_seeds: int, accuracy: float) -> None:
        nonlocal completed
        completed += 1
        estado_box.info(f"Entrenando… repetición {seed_index} de {total_seeds}")
        progress_bar.progress(
            min(1.0, completed / max(1, total_runs)),
            text=f"Corrida {completed} / {total_runs}",
        )
        m_label = MODEL_LABELS.get(spec["model"], spec["model"])
        if spec["dp_enabled"]:
            eps_txt = f"ε={spec['target_epsilon']:g}"
        elif spec["scheme"] == "centralized":
            eps_txt = "centralizado (sin DP)"
        else:
            eps_txt = "∞ (sin DP)"
        line = (
            f"Modelo {m_label}, protección {eps_txt}, "
            f"repetición {seed_index}/{total_seeds}: {accuracy * 100:.1f} % de aciertos"
        )
        log_lines.append(line)
        log_placeholder.markdown("  \n".join(log_lines[-15:]))

    estado_box.info(f"Entrenando… repetición 1 de {n_semillas}")
    raw_df, summary_df, elapsed = run_demo_experiments(
        n_seeds=n_semillas,
        cfg=cfg_base,
        output_dir=DEMO_DIR,
        on_run_complete=_on_run,
    )
    estado_box.empty()
    status_box.update(label=f"Entrenamiento completado en {elapsed:.1f} s", state="complete")

    st.session_state["resultados_demo"] = {
        "raw_df": raw_df,
        "summary_df": summary_df,
        "elapsed": elapsed,
        "n_seeds": n_semillas,
    }
    st.session_state["estado"] = "terminado"
    st.session_state["n_semillas_demo"] = n_semillas
    st.session_state["tiempo_demo"] = elapsed


def _render_results_block(
    summary_df: pd.DataFrame,
    raw_df: pd.DataFrame | None,
    cfg: ProjectConfig,
    key_prefix: str,
) -> None:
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
            key=f"{key_prefix}_model",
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
            key=f"{key_prefix}_part",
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


summary_path = RESULTS_DIR / "resumen.csv"
raw_path = RESULTS_DIR / "resultados_crudos.csv"
cfg = load_config(CONFIG_PATH)
summary_df = pd.read_csv(summary_path) if summary_path.exists() else None

if "estado" not in st.session_state:
    st.session_state["estado"] = "listo"
if "vista" not in st.session_state:
    st.session_state["vista"] = "demo"

# Vista de informe a pantalla completa
if st.session_state.get("vista") == "informe" and "resultados_demo" in st.session_state:
    demo = st.session_state["resultados_demo"]
    informe = build_informe(
        resultados_demo=demo,
        resultados_completos=summary_df,
        meta={"config": cfg, "config_path": CONFIG_PATH},
    )
    pdf_bytes = render_pdf(informe)
    html_bytes = render_html(informe).encode("utf-8")

    if st.session_state.pop("auto_descargar_pdf", False):
        import streamlit.components.v1 as components

        pdf_b64 = base64.b64encode(pdf_bytes).decode("ascii")
        components.html(
            f"""
            <script>
            (function() {{
                const a = document.createElement('a');
                a.href = 'data:application/pdf;base64,{pdf_b64}';
                a.download = 'informe_demo.pdf';
                document.body.appendChild(a);
                a.click();
                document.body.removeChild(a);
            }})();
            </script>
            """,
            height=0,
        )

    nav_col1, nav_col2, nav_col3 = st.columns([1, 1, 1])
    with nav_col1:
        st.button("← Volver a la demo", key="btn_volver_demo", on_click=_volver_a_demo)
    with nav_col2:
        st.download_button(
            "⬇ Descargar informe (PDF)",
            data=pdf_bytes,
            file_name="informe_demo.pdf",
            mime="application/pdf",
            type="primary",
            key="btn_descargar_pdf",
        )
    with nav_col3:
        st.download_button(
            "⬇ Descargar informe (HTML)",
            data=html_bytes,
            file_name="informe_demo.html",
            mime="text/html",
            key="btn_descargar_html",
        )
    render_streamlit(informe)
    st.stop()

# Vista principal de la demo
st.title("Aprendizaje Federado con Privacidad Diferencial en Datos de Salud")

measured_spr = read_measured_seconds_per_run(RESULTS_DIR)
if measured_spr is not None:
    cfg_for_summary = replace(
        cfg, experiment=replace(cfg.experiment, seconds_per_run=measured_spr)
    )
else:
    cfg_for_summary = cfg

default_n = min(max(len(cfg.experiment.seeds), 2), 20)
st.subheader("Control de repeticiones (semillas)")
n_semillas = st.slider(
    "Cantidad de semillas (repeticiones)",
    min_value=2,
    max_value=20,
    value=default_n,
    step=1,
    key="slider_semillas",
)

seed_summary = resumen_semillas(
    n_semillas,
    cfg_for_summary,
    resultados_previos=summary_df,
)
panel_md = format_streamlit_summary(seed_summary)
if seed_summary.etiqueta == "Confiable":
    st.success(panel_md)
elif seed_summary.etiqueta == "Orientativa":
    st.warning(panel_md)
else:
    st.info(panel_md)

with st.expander("¿Qué es una semilla?"):
    st.write(SEED_EXPLANATION)

st.caption("Cambiar este valor no ejecuta nada. Presiona el botón para entrenar.")
train_clicked = st.button(
    "▶ Entrenar desde cero",
    type="primary",
    key="btn_entrenar",
    disabled=(st.session_state.get("estado") == "entrenando"),
)

if train_clicked:
    _ejecutar_entrenamiento_demo(n_semillas, cfg)

estado_actual = st.session_state.get("estado", "listo")
if estado_actual == "terminado":
    n_done = st.session_state.get("n_semillas_demo", n_semillas)
    t_done = st.session_state.get("tiempo_demo", 0.0)
    st.write(f"**Estado:** Terminado ({n_done} repeticiones, {t_done:.1f} s)")
    if n_semillas != n_done:
        st.warning(
            f"Cambiaste el control a {n_semillas} repeticiones: los gráficos mostrados corresponden "
            f"a la ejecución anterior ({n_done} repeticiones). Presiona '▶ Entrenar desde cero' para actualizar."
        )
elif estado_actual == "entrenando":
    st.write(f"**Estado:** Entrenando… repetición 1 de {n_semillas}")
else:
    st.write("**Estado:** Listo (todavía no se ejecutó nada)")

st.divider()
st.header("Resultados de la demo interactiva")

if st.session_state.get("estado") == "terminado" and "resultados_demo" in st.session_state:
    demo = st.session_state["resultados_demo"]
    col_ok, col_btn = st.columns([3, 1])
    with col_ok:
        st.success(
            f"Entrenamiento completado en {demo['elapsed']:.1f} s "
            f"({demo['n_seeds']} repeticiones). Guardado en '{DEMO_DIR}/'."
        )
    with col_btn:
        st.button(
            "📄 Ver informe",
            type="primary",
            key="btn_informe",
            on_click=_ir_a_informe,
            use_container_width=True,
        )
    _render_results_block(demo["summary_df"], demo["raw_df"], cfg, key_prefix="demo")
else:
    st.info("Aún no hay resultados de la demo. Presiona 'Entrenar desde cero'.")

if summary_df is not None and not summary_df.empty:
    st.divider()
    st.header("Resultados completos precargados")
    raw_df = pd.read_csv(raw_path) if raw_path.exists() else None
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
    _render_results_block(summary_df, raw_df, cfg, key_prefix="precargados")
