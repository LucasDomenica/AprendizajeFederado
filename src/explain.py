"""Explicabilidad, resumen orientativo y generador único del informe completo (sin torch)."""

from __future__ import annotations

import base64
import html
import io
import math
import platform
import textwrap
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import yaml

from src.make_report_assets import (
    MODEL_LABELS,
    _partition_label,
    build_table1,
    build_table2,
)
from src.run_experiments import ProjectConfig, load_config


DEFAULT_STD_ESTIMATE = 0.02
DEFAULT_N_TEST = 114
DEFAULT_SECONDS_PER_RUN = 1.3
NOTICE_TEXT = "Test de 114 pacientes: diferencias menores a ~1 % equivalen a 1-2 pacientes."

SEED_EXPLANATION = (
    "Una semilla es un número inicial (por ejemplo, 42 o 123) que fija el azar al dividir "
    "los pacientes en entrenamiento (80 %) y evaluación (20 %), repartir los casos entre "
    "hospitales y entrenar el modelo. Usar varias semillas repite el experimento completo "
    "con distintas particiones para comprobar si los resultados son estables o fruto del azar."
)

HOW_TO_READ_CHARTS = (
    "Cada gráfico muestra una medida de calidad o privacidad en el eje vertical frente al nivel de "
    "protección, configuración o ronda de aprendizaje en el eje horizontal. En aciertos, cuanto más "
    "arriba está la curva mejor clasifica el modelo; en pacientes mal clasificados, más abajo es mejor; "
    "y en el intento de adivinanza sobre si alguien participó en el entrenamiento, estar cerca de 0,5 "
    "indica que no se puede distinguir del puro azar. Las barras o bandas sombreadas indican cuánto "
    "varía el resultado al repetir el experimento con distintas semillas."
)

LIMITATIONS_ITEMS = [
    "Conjunto de datos pequeño y público: el total de pacientes limita la potencia estadística para detectar diferencias muy pequeñas.",
    "Evaluación sobre la partición de prueba de 114 pacientes: diferencias menores a ~1 % equivalen a apenas 1 o 2 pacientes.",
    "Protección a nivel de paciente dentro de cada hospital: protege registros individuales de un nodo, pero no oculta la participación completa de un hospital entero.",
    "Alcance del ataque evaluado: se mide un ataque basado en umbral de pérdida por paciente más modelos sombra (shadow models) simples; ataques de reconstrucción de gradientes individuales quedan fuera de alcance.",
    "Proyecto académico no clínico: los resultados ilustran compromisos entre utilidad y privacidad diferencial y no constituyen una herramienta de diagnóstico médico.",
    "Simulación en un solo equipo: se ejecuta localmente sin latencia real de red, caídas de conexión ni asincronía entre hospitales.",
]

GLOSSARY_ITEMS = [
    ("ε (épsilon)", "Presupuesto de privacidad diferencial. Cuanto menor es ε, más ruido se agrega y mayor es la protección de cada paciente."),
    ("δ (delta)", "Probabilidad residual muy pequeña de que la garantía de privacidad ε se exceda en un caso extremo."),
    ("Semilla", "Número inicial que fija el azar de la división de datos y del entrenamiento para poder repetir o comparar corridas."),
    ("FedAvg (Promediado Federado)", "Método donde cada hospital entrena con sus propios datos y solo envía actualizaciones del modelo al servidor para promediarlas, sin compartir historias clínicas."),
    ("DP-SGD (Descenso de Gradiente Estocástico con Privacidad Diferencial)", "Variante del entrenamiento que recorta la influencia de cada paciente individual y suma ruido calibrado antes de compartir actualizaciones."),
    ("IID / No-IID", "Partición homogénea (IID), donde todos los hospitales tienen proporciones similares de casos, frente a partición heterogénea (No-IID), donde unos hospitales ven más casos benignos o malignos que otros."),
    ("Accuracy (tasa de aciertos)", "Proporción de pacientes correctamente clasificados en el conjunto de evaluación."),
    ("F1", "Media armónica entre precisión y sensibilidad; resume el equilibrio entre falsos positivos y falsos negativos."),
    ("ROC-AUC (área bajo la curva ROC)", "Capacidad del modelo para ordenar correctamente casos malignos frente a benignos en todos los umbrales posibles (1,0 es perfecto y 0,5 es azar)."),
    ("MIA (Ataque de Inferencia de Pertenencia)", "Prueba en la que un atacante intenta adivinar si un paciente formó parte del conjunto usado para entrenar el modelo (0,5 significa que no logra adivinar mejor que una moneda)."),
    ("σ (sigma, multiplicador de ruido)", "Intensidad del ruido gaussiano agregado en cada paso de entrenamiento para cumplir con el presupuesto ε."),
]


@dataclass(frozen=True)
class SeedSummary:
    n: int
    etiqueta: str
    color: str
    n_configuraciones: int
    segundos_por_corrida: float
    tiempo_segundos: float
    tiempo_minutos: float
    tarda_varios_minutos: bool
    que_vas_a_ver: str
    error_margen_pct: int | None
    texto_precision_variacion: str
    desviacion: float
    desviacion_es_estimacion: bool
    d_proporcion: float
    d_puntos: float
    pacientes_detectables: int
    n_test: int
    texto_diferencia_detectable: str
    recomendacion: str


def read_measured_seconds_per_run(results_dir: Path) -> float | None:
    """Lee segundos por corrida medidos desde entorno.txt si existe."""
    env_path = Path(results_dir) / "entorno.txt"
    if not env_path.exists():
        return None
    for line in env_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("Segundos por corrida:"):
            try:
                return float(line.split(":", 1)[1].strip())
            except ValueError:
                return None
    return None


def _extract_config_info(config: Any) -> tuple[int, float, int]:
    """Obtiene (n_configuraciones, segundos_por_corrida, n_test) desde dict, dataclass o Path."""
    if isinstance(config, (str, Path)):
        with Path(config).open("r", encoding="utf-8") as fh:
            config = yaml.safe_load(fh)

    if isinstance(config, dict):
        if "n_configuraciones" in config:
            n_configs = int(config["n_configuraciones"])
        else:
            models = config.get("models", ["logreg", "mlp"])
            partitions = config.get("federated", {}).get("partitions", ["iid", "non_iid"])
            epsilons = config.get("privacy", {}).get("target_epsilons", [0.5, 1.0, 2.0, 5.0, 10.0, 20.0])
            n_configs = len(models) * (1 + len(partitions) * (1 + len(epsilons)))

        exp_cfg = config.get("experiment", {})
        sec_per_run = float(
            config.get(
                "segundos_por_corrida",
                exp_cfg.get("seconds_per_run", DEFAULT_SECONDS_PER_RUN),
            )
        )
        n_test = int(config.get("n_test", DEFAULT_N_TEST))
        return n_configs, sec_per_run, n_test

    models = getattr(config, "models", ("logreg", "mlp"))
    fed = getattr(config, "federated", None)
    priv = getattr(config, "privacy", None)
    exp = getattr(config, "experiment", None)

    partitions = getattr(fed, "partitions", ("iid", "non_iid")) if fed is not None else ("iid", "non_iid")
    epsilons = getattr(priv, "target_epsilons", (0.5, 1.0, 2.0, 5.0, 10.0, 20.0)) if priv is not None else (0.5, 1.0, 2.0, 5.0, 10.0, 20.0)
    n_configs = len(models) * (1 + len(partitions) * (1 + len(epsilons)))
    sec_per_run = float(getattr(exp, "seconds_per_run", DEFAULT_SECONDS_PER_RUN)) if exp is not None else DEFAULT_SECONDS_PER_RUN
    n_test = int(getattr(config, "n_test", DEFAULT_N_TEST))
    return n_configs, sec_per_run, n_test


def _extract_deviation_and_ntest(
    resultados_previos: pd.DataFrame | Path | str | None,
    default_n_test: int,
) -> tuple[float, bool, int]:
    """Obtiene mediana de accuracy_std y n_test desde resumen.csv; si falta, usa 0.02 (estimación)."""
    df: pd.DataFrame | None = None
    if isinstance(resultados_previos, pd.DataFrame):
        df = resultados_previos
    elif isinstance(resultados_previos, (str, Path)):
        path = Path(resultados_previos)
        if path.exists():
            df = pd.read_csv(path)

    if df is None or df.empty or "accuracy_std" not in df.columns:
        return DEFAULT_STD_ESTIMATE, True, default_n_test

    stds = pd.to_numeric(df["accuracy_std"], errors="coerce").dropna()
    if stds.empty:
        return DEFAULT_STD_ESTIMATE, True, default_n_test

    median_std = float(stds.median())
    n_test = default_n_test
    if "n_test" in df.columns:
        n_test_vals = pd.to_numeric(df["n_test"], errors="coerce").dropna()
        if not n_test_vals.empty:
            n_test = int(round(float(n_test_vals.iloc[0])))

    return median_std, False, n_test


def resumen_semillas(
    n: int,
    config: Any,
    resultados_previos: pd.DataFrame | Path | str | None = None,
) -> SeedSummary:
    """Calcula el resumen orientativo para N repeticiones (semillas)."""
    n_int = max(1, int(n))
    n_configuraciones, segundos_por_corrida, default_n_test = _extract_config_info(config)
    desviacion, es_estimacion, n_test = _extract_deviation_and_ntest(
        resultados_previos, default_n_test
    )

    if n_int <= 4:
        etiqueta = "Vista rápida"
        color = "gris"
    elif n_int <= 9:
        etiqueta = "Orientativa"
        color = "ámbar"
    else:
        etiqueta = "Confiable"
        color = "verde"

    tiempo_segundos = float(n_int) * float(n_configuraciones) * float(segundos_por_corrida)
    tiempo_minutos = tiempo_segundos / 60.0
    tarda_varios_minutos = tiempo_segundos > 120.0

    if n_int < 5:
        que_vas_a_ver = "rangos entre repeticiones"
        error_margen_pct = None
        texto_precision_variacion = (
            "Con tan pocas repeticiones no se puede medir bien cuánto varía el resultado."
        )
    else:
        que_vas_a_ver = "promedio con margen de variación"
        error_margen_pct = round(100.0 / math.sqrt(2.0 * (n_int - 1)))
        texto_precision_variacion = (
            f"El margen de variación tiene un error de ~{error_margen_pct} %."
        )

    d_proporcion = 2.8 * desviacion * math.sqrt(2.0 / n_int)
    d_puntos = d_proporcion * 100.0
    pacientes_detectables = max(1, round(d_proporcion * n_test))

    sufijo_est = " (estimación)" if es_estimacion else ""
    texto_diferencia_detectable = (
        f"Con {n_int} repeticiones solo se pueden distinguir de la casualidad diferencias "
        f"de al menos ~{d_puntos:.1f} puntos de aciertos "
        f"(≈ {pacientes_detectables} pacientes de cada {n_test}){sufijo_est}."
    )

    if n_int >= 10:
        recomendacion = (
            "Cantidad recomendada: sirve tanto para ver tendencias como para comparar diferencias pequeñas."
        )
    else:
        recomendacion = (
            "Para ver rápido cómo funciona: sirve. Para comparar diferencias pequeñas: usa 10 o más."
        )

    return SeedSummary(
        n=n_int,
        etiqueta=etiqueta,
        color=color,
        n_configuraciones=n_configuraciones,
        segundos_por_corrida=segundos_por_corrida,
        tiempo_segundos=tiempo_segundos,
        tiempo_minutos=tiempo_minutos,
        tarda_varios_minutos=tarda_varios_minutos,
        que_vas_a_ver=que_vas_a_ver,
        error_margen_pct=error_margen_pct,
        texto_precision_variacion=texto_precision_variacion,
        desviacion=desviacion,
        desviacion_es_estimacion=es_estimacion,
        d_proporcion=d_proporcion,
        d_puntos=d_puntos,
        pacientes_detectables=pacientes_detectables,
        n_test=n_test,
        texto_diferencia_detectable=texto_diferencia_detectable,
        recomendacion=recomendacion,
    )


def format_console_summary(summary: SeedSummary) -> str:
    """Devuelve el bloque compacto de 6 líneas para consola."""
    tarda_nota = " Esto puede tardar varios minutos." if summary.tarda_varios_minutos else ""
    est_nota = " [estimación]" if summary.desviacion_es_estimacion else ""
    if summary.error_margen_pct is not None:
        linea_ver = f"  Verás: {summary.que_vas_a_ver} (error del margen ~{summary.error_margen_pct} %)"
    else:
        linea_ver = f"  Verás: {summary.que_vas_a_ver} — {summary.texto_precision_variacion}"

    lines = [
        "Resumen orientativo:",
        f"  Confianza: {summary.etiqueta} ({summary.color})",
        (
            f"  Tiempo estimado: {summary.tiempo_segundos:.0f} s (≈ {summary.tiempo_minutos:.1f} min) "
            f"({summary.n_configuraciones} configuraciones × {summary.n} repeticiones × ~{summary.segundos_por_corrida:g} s).{tarda_nota}"
        ),
        linea_ver,
        (
            f"  Diferencias detectables: de al menos ~{summary.d_puntos:.1f} puntos de aciertos "
            f"(≈ {summary.pacientes_detectables} pacientes de cada {summary.n_test}){est_nota}"
        ),
        f"  Consejo: {summary.recomendacion}",
    ]
    return "\n".join(lines)


def format_streamlit_summary(summary: SeedSummary) -> str:
    """Devuelve un bloque compacto de máximo 5 líneas con cifras en negrita."""
    tarda_nota = " Esto puede tardar varios minutos." if summary.tarda_varios_minutos else ""
    est_nota = " (estimación)" if summary.desviacion_es_estimacion else ""
    if summary.error_margen_pct is not None:
        linea_ver = (
            f"**Verás:** {summary.que_vas_a_ver} "
            f"(el margen de variación tiene un error de **~{summary.error_margen_pct} %**)"
        )
    else:
        linea_ver = f"**Verás:** {summary.que_vas_a_ver} — {summary.texto_precision_variacion}"

    lines = [
        f"**Confianza:** {summary.etiqueta}",
        (
            f"**Tiempo estimado:** **{summary.tiempo_segundos:.0f} s** (**≈ {summary.tiempo_minutos:.1f} min**) "
            f"({summary.n_configuraciones} configuraciones × **{summary.n}** repeticiones × ~{summary.segundos_por_corrida:g} s).{tarda_nota}"
        ),
        linea_ver,
        (
            f"**Diferencias detectables:** con **{summary.n}** repeticiones, desde **~{summary.d_puntos:.1f}** puntos de aciertos "
            f"(**≈ {summary.pacientes_detectables}** pacientes de cada **{summary.n_test}**){est_nota}"
        ),
        f"**Consejo:** {summary.recomendacion}",
    ]
    return "  \n".join(lines)


# ---------------------------------------------------------------------------
# Construcción y renderizado del informe completo (Streamlit + HTML offline)
# ---------------------------------------------------------------------------

def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return default if math.isnan(f) else f
    except (TypeError, ValueError):
        return default


def _fig_to_base64(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def _eps_sort_key(val: float) -> float:
    return 1e9 if np.isinf(val) else float(val)


def _eps_label(val: float) -> str:
    return "Sin DP (∞)" if np.isinf(val) else f"ε={val:g}"


def _unpack_results(source: Any) -> tuple[pd.DataFrame | None, pd.DataFrame | None, dict[str, Any]]:
    if source is None:
        return None, None, {}
    if isinstance(source, dict):
        return source.get("summary_df"), source.get("raw_df"), {
            k: v for k, v in source.items() if k not in ("summary_df", "raw_df")
        }
    if isinstance(source, pd.DataFrame):
        return source, None, {}
    if isinstance(source, (str, Path)):
        base = Path(source)
        sum_p = base / "resumen.csv" if base.is_dir() else base
        raw_p = (base / "resultados_crudos.csv") if base.is_dir() else (base.parent / "resultados_crudos.csv")
        sum_df = pd.read_csv(sum_p) if sum_p.exists() else None
        raw_df = pd.read_csv(raw_p) if raw_p.exists() else None
        return sum_df, raw_df, {}
    return None, None, {}


def _range_for_config(
    summary_row: pd.Series,
    raw_df: pd.DataFrame | None,
    metric: str,
) -> tuple[float, float]:
    """Devuelve rango [min, max] para N<5 usando raw_df si existe, o [mean-std, mean+std]."""
    if raw_df is not None and not raw_df.empty and "config_id" in raw_df.columns:
        sub = raw_df[raw_df["config_id"] == summary_row["config_id"]]
        if "is_final_round" in sub.columns:
            sub = sub[sub["is_final_round"]]
        if metric in sub.columns and not sub.empty:
            vals = pd.to_numeric(sub[metric], errors="coerce").dropna()
            if not vals.empty:
                return float(vals.min()), float(vals.max())
    m = _safe_float(summary_row.get(f"{metric}_mean"), 0.0)
    s = _safe_float(summary_row.get(f"{metric}_std"), 0.0)
    return m - s, m + s


def _honest_compare(
    row_a: pd.Series,
    row_b: pd.Series,
    raw_df: pd.DataFrame | None,
    metric: str,
    n_seeds: int,
    label_a: str,
    label_b: str,
    n_test: int,
    higher_is_better: bool = True,
) -> tuple[str, bool, str | None]:
    """Compara dos configuraciones con honestidad estadística según N.

    Devuelve (frase, es_concluyente, ganador_label).
    """
    ma = _safe_float(row_a.get(f"{metric}_mean"), 0.0)
    mb = _safe_float(row_b.get(f"{metric}_mean"), 0.0)
    pa = ma * n_test
    pb = mb * n_test

    if n_seeds < 5:
        ra = _range_for_config(row_a, raw_df, metric)
        rb = _range_for_config(row_b, raw_df, metric)
        overlaps = max(ra[0], rb[0]) <= min(ra[1], rb[1])
        ra_txt = f"{ra[0] * n_test:.1f}–{ra[1] * n_test:.1f}"
        rb_txt = f"{rb[0] * n_test:.1f}–{rb[1] * n_test:.1f}"
        if overlaps:
            return (
                f"Con {n_seeds} repeticiones, los rangos de {label_a} ({ra_txt} de {n_test} pacientes) "
                f"y {label_b} ({rb_txt} de {n_test}) se solapan, por lo que no se puede afirmar cuál es superior.",
                False,
                None,
            )
        a_better = (ra[0] > rb[1]) if higher_is_better else (ra[1] < rb[0])
        winner = label_a if a_better else label_b
        loser = label_b if a_better else label_a
        return (
            f"Aun con {n_seeds} repeticiones, los rangos no se solapan: {winner} ({ra_txt if a_better else rb_txt} de {n_test}) "
            f"muestra mejor resultado que {loser} ({rb_txt if a_better else ra_txt} de {n_test}).",
            True,
            winner,
        )

    sa = _safe_float(row_a.get(f"{metric}_std"), 0.0)
    sb = _safe_float(row_b.get(f"{metric}_std"), 0.0)
    se_comb = math.sqrt((sa ** 2 + sb ** 2) / max(1, n_seeds))
    diff = ma - mb
    if abs(diff) > 2.0 * se_comb:
        a_better = (diff > 0.0 and higher_is_better) or (diff < 0.0 and not higher_is_better)
        winner = label_a if a_better else label_b
        loser = label_b if a_better else label_a
        diff_pts = abs(diff) * 100.0
        diff_pac = abs(pa - pb)
        return (
            f"{winner} supera a {loser} por {diff_pts:.1f} puntos ({diff_pac:.1f} pacientes de {n_test}), "
            f"superando el margen de 2 errores estándar.",
            True,
            winner,
        )
    return (
        f"No hay diferencia estadísticamente concluyente entre {label_a} ({pa:.1f}/{n_test}) "
        f"y {label_b} ({pb:.1f}/{n_test}) dentro de 2 errores estándar.",
        False,
        None,
    )


def _chart_accuracy_vs_eps(
    summary_df: pd.DataFrame,
    raw_df: pd.DataFrame | None,
    n_seeds: int,
    n_test: int,
) -> str:
    fed_df = summary_df[summary_df["scheme"].isin(["fedavg", "fedavg_dp"])].copy()
    fig, ax = plt.subplots(figsize=(9.5, 4.4))

    if fed_df.empty:
        ax.text(0.5, 0.5, "Sin datos federados disponibles", ha="center", va="center")
        return _fig_to_base64(fig)

    fed_df["eps_order"] = fed_df["target_epsilon"].astype(float).map(_eps_sort_key)
    for (model_key, part_key), grp in fed_df.groupby(["model", "partition"], sort=False):
        grp = grp.sort_values("eps_order")
        x = np.arange(len(grp))
        labels = [_eps_label(float(e)) for e in grp["target_epsilon"]]
        y_pac = grp["accuracy_mean"].astype(float).to_numpy() * n_test
        if n_seeds < 5:
            mins, maxs = [], []
            for _, row in grp.iterrows():
                lo, hi = _range_for_config(row, raw_df, "accuracy")
                mins.append(lo * n_test)
                maxs.append(hi * n_test)
            yerr = np.vstack([np.maximum(0.0, y_pac - np.array(mins)), np.maximum(0.0, np.array(maxs) - y_pac)])
        else:
            yerr = grp["accuracy_std"].fillna(0.0).astype(float).to_numpy() * n_test
        lbl = f"{MODEL_LABELS.get(model_key, model_key)} ({'Homogénea' if part_key == 'iid' else 'Heterogénea'})"
        ax.errorbar(x, y_pac, yerr=yerr, marker="o", capsize=4, linewidth=1.8, label=lbl)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)

    cent_df = summary_df[summary_df["scheme"] == "centralized"]
    for _, crow in cent_df.iterrows():
        c_pac = _safe_float(crow.get("accuracy_mean"), 0.0) * n_test
        m_lbl = MODEL_LABELS.get(str(crow["model"]), str(crow["model"]))
        ax.axhline(c_pac, linestyle="--", linewidth=1.2, alpha=0.75, label=f"Centralizado ({m_lbl})")

    ax.set_title(f"Pacientes bien clasificados (de {n_test}) según nivel de protección (ε)", fontweight="bold")
    ax.set_xlabel("Nivel de protección: menor ε = más protección / mayor ε = menos protección")
    ax.set_ylabel(f"Pacientes correctos (de {n_test})")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    return _fig_to_base64(fig)


def _chart_round_evolution(raw_df: pd.DataFrame | None, n_test: int) -> str | None:
    if raw_df is None or raw_df.empty or "round" not in raw_df.columns:
        return None
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    grouped = raw_df.groupby(["scheme", "target_epsilon", "round"], as_index=False)["accuracy"].mean()
    for (scheme, eps), grp in grouped.groupby(["scheme", "target_epsilon"], sort=False):
        grp = grp.sort_values("round")
        eps_val = float(eps)
        if scheme == "centralized":
            lbl = "Todos los datos juntos (Centralizado)"
        elif scheme == "fedavg":
            lbl = "Hospitales sin privacidad extra (FedAvg)"
        else:
            lbl = f"Hospitales con protección ε={eps_val:g}"
        ax.plot(grp["round"], grp["accuracy"] * n_test, linewidth=1.7, label=lbl)

    ax.set_title("Evolución del aprendizaje ronda a ronda", fontweight="bold")
    ax.set_xlabel("Ronda de entrenamiento")
    ax.set_ylabel(f"Pacientes bien clasificados (de {n_test})")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    return _fig_to_base64(fig)


def _chart_misclassified(summary_df: pd.DataFrame, raw_df: pd.DataFrame | None, n_seeds: int, n_test: int) -> str:
    df = summary_df.copy()
    labels: list[str] = []
    errors: list[float] = []
    err_lo: list[float] = []
    err_hi: list[float] = []

    for _, row in df.iterrows():
        m_lbl = "Reg. Log." if row["model"] == "logreg" else "Red Neuronal"
        part = "Central" if row["partition"] == "centralized" else ("IID" if row["partition"] == "iid" else "No-IID")
        eps_val = float(row["target_epsilon"])
        eps_txt = "" if row["scheme"] == "centralized" else (" sin DP" if np.isinf(eps_val) else f" ε={eps_val:g}")
        labels.append(f"{m_lbl} · {part}{eps_txt}")

        acc = _safe_float(row.get("accuracy_mean"), 0.0)
        err_mean = (1.0 - acc) * n_test
        errors.append(err_mean)
        if n_seeds < 5:
            lo_acc, hi_acc = _range_for_config(row, raw_df, "accuracy")
            lo_err = (1.0 - hi_acc) * n_test
            hi_err = (1.0 - lo_acc) * n_test
            err_lo.append(max(0.0, err_mean - lo_err))
            err_hi.append(max(0.0, hi_err - err_mean))
        else:
            sd_err = _safe_float(row.get("accuracy_std"), 0.0) * n_test
            err_lo.append(sd_err)
            err_hi.append(sd_err)

    fig_h = max(4.2, 0.28 * len(labels))
    fig, ax = plt.subplots(figsize=(9.5, fig_h))
    y_pos = np.arange(len(labels))
    ax.barh(y_pos, errors, xerr=np.vstack([err_lo, err_hi]), color="#f97316", alpha=0.85, capsize=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_title(f"Pacientes mal clasificados (de {n_test}) por configuración", fontweight="bold")
    ax.set_xlabel(f"Pacientes con error (de {n_test})")
    ax.grid(True, axis="x", linestyle=":", alpha=0.5)
    fig.tight_layout()
    return _fig_to_base64(fig)


def _chart_mia_attack(summary_df: pd.DataFrame, n_seeds: int) -> str:
    df = summary_df[summary_df["scheme"].isin(["fedavg", "fedavg_dp"])].copy()
    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    if df.empty or "mia_auc_mean" not in df.columns:
        ax.text(0.5, 0.5, "Sin datos de ataque de pertenencia disponibles", ha="center", va="center")
        return _fig_to_base64(fig)

    df["eps_order"] = df["target_epsilon"].astype(float).map(_eps_sort_key)
    for (model_key, part_key), grp in df.groupby(["model", "partition"], sort=False):
        grp = grp.sort_values("eps_order")
        x = np.arange(len(grp))
        labels = [_eps_label(float(e)) for e in grp["target_epsilon"]]
        y = grp["mia_auc_mean"].astype(float).to_numpy()
        if "mia_auc_ci_low_mean" in grp and "mia_auc_ci_high_mean" in grp and not grp["mia_auc_ci_low_mean"].isna().all():
            lo_vals = grp["mia_auc_ci_low_mean"].fillna(grp["mia_auc_mean"]).astype(float).to_numpy()
            hi_vals = grp["mia_auc_ci_high_mean"].fillna(grp["mia_auc_mean"]).astype(float).to_numpy()
            lo = np.maximum(0.0, y - lo_vals)
            hi = np.maximum(0.0, hi_vals - y)
            yerr = np.vstack([lo, hi])
        else:
            yerr = grp["mia_auc_std"].fillna(0.0).astype(float).to_numpy()
        lbl = f"{MODEL_LABELS.get(model_key, model_key)} ({'Homogénea' if part_key == 'iid' else 'Heterogénea'})"
        ax.errorbar(x, y, yerr=yerr, marker="s", capsize=4, linewidth=1.7, label=lbl)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)

    ax.axhline(0.5, color="#dc2626", linestyle="--", linewidth=1.6, label="Azar puro (0,50 = no se puede adivinar)")
    ax.set_ylim(0.38, 0.68)
    ax.set_title("Intento de adivinar si un paciente estuvo en el entrenamiento", fontweight="bold")
    ax.set_xlabel("Nivel de protección (ε)")
    ax.set_ylabel("Éxito del atacante (0,5 = azar)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    return _fig_to_base64(fig)


def _build_simple_table(summary_df: pd.DataFrame, dirichlet_alpha: float, n_test: int) -> pd.DataFrame:
    rows: list[dict[str, str]] = []
    for _, r in summary_df.iterrows():
        model = "Regresión Logística" if r["model"] == "logreg" else "Red Neuronal"
        scheme = str(r["scheme"])
        eps_val = float(r["target_epsilon"])
        if scheme == "centralized":
            esquema_txt = "Todos los datos juntos"
            prot_txt = "No aplica"
        elif scheme == "fedavg":
            esquema_txt = "Hospitales sin privacidad extra"
            prot_txt = "Sin protección adicional"
        else:
            esquema_txt = "Hospitales con privacidad diferencial"
            prot_txt = f"Presupuesto {eps_val:g}"

        part = str(r["partition"])
        if part == "centralized":
            part_txt = "Centralizada"
        elif part == "iid":
            part_txt = "Reparto homogéneo"
        else:
            part_txt = f"Reparto heterogéneo (α={dirichlet_alpha:g})"

        acc = _safe_float(r.get("accuracy_mean"), 0.0)
        ok_pac = acc * n_test
        err_pac = (1.0 - acc) * n_test
        mia = _safe_float(r.get("mia_auc_mean"), float("nan"))
        mia_txt = "No disponible" if math.isnan(mia) else f"{mia:.3f}"

        rows.append(
            {
                "Modelo": model,
                "Forma de entrenar": esquema_txt,
                "Reparto entre hospitales": part_txt,
                "Nivel de protección": prot_txt,
                f"Aciertos (de {n_test} pacientes)": f"{ok_pac:.1f} ({acc * 100:.1f} %)",
                f"Errores (de {n_test} pacientes)": f"{err_pac:.1f}",
                "Éxito al adivinar participación (0,5 = azar)": mia_txt,
            }
        )
    return pd.DataFrame(rows)


def _build_comparison_table(
    demo_df: pd.DataFrame,
    full_df: pd.DataFrame | None,
    n_test: int,
) -> pd.DataFrame | None:
    if full_df is None or full_df.empty or demo_df.empty:
        return None
    merged = demo_df.merge(
        full_df,
        on="config_id",
        suffixes=("_demo", "_full"),
        how="inner",
    )
    if merged.empty:
        return None

    rows: list[dict[str, str]] = []
    for _, r in merged.iterrows():
        acc_d = _safe_float(r.get("accuracy_mean_demo"), 0.0)
        acc_f = _safe_float(r.get("accuracy_mean_full"), 0.0)
        diff_pts = (acc_d - acc_f) * 100.0
        n_d = int(_safe_float(r.get("n_seeds_demo"), 0))
        n_f = int(_safe_float(r.get("n_seeds_full"), 0))
        rows.append(
            {
                "Configuración": str(r["config_id"]),
                f"Demo ({n_d} rep.) aciertos": f"{acc_d * 100:.1f} % ({acc_d * n_test:.1f}/{n_test})",
                f"Informe completo ({n_f} rep.) aciertos": f"{acc_f * 100:.1f} % ({acc_f * n_test:.1f}/{n_test})",
                "Diferencia (puntos)": f"{diff_pts:+.2f}",
            }
        )
    return pd.DataFrame(rows)


def build_informe(
    resultados_demo: Any,
    resultados_completos: Any = None,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construye la estructura completa del informe (secciones a-h) sin duplicar lógica."""
    meta = dict(meta or {})
    demo_df, demo_raw, demo_meta = _unpack_results(resultados_demo)
    full_df, _, _ = _unpack_results(resultados_completos)
    merged_meta = {**demo_meta, **meta}

    if demo_df is None or demo_df.empty:
        raise ValueError("No hay resultados disponibles para construir el informe.")

    config_path = Path(merged_meta.get("config_path", "config.yaml"))
    cfg: ProjectConfig = (
        merged_meta["config"]
        if isinstance(merged_meta.get("config"), ProjectConfig)
        else load_config(config_path)
    )

    n_seeds = int(
        merged_meta.get(
            "n_seeds",
            demo_df["n_seeds"].max() if "n_seeds" in demo_df.columns else len(cfg.experiment.seeds),
        )
    )
    n_train = int(demo_df["n_train"].iloc[0]) if "n_train" in demo_df.columns else 455
    n_test = int(demo_df["n_test"].iloc[0]) if "n_test" in demo_df.columns else DEFAULT_N_TEST
    n_total = n_train + n_test
    n_configs = int(len(demo_df))
    elapsed = merged_meta.get("elapsed")
    tiempo_str = f"{float(elapsed):.1f} s" if elapsed is not None else "no registrado"
    equipo = str(merged_meta.get("device_label", f"CPU ({platform.processor() or platform.machine()})"))
    fecha_hora = str(merged_meta.get("timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S")))

    # --- a) 4 tarjetas con semáforo generadas por reglas ---
    tarjetas: list[dict[str, str]] = []
    try:
        row_cent = demo_df[(demo_df["model"] == "logreg") & (demo_df["scheme"] == "centralized")].iloc[0]
        row_fed = demo_df[(demo_df["model"] == "logreg") & (demo_df["scheme"] == "fedavg") & (demo_df["partition"] == "iid")].iloc[0]
        msg_1, concl_1, _ = _honest_compare(
            row_cent, row_fed, demo_raw, "accuracy", n_seeds,
            "juntar todos los datos", "entrenar sin juntar datos", n_test,
        )
        diff_1 = abs(_safe_float(row_cent["accuracy_mean"]) - _safe_float(row_fed["accuracy_mean"])) * 100.0
        sem_1 = "verde" if (not concl_1 or diff_1 < 2.0) else "ámbar"
        resp_1 = msg_1
    except Exception:
        sem_1 = "gris"
        resp_1 = "Faltan configuraciones centrales o federadas para comparar en esta ejecución."
    tarjetas.append({
        "pregunta": "¿Entrenar sin juntar datos pierde precisión?",
        "semaforo": sem_1,
        "respuesta": resp_1,
    })

    # Tarjeta 2: costo de privacidad
    dp_rows = demo_df[(demo_df["scheme"] == "fedavg_dp") & (demo_df["partition"] == "iid")].copy()
    fed_rows = demo_df[(demo_df["scheme"] == "fedavg") & (demo_df["partition"] == "iid")]
    if not dp_rows.empty and not fed_rows.empty:
        dp_rows = dp_rows.sort_values("target_epsilon")
        strict_dp = dp_rows.iloc[0]
        base_fed = fed_rows.iloc[0]
        eps_strict = float(strict_dp["target_epsilon"])
        acc_fed = _safe_float(base_fed["accuracy_mean"])
        acc_dp = _safe_float(strict_dp["accuracy_mean"])
        drop_pts = (acc_fed - acc_dp) * 100.0
        drop_pac = (acc_fed - acc_dp) * n_test
        msg_2, concl_2, _ = _honest_compare(
            base_fed, strict_dp, demo_raw, "accuracy", n_seeds,
            "sin privacidad extra", f"protección estricta (ε={eps_strict:g})", n_test,
        )
        sem_2 = "verde" if abs(drop_pts) < 2.0 else ("ámbar" if abs(drop_pts) < 6.0 else "rojo")
        resp_2 = (
            f"Con protección estricta (ε={eps_strict:g}), la diferencia observada es de {drop_pts:.1f} puntos "
            f"({drop_pac:.1f} pacientes de {n_test}). {msg_2}"
        )
    else:
        sem_2 = "gris"
        resp_2 = "No se ejecutaron suficientes niveles de protección para medir el costo."
    tarjetas.append({
        "pregunta": "¿Cuánto cuesta proteger la privacidad?",
        "semaforo": sem_2,
        "respuesta": resp_2,
    })

    # Tarjeta 3: qué modelo aguanta mejor
    logreg_dp = demo_df[(demo_df["model"] == "logreg") & (demo_df["scheme"] == "fedavg_dp")].sort_values("target_epsilon")
    mlp_dp = demo_df[(demo_df["model"] == "mlp") & (demo_df["scheme"] == "fedavg_dp")].sort_values("target_epsilon")
    if not logreg_dp.empty and not mlp_dp.empty:
        r_lr = logreg_dp.iloc[0]
        r_mlp = mlp_dp.iloc[0]
        msg_3, concl_3, winner_3 = _honest_compare(
            r_lr, r_mlp, demo_raw, "accuracy", n_seeds,
            "Regresión Logística", "Red Neuronal", n_test,
        )
        sem_3 = "verde" if concl_3 else "ámbar"
        resp_3 = msg_3
    else:
        sem_3 = "gris"
        resp_3 = "Se necesitan ambos modelos con privacidad diferencial para compararlos."
    tarjetas.append({
        "pregunta": "¿Qué modelo aguanta mejor la protección?",
        "semaforo": sem_3,
        "respuesta": resp_3,
    })

    # Tarjeta 4: ataque de adivinanza (MIA)
    mia_vals = pd.to_numeric(demo_df.get("mia_auc_mean"), errors="coerce").dropna() if "mia_auc_mean" in demo_df.columns else pd.Series(dtype=float)
    if mia_vals.empty:
        sem_4 = "gris"
        resp_4 = "No hay mediciones del intento de adivinanza en esta ejecución."
    else:
        max_mia = float(mia_vals.max())
        min_mia = float(mia_vals.min())
        any_dist = False
        if n_seeds >= 5 and "mia_auc_ci_low_mean" in demo_df.columns and "mia_auc_ci_high_mean" in demo_df.columns:
            for _, r in demo_df.iterrows():
                lo = _safe_float(r.get("mia_auc_ci_low_mean"), float("nan"))
                hi = _safe_float(r.get("mia_auc_ci_high_mean"), float("nan"))
                if not math.isnan(lo) and not math.isnan(hi) and ((lo > 0.5) or (hi < 0.5)):
                    any_dist = True
        if any_dist:
            sem_4 = "rojo"
            resp_4 = f"En al menos una configuración el atacante superó el azar (máximo {max_mia:.3f} frente a 0,500)."
        else:
            sem_4 = "verde"
            nota_n = " (con pocas repeticiones faltan intervalos completos)" if n_seeds < 5 else ""
            resp_4 = (
                f"El éxito del atacante quedó entre {min_mia:.3f} y {max_mia:.3f}, cercano a 0,500 "
                f"(equivalente a tirar una moneda){nota_n}."
            )
    tarjetas.append({
        "pregunta": "¿Se pudo adivinar quién estaba en el entrenamiento?",
        "semaforo": sem_4,
        "respuesta": resp_4,
    })

    # --- b) Qué hicimos en esta ejecución ---
    que_hicimos = {
        "dataset": f"Conjunto de cáncer de mama con {n_total} pacientes ({n_train} para entrenar y {n_test} reservados para evaluar).",
        "esquemas": (
            "Imagina 5 hospitales que quieren entrenar juntos un modelo diagnóstico: "
            "(1) Todos los datos juntos (Centralizado, un solo repositorio); "
            "(2) Hospitales sin juntar datos (Promediado Federado sin privacidad extra: cada hospital entrena y solo comparte ajustes del modelo); "
            "(3) Hospitales con protección matemática (Promediado Federado con Privacidad Diferencial: recorta la huella de cada paciente y suma ruido calibrado)."
        ),
        "repeticiones": f"{n_seeds} repeticiones o semillas ({SEED_EXPLANATION})",
        "configuraciones": f"{n_configs} configuraciones distintas entrenadas en {n_seeds} repeticiones ({n_configs * n_seeds} corridas totales).",
        "tiempo_total": tiempo_str,
        "equipo": equipo,
        "fecha_hora": fecha_hora,
    }

    # --- d) 4 secciones de gráficos con formato fijo de 5 bloques ---
    variacion_desc = (
        "el rango mínimo-máximo entre las repeticiones"
        if n_seeds < 5
        else "la desviación estándar entre repeticiones"
    )
    img1 = _chart_accuracy_vs_eps(demo_df, demo_raw, n_seeds, n_test)
    img2 = _chart_round_evolution(demo_raw, n_test)
    img3 = _chart_misclassified(demo_df, demo_raw, n_seeds, n_test)
    img4 = _chart_mia_attack(demo_df, n_seeds)

    # Narrativa basada en datos para cada gráfico
    best_row = demo_df.loc[demo_df["accuracy_mean"].astype(float).idxmax()]
    worst_row = demo_df.loc[demo_df["accuracy_mean"].astype(float).idxmin()]
    best_pac = _safe_float(best_row["accuracy_mean"]) * n_test
    worst_pac = _safe_float(worst_row["accuracy_mean"]) * n_test
    best_err = (1.0 - _safe_float(best_row["accuracy_mean"])) * n_test
    worst_err = (1.0 - _safe_float(worst_row["accuracy_mean"])) * n_test

    g1_msg, _, _ = (
        _honest_compare(
            best_row, worst_row, demo_raw, "accuracy", n_seeds,
            str(best_row["config_id"]), str(worst_row["config_id"]), n_test,
        )
        if str(best_row["config_id"]) != str(worst_row["config_id"])
        else ("Solo se ejecutó una configuración.", False, None)
    )

    if img2 is not None and demo_raw is not None and "round" in demo_raw.columns:
        r_min = int(demo_raw["round"].min())
        r_max = int(demo_raw["round"].max())
        acc_start = _safe_float(demo_raw[demo_raw["round"] == r_min]["accuracy"].mean()) * n_test
        acc_end = _safe_float(demo_raw[demo_raw["round"] == r_max]["accuracy"].mean()) * n_test
        g2_significa = (
            f"En la ronda {r_min} el promedio de aciertos fue de {acc_start:.1f} pacientes de {n_test}, "
            f"alcanzando {acc_end:.1f} pacientes de {n_test} en la ronda {r_max}."
        )
    else:
        g2_significa = "No se registraron métricas intermedias por ronda en esta ejecución."

    g3_significa = (
        f"La configuración con menos fallos cometió en promedio {best_err:.1f} errores de {n_test} pacientes, "
        f"mientras que la de mayor error registró {worst_err:.1f} errores de {n_test}. {g1_msg}"
    )

    if mia_vals.empty:
        g4_significa = "No hay resultados de ataque de pertenencia en los archivos de esta ejecución."
    else:
        g4_significa = (
            f"En estas {n_seeds} repeticiones el éxito del atacante osciló entre {float(mia_vals.min()):.3f} y {float(mia_vals.max()):.3f}. "
            f"{'Con menos de 5 repeticiones los intervalos son aproximados o incompletos.' if n_seeds < 5 else 'Los valores cercanos a 0,500 indican que no logra distinguir participantes del azar.'}"
        )

    graficos = [
        {
            "titulo": "¿Cuántos pacientes se clasifican bien según la protección?",
            "imagen_b64": img1,
            "que_estoy_viendo": (
                f"Eje horizontal: nivel de protección (ε, desde el más estricto a la izquierda hasta sin protección extra a la derecha). "
                f"Eje vertical: cantidad de pacientes bien clasificados sobre {n_test}. Cada línea es un modelo y tipo de reparto entre hospitales; "
                f"las barras verticales muestran {variacion_desc}."
            ),
            "como_se_lee": "Más arriba es mejor (más pacientes diagnosticados correctamente); más a la derecha equivale a menos protección matemática.",
            "que_significa": (
                f"En esta ejecución el mejor promedio logró {best_pac:.1f} aciertos de {n_test} pacientes "
                f"y el menor registró {worst_pac:.1f} de {n_test}. {g1_msg}"
            ),
            "ojo_con_esto": NOTICE_TEXT,
        },
        {
            "titulo": "¿Cómo evoluciona el aprendizaje ronda a ronda?",
            "imagen_b64": img2,
            "que_estoy_viendo": (
                f"Eje horizontal: número de ronda de entrenamiento. Eje vertical: pacientes bien clasificados de {n_test}. "
                "Cada color representa una forma de entrenar (juntando datos, hospitales sin ruido extra o hospitales con protección diferencial)."
            ),
            "como_se_lee": "Más arriba es mejor y una curva estable al final muestra que el entrenamiento ya convergió.",
            "que_significa": g2_significa,
            "ojo_con_esto": "Las oscilaciones pronunciadas en curvas con mucha protección reflejan el ruido agregado en cada ronda para resguardar a los pacientes.",
        },
        {
            "titulo": "¿Cuántos pacientes quedan mal clasificados en cada configuración?",
            "imagen_b64": img3,
            "que_estoy_viendo": (
                f"Eje horizontal: cantidad promedio de pacientes mal clasificados de {n_test}. Eje vertical: cada combinación probada. "
                f"Las barras horizontales indican {variacion_desc}."
            ),
            "como_se_lee": "Más a la izquierda (barras más cortas) es mejor porque significa menos errores en pacientes reales.",
            "que_significa": g3_significa,
            "ojo_con_esto": "Una diferencia de 1 paciente en 114 equivale a menos de 1 punto porcentual; fijate si las barras de variación se cruzan antes de sacar conclusiones.",
        },
        {
            "titulo": "¿Se pudo adivinar si un paciente fue usado para entrenar?",
            "imagen_b64": img4,
            "que_estoy_viendo": (
                "Eje horizontal: nivel de protección (ε). Eje vertical: capacidad del atacante para distinguir si un paciente participó en el entrenamiento. "
                "La línea punteada roja marca 0,50 (puro azar) y las barras muestran la incertidumbre del ataque."
            ),
            "como_se_lee": "Estar cerca de 0,50 es mejor para la privacidad porque significa que el atacante no acierta más que una moneda al aire.",
            "que_significa": g4_significa,
            "ojo_con_esto": "0,5 = no se puede adivinar. Si el intervalo cruza 0,50, no hay evidencia de que el ataque funcione mejor que el azar.",
        },
    ]

    # --- e) Tablas (simple + técnica) ---
    tabla_simple = _build_simple_table(demo_df, cfg.federated.dirichlet_alpha, n_test)
    tabla_tecnica_1 = build_table1(demo_df, cfg)
    tabla_tecnica_2 = build_table2(demo_df, cfg)

    # --- f) Comparación demo vs completo ---
    comparacion_df = _build_comparison_table(demo_df, full_df, n_test)

    return {
        "titulo": "Informe de Resultados — Aprendizaje Federado con Privacidad Diferencial",
        "meta": {
            "n_seeds": n_seeds,
            "n_train": n_train,
            "n_test": n_test,
            "n_configs": n_configs,
            "tiempo_total": tiempo_str,
            "equipo": equipo,
            "fecha_hora": fecha_hora,
        },
        "a_resumen_publico": tarjetas,
        "b_que_hicimos": que_hicimos,
        "c_como_leer": HOW_TO_READ_CHARTS,
        "d_graficos": graficos,
        "e_tablas": {
            "simple": tabla_simple,
            "tecnica_1": tabla_tecnica_1,
            "tecnica_2": tabla_tecnica_2,
        },
        "f_comparacion": {
            "advertencia": "La demo no reemplaza las tablas del informe",
            "tabla": comparacion_df,
        },
        "g_limitaciones": LIMITATIONS_ITEMS,
        "h_glosario": GLOSSARY_ITEMS,
    }


def _df_to_html_table(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return "<p>No hay datos disponibles para esta tabla.</p>"
    headers = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    body_rows = []
    for _, row in df.iterrows():
        cells = "".join(
            f"<td>{html.escape('No disponible' if str(v).lower() == 'nan' else str(v))}</td>"
            for v in row.tolist()
        )
        body_rows.append(f"<tr>{cells}</tr>")
    return (
        f'<div class="table-wrap"><table><thead><tr>{headers}</tr></thead>'
        f"<tbody>{''.join(body_rows)}</tbody></table></div>"
    )


def render_html(informe: dict[str, Any]) -> str:
    """Renderiza el informe completo como HTML 100% autocontenido (sin src/href externos)."""
    semaforo_colors = {
        "verde": ("#dcfce7", "#166534", "Verde"),
        "ámbar": ("#fef3c7", "#92400e", "Ámbar"),
        "rojo": ("#fee2e2", "#991b1b", "Rojo"),
        "gris": ("#f1f5f9", "#334155", "Gris"),
    }
    cards_html = []
    for card in informe["a_resumen_publico"]:
        bg, fg, badge = semaforo_colors.get(card["semaforo"], semaforo_colors["gris"])
        cards_html.append(
            f'<div class="card" style="border-left: 6px solid {fg}; background: {bg}; color: {fg};">'
            f'<div class="badge">{html.escape(badge)}</div>'
            f'<h3>{html.escape(card["pregunta"])}</h3>'
            f'<p>{html.escape(card["respuesta"])}</p>'
            f"</div>"
        )

    qh = informe["b_que_hicimos"]
    charts_html = []
    for idx, g in enumerate(informe["d_graficos"], start=1):
        img_block = (
            f'<img src="data:image/png;base64,{g["imagen_b64"]}" alt="{html.escape(g["titulo"])}">'
            if g["imagen_b64"]
            else "<p><em>Gráfico no disponible para esta ejecución.</em></p>"
        )
        charts_html.append(
            f'<article class="chart-card" id="grafico-{idx}">'
            f'<h3>{html.escape(g["titulo"])}</h3>'
            f'<div class="img-box">{img_block}</div>'
            f'<p><strong>¿Qué estoy viendo?</strong> {html.escape(g["que_estoy_viendo"])}</p>'
            f'<p><strong>¿Cómo se lee?</strong> {html.escape(g["como_se_lee"])}</p>'
            f'<p><strong>Qué significa en este caso:</strong> {html.escape(g["que_significa"])}</p>'
            f'<div class="warning-box"><strong>Ojo con esto:</strong> {html.escape(g["ojo_con_esto"])}</div>'
            f"</article>"
        )

    comp = informe["f_comparacion"]
    comp_html = (
        _df_to_html_table(comp["tabla"])
        if comp["tabla"] is not None
        else "<p>No se encontraron resultados completos precalculados para comparar.</p>"
    )

    lim_html = "".join(f"<li>{html.escape(item)}</li>" for item in informe["g_limitaciones"])
    glo_html = "".join(
        f"<tr><td><strong>{html.escape(term)}</strong></td><td>{html.escape(defn)}</td></tr>"
        for term, defn in informe["h_glosario"]
    )

    return f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{html.escape(informe["titulo"])}</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{
    font-family: system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif;
    margin: 0;
    background: #f8fafc;
    color: #0f172a;
    line-height: 1.55;
    display: flex;
  }}
  nav.sidebar {{
    width: 240px;
    flex-shrink: 0;
    background: #0f172a;
    color: #e2e8f0;
    padding: 24px 16px;
    position: sticky;
    top: 0;
    height: 100vh;
    overflow-y: auto;
  }}
  nav.sidebar h2 {{ font-size: 1rem; margin: 0 0 14px 0; color: #fff; }}
  nav.sidebar a {{
    display: block;
    color: #cbd5e1;
    text-decoration: none;
    padding: 7px 10px;
    border-radius: 6px;
    font-size: 0.88rem;
    margin-bottom: 4px;
  }}
  nav.sidebar a:hover {{ background: #1e293b; color: #fff; }}
  main {{ flex: 1; min-width: 0; padding: 28px 36px; max-width: 1050px; }}
  h1 {{ margin-top: 0; font-size: 1.7rem; }}
  section {{
    background: #ffffff;
    border-radius: 10px;
    padding: 22px 24px;
    margin-bottom: 22px;
    box-shadow: 0 1px 6px rgba(15, 23, 42, 0.06);
  }}
  .cards-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 14px; }}
  .card {{ padding: 14px 16px; border-radius: 8px; }}
  .card h3 {{ margin: 4px 0 8px 0; font-size: 1rem; }}
  .card p {{ margin: 0; font-size: 0.92rem; }}
  .badge {{ font-size: 0.75rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; }}
  .chart-card {{ border-top: 1px solid #e2e8f0; padding-top: 18px; margin-top: 18px; }}
  .chart-card:first-child {{ border-top: none; padding-top: 0; margin-top: 0; }}
  .img-box {{ text-align: center; margin: 12px 0; }}
  .img-box img {{ display: block; width: 100%; max-width: 100%; height: auto; border-radius: 6px; }}
  .warning-box {{
    background: #fef3c7;
    border-left: 4px solid #d97706;
    color: #92400e;
    padding: 10px 14px;
    border-radius: 6px;
    font-size: 0.92rem;
    margin-top: 8px;
  }}
  .table-wrap {{ overflow-x: auto; margin: 12px 0; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.86rem; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid #e2e8f0; text-align: left; }}
  th {{ background: #f1f5f9; font-weight: 700; }}
  details {{ margin-top: 12px; }}
  summary {{ cursor: pointer; font-weight: 600; color: #1d4ed8; }}
  @media (max-width: 820px) {{
    body {{ flex-direction: column; }}
    nav.sidebar {{ width: 100%; height: auto; position: static; }}
    main {{ padding: 16px; }}
  }}
</style>
</head>
<body>
<nav class="sidebar">
  <h2>Índice del informe</h2>
  <a href="#sec-a">a) Resumen para todo público</a>
  <a href="#sec-b">b) Qué hicimos en esta ejecución</a>
  <a href="#sec-c">c) Cómo leer los gráficos</a>
  <a href="#sec-d">d) Análisis gráfico</a>
  <a href="#sec-e">e) Tablas</a>
  <a href="#sec-f">f) Demo vs. informe completo</a>
  <a href="#sec-g">g) Limitaciones y alcance</a>
  <a href="#sec-h">h) Glosario</a>
</nav>
<main>
  <h1>{html.escape(informe["titulo"])}</h1>

  <section id="sec-a">
    <h2>a) Resumen para todo público</h2>
    <div class="cards-grid">{''.join(cards_html)}</div>
  </section>

  <section id="sec-b">
    <h2>b) Qué hicimos en esta ejecución</h2>
    <ul>
      <li><strong>Datos evaluados:</strong> {html.escape(qh["dataset"])}</li>
      <li><strong>Esquemas comparados:</strong> {html.escape(qh["esquemas"])}</li>
      <li><strong>Repeticiones:</strong> {html.escape(qh["repeticiones"])}</li>
      <li><strong>Configuraciones:</strong> {html.escape(qh["configuraciones"])}</li>
      <li><strong>Tiempo total:</strong> {html.escape(qh["tiempo_total"])}</li>
      <li><strong>Equipo:</strong> {html.escape(qh["equipo"])}</li>
      <li><strong>Fecha y hora:</strong> {html.escape(qh["fecha_hora"])}</li>
    </ul>
  </section>

  <section id="sec-c">
    <h2>c) Cómo leer los gráficos</h2>
    <p>{html.escape(informe["c_como_leer"])}</p>
    <div class="warning-box">{html.escape(NOTICE_TEXT)}</div>
  </section>

  <section id="sec-d">
    <h2>d) Gráficos y lectura guiada</h2>
    {''.join(charts_html)}
  </section>

  <section id="sec-e">
    <h2>e) Tablas</h2>
    {_df_to_html_table(informe["e_tablas"]["simple"])}
    <details>
      <summary>Detalle técnico (tablas completas con siglas)</summary>
      <h3>Tabla 1 — Comparación de modelos y esquemas</h3>
      {_df_to_html_table(informe["e_tablas"]["tecnica_1"])}
      <h3>Tabla 2 — Efecto del presupuesto ε en utilidad y MIA</h3>
      {_df_to_html_table(informe["e_tablas"]["tecnica_2"])}
    </details>
  </section>

  <section id="sec-f">
    <h2>f) Esta demo vs. los resultados del informe</h2>
    <div class="warning-box">{html.escape(comp["advertencia"])}</div>
    {comp_html}
  </section>

  <section id="sec-g">
    <h2>g) Limitaciones y alcance</h2>
    <ul>{lim_html}</ul>
  </section>

  <section id="sec-h">
    <h2>h) Glosario</h2>
    <div class="table-wrap"><table><thead><tr><th>Término</th><th>Definición</th></tr></thead><tbody>{glo_html}</tbody></table></div>
  </section>
</main>
</body>
</html>
"""


def inject_responsive_chart_css() -> None:
    """Inyecta CSS para que los gráficos en Streamlit escalen de forma responsiva."""
    import streamlit as st

    if hasattr(st, "markdown"):
        st.markdown(
            """
            <style>
            [data-testid="stImage"] {
                width: 100% !important;
                max-width: min(1050px, 100%) !important;
                margin-left: auto;
                margin-right: auto;
            }
            [data-testid="stImage"] > div,
            [data-testid="stImage"] img {
                width: 100% !important;
                max-width: 100% !important;
                height: auto !important;
                object-fit: contain;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )


def render_streamlit(informe: dict[str, Any]) -> None:
    """Renderiza el informe completo en Streamlit con la misma estructura a-h."""
    import streamlit as st

    inject_responsive_chart_css()
    st.title(informe["titulo"])

    st.header("a) Resumen para todo público")
    cols = st.columns(2)
    for idx, card in enumerate(informe["a_resumen_publico"]):
        with cols[idx % 2]:
            txt = f"**{card['pregunta']}**\n\n{card['respuesta']}"
            sem = card["semaforo"]
            if sem == "verde":
                st.success(txt)
            elif sem == "ámbar":
                st.warning(txt)
            elif sem == "rojo":
                st.error(txt)
            else:
                st.info(txt)

    st.header("b) Qué hicimos en esta ejecución")
    qh = informe["b_que_hicimos"]
    st.markdown(
        f"- **Datos evaluados:** {qh['dataset']}\n"
        f"- **Esquemas comparados:** {qh['esquemas']}\n"
        f"- **Repeticiones:** {qh['repeticiones']}\n"
        f"- **Configuraciones:** {qh['configuraciones']}\n"
        f"- **Tiempo total:** {qh['tiempo_total']}\n"
        f"- **Equipo:** {qh['equipo']}\n"
        f"- **Fecha y hora:** {qh['fecha_hora']}"
    )

    st.header("c) Cómo leer los gráficos")
    st.write(informe["c_como_leer"])
    st.warning(NOTICE_TEXT)

    st.header("d) Gráficos y lectura guiada")
    for g in informe["d_graficos"]:
        st.subheader(g["titulo"])
        if g["imagen_b64"]:
            st.image(base64.b64decode(g["imagen_b64"]), use_container_width=True)
        else:
            st.info("Gráfico no disponible para esta ejecución.")
        st.markdown(f"**¿Qué estoy viendo?** {g['que_estoy_viendo']}")
        st.markdown(f"**¿Cómo se lee?** {g['como_se_lee']}")
        st.markdown(f"**Qué significa en este caso:** {g['que_significa']}")
        st.warning(f"**Ojo con esto:** {g['ojo_con_esto']}")

    st.header("e) Tablas")
    st.dataframe(informe["e_tablas"]["simple"], use_container_width=True, hide_index=True)
    with st.expander("Detalle técnico"):
        st.subheader("Tabla 1 — Comparación de modelos y esquemas")
        st.dataframe(informe["e_tablas"]["tecnica_1"], use_container_width=True, hide_index=True)
        st.subheader("Tabla 2 — Efecto del presupuesto ε en utilidad y MIA")
        st.dataframe(informe["e_tablas"]["tecnica_2"], use_container_width=True, hide_index=True)

    st.header("f) Esta demo vs. los resultados del informe")
    comp = informe["f_comparacion"]
    st.warning(comp["advertencia"])
    if comp["tabla"] is not None:
        st.dataframe(comp["tabla"], use_container_width=True, hide_index=True)
    else:
        st.info("No se encontraron resultados completos precalculados para comparar.")

    st.header("g) Limitaciones y alcance")
    st.markdown("\n".join(f"- {item}" for item in informe["g_limitaciones"]))

    st.header("h) Glosario")
    glo_df = pd.DataFrame(informe["h_glosario"], columns=["Término", "Definición"])
    st.dataframe(glo_df, use_container_width=True, hide_index=True)


class _PdfBuilder:
    """Constructor multipágina A4 con matplotlib.backends.backend_pdf.PdfPages."""

    def __init__(self, pdf: PdfPages) -> None:
        self.pdf = pdf
        self.fig: plt.Figure | None = None
        self.ax: plt.Axes | None = None
        self.y = 0.94
        self._new_page()

    def _new_page(self) -> None:
        if self.fig is not None:
            self.pdf.savefig(self.fig)
            plt.close(self.fig)
        self.fig = plt.figure(figsize=(8.27, 11.69))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.axis("off")
        self.y = 0.94

    def _ensure_space(self, needed: float) -> None:
        if self.y - needed < 0.06:
            self._new_page()

    def add_heading(self, text: str, size: int = 13, space_before: float = 0.012) -> None:
        wrapped = textwrap.wrap(text, width=82) or [text]
        needed = space_before + len(wrapped) * 0.022 + 0.01
        self._ensure_space(needed)
        self.y -= space_before
        for line in wrapped:
            self.ax.text(0.06, self.y, line, fontsize=size, fontweight="bold", color="#0f172a", va="top")
            self.y -= 0.022
        self.y -= 0.006

    def add_paragraph(
        self,
        text: str,
        size: int = 9,
        bold_prefix: str | None = None,
        color: str = "#1e293b",
        indent: float = 0.06,
        wrap_width: int = 96,
    ) -> None:
        full = f"{bold_prefix} {text}" if bold_prefix else text
        lines = textwrap.wrap(full, width=wrap_width) or [full]
        line_h = 0.0165
        self._ensure_space(len(lines) * line_h + 0.008)
        for line in lines:
            self.ax.text(indent, self.y, line, fontsize=size, color=color, va="top")
            self.y -= line_h
        self.y -= 0.006

    def add_image_b64(self, b64: str, max_height: float = 0.30) -> None:
        img = Image.open(io.BytesIO(base64.b64decode(b64)))
        w_px, h_px = img.size
        aspect = h_px / max(1, w_px)
        box_w = 0.86
        # Ajuste proporcional en hoja A4 (8.27 x 11.69)
        box_h = min(max_height, box_w * aspect * (8.27 / 11.69))
        self._ensure_space(box_h + 0.02)
        bottom = self.y - box_h
        img_ax = self.fig.add_axes([0.07, bottom, box_w, box_h])
        img_ax.imshow(img)
        img_ax.axis("off")
        self.y = bottom - 0.015

    def add_df_summary(self, df: pd.DataFrame | None, max_rows: int = 40) -> None:
        if df is None or df.empty:
            self.add_paragraph("No hay datos disponibles para esta tabla.", size=9)
            return
        cols = [str(c) for c in df.columns]
        self.add_paragraph(" | ".join(cols), size=7, color="#0f172a", wrap_width=118)
        for _, row in df.head(max_rows).iterrows():
            vals = [
                "No disponible" if str(v).lower() == "nan" else str(v)
                for v in row.tolist()
            ]
            self.add_paragraph(" | ".join(vals), size=7, color="#334155", wrap_width=120)

    def close(self) -> None:
        if self.fig is not None:
            self.pdf.savefig(self.fig)
            plt.close(self.fig)
            self.fig = None


def render_pdf(informe: dict[str, Any]) -> bytes:
    """Renderiza el informe completo como PDF multipágina en memoria."""
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        doc = _PdfBuilder(pdf)
        doc.add_heading(informe["titulo"], size=15, space_before=0.0)

        doc.add_heading("a) Resumen para todo público", size=12)
        for card in informe["a_resumen_publico"]:
            doc.add_paragraph(
                card["respuesta"],
                bold_prefix=f"[{card['semaforo'].upper()}] {card['pregunta']}:",
                size=9,
            )

        qh = informe["b_que_hicimos"]
        doc.add_heading("b) Qué hicimos en esta ejecución", size=12)
        doc.add_paragraph(qh["dataset"], bold_prefix="Datos evaluados:", size=9)
        doc.add_paragraph(qh["esquemas"], bold_prefix="Esquemas comparados:", size=9)
        doc.add_paragraph(qh["repeticiones"], bold_prefix="Repeticiones:", size=9)
        doc.add_paragraph(qh["configuraciones"], bold_prefix="Configuraciones:", size=9)
        doc.add_paragraph(qh["tiempo_total"], bold_prefix="Tiempo total:", size=9)
        doc.add_paragraph(qh["equipo"], bold_prefix="Equipo:", size=9)
        doc.add_paragraph(qh["fecha_hora"], bold_prefix="Fecha y hora:", size=9)

        doc.add_heading("c) Cómo leer los gráficos", size=12)
        doc.add_paragraph(informe["c_como_leer"], size=9)
        doc.add_paragraph(NOTICE_TEXT, bold_prefix="Aviso:", size=9, color="#92400e")

        doc.add_heading("d) Gráficos y lectura guiada", size=12)
        for g in informe["d_graficos"]:
            doc.add_heading(g["titulo"], size=10)
            if g["imagen_b64"]:
                doc.add_image_b64(g["imagen_b64"])
            else:
                doc.add_paragraph("Gráfico no disponible para esta ejecución.", size=9)
            doc.add_paragraph(g["que_estoy_viendo"], bold_prefix="¿Qué estoy viendo?", size=8)
            doc.add_paragraph(g["como_se_lee"], bold_prefix="¿Cómo se lee?", size=8)
            doc.add_paragraph(g["que_significa"], bold_prefix="Qué significa en este caso:", size=8)
            doc.add_paragraph(g["ojo_con_esto"], bold_prefix="Ojo con esto:", size=8, color="#92400e")

        doc.add_heading("e) Tablas", size=12)
        doc.add_paragraph("Tabla simplificada:", size=9, color="#0f172a")
        doc.add_df_summary(informe["e_tablas"]["simple"])
        doc.add_paragraph("Detalle técnico — Tabla 1:", size=9, color="#0f172a")
        doc.add_df_summary(informe["e_tablas"]["tecnica_1"])
        doc.add_paragraph("Detalle técnico — Tabla 2:", size=9, color="#0f172a")
        doc.add_df_summary(informe["e_tablas"]["tecnica_2"])

        comp = informe["f_comparacion"]
        doc.add_heading("f) Esta demo vs. los resultados del informe", size=12)
        doc.add_paragraph(comp["advertencia"], bold_prefix="Aviso:", size=9, color="#92400e")
        doc.add_df_summary(comp["tabla"])

        doc.add_heading("g) Limitaciones y alcance", size=12)
        for item in informe["g_limitaciones"]:
            doc.add_paragraph(f"• {item}", size=8.5)

        doc.add_heading("h) Glosario", size=12)
        for term, defn in informe["h_glosario"]:
            doc.add_paragraph(defn, bold_prefix=f"{term}:", size=8.5)

        doc.close()

    buf.seek(0)
    return buf.getvalue()
