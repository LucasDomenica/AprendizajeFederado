"""Cálculo y formato del panel 'Resumen orientativo' sin importar torch."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


DEFAULT_STD_ESTIMATE = 0.02
DEFAULT_N_TEST = 114
DEFAULT_SECONDS_PER_RUN = 1.3

SEED_EXPLANATION = (
    "Una semilla es un número inicial (por ejemplo, 42 o 123) que fija el azar al dividir "
    "los 569 pacientes en entrenamiento (80 %) y test (20 %), repartir los casos entre "
    "hospitales y entrenar el modelo. Usar varias semillas repite el experimento completo "
    "con distintas particiones para comprobar si los resultados son estables o fruto del azar."
)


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

    # Dataclass ProjectConfig u objeto equivalente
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
    """Devuelve el bloque compacto de 6-7 líneas para consola."""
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
