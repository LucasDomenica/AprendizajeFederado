"""Punto de entrada único para visualizar o reproducir el proyecto."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import webbrowser
from dataclasses import replace
from pathlib import Path

from src.explain import (
    SEED_EXPLANATION,
    format_console_summary,
    read_measured_seconds_per_run,
    resumen_semillas,
)
from src.make_dashboard import generate_dashboard
from src.run_experiments import load_config


RESULTS_DIR = Path("resultados")
CONFIG_PATH = Path("config.yaml")
REPORT_PATH = RESULTS_DIR / "reporte.html"


def _open_report(report_path: Path) -> None:
    resolved = report_path.resolve()
    uri = resolved.as_uri()
    opened = False
    try:
        opened = bool(webbrowser.open(uri))
    except Exception:
        opened = False

    if not opened:
        print(f"No se pudo abrir el navegador automáticamente. Abrí este archivo:\n{resolved}")
    else:
        print(f"Reporte abierto: {resolved}")


def _build_and_open_dashboard() -> None:
    if not (RESULTS_DIR / "resumen.csv").exists():
        print(
            f"No se encontró '{RESULTS_DIR / 'resumen.csv'}'. "
            "Ejecutá 'python main.py --run' para entrenar y generar los resultados."
        )
        sys.exit(1)

    out = generate_dashboard(results_dir=RESULTS_DIR, config_path=CONFIG_PATH, output_path=REPORT_PATH)
    _open_report(out)


def _print_summary_and_confirm(n_semillas: int) -> bool:
    cfg = load_config(CONFIG_PATH)
    measured_spr = read_measured_seconds_per_run(RESULTS_DIR)
    if measured_spr is not None:
        cfg = replace(cfg, experiment=replace(cfg.experiment, seconds_per_run=measured_spr))

    summary_csv = RESULTS_DIR / "resumen.csv"
    summary = resumen_semillas(
        n_semillas,
        cfg,
        resultados_previos=summary_csv if summary_csv.exists() else None,
    )
    print(format_console_summary(summary))
    try:
        answer = input("¿Continuar? [S/n] ").strip().lower()
    except EOFError:
        return True
    return answer in ("", "s", "si", "sí", "y", "yes")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualiza resultados (por defecto), re-entrena (--run) o lanza la app (--app)."
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="Ejecuta src.run_experiments con config.yaml, luego make_report_assets y make_dashboard.",
    )
    parser.add_argument(
        "--semillas",
        type=int,
        default=None,
        help="Cantidad N de semillas para la ejecución (muestra Resumen orientativo antes de confirmar).",
    )
    parser.add_argument(
        "--que-es-semilla",
        action="store_true",
        help="Muestra la definición de qué es una semilla y sale.",
    )
    parser.add_argument(
        "--app",
        action="store_true",
        help="Lanza la aplicación interactiva con Streamlit (streamlit run app.py).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    if args.que_es_semilla:
        print(SEED_EXPLANATION)
        return

    if args.app:
        if shutil.which("streamlit") is None:
            print("Streamlit no está instalado. Instalalo con:\n  pip install streamlit")
            _build_and_open_dashboard()
            return
        try:
            subprocess.run(["streamlit", "run", "app.py"], check=True)
        except (FileNotFoundError, subprocess.CalledProcessError):
            print("No se pudo iniciar Streamlit. Instalalo con:\n  pip install streamlit")
            _build_and_open_dashboard()
        return

    if args.run or args.semillas is not None:
        cfg = load_config(CONFIG_PATH)
        n_semillas = args.semillas if args.semillas is not None else len(cfg.experiment.seeds)
        if not _print_summary_and_confirm(n_semillas):
            print("Ejecución cancelada.")
            return

        from src.make_report_assets import main as assets_main
        from src.run_experiments import main as run_main

        run_argv = ["--config", str(CONFIG_PATH)]
        if args.semillas is not None:
            run_argv.extend(["--num-seeds", str(n_semillas)])
        run_main(run_argv)
        assets_main(["--config", str(CONFIG_PATH), "--results-dir", str(RESULTS_DIR)])
        out = generate_dashboard(results_dir=RESULTS_DIR, config_path=CONFIG_PATH, output_path=REPORT_PATH)
        _open_report(out)
        return

    _build_and_open_dashboard()


if __name__ == "__main__":
    main()
