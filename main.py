"""Punto de entrada único para visualizar o reproducir el proyecto."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import webbrowser
from pathlib import Path

from src.make_dashboard import generate_dashboard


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
        "--app",
        action="store_true",
        help="Lanza la aplicación interactiva con Streamlit (streamlit run app.py).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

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

    if args.run:
        from src.make_report_assets import main as assets_main
        from src.run_experiments import main as run_main

        run_main(["--config", str(CONFIG_PATH)])
        assets_main(["--config", str(CONFIG_PATH), "--results-dir", str(RESULTS_DIR)])
        out = generate_dashboard(results_dir=RESULTS_DIR, config_path=CONFIG_PATH, output_path=REPORT_PATH)
        _open_report(out)
        return

    _build_and_open_dashboard()


if __name__ == "__main__":
    main()
