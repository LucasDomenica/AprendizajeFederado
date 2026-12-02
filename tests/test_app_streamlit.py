"""Pruebas de integración de la interfaz Streamlit usando AppTest."""

from __future__ import annotations

import shutil
from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_app_button_slider_and_demo_training() -> None:
    demo_dir = Path("resultados_demo")
    if demo_dir.exists():
        shutil.rmtree(demo_dir)

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path, default_timeout=600)
    at.run()
    assert not at.exception

    # (a) Existe el botón con key "btn_entrenar"
    btn = at.button(key="btn_entrenar")
    assert btn is not None
    assert "Entrenar desde cero" in btn.label

    # Estado inicial visible
    assert at.session_state["estado"] == "listo"
    assert any("Aún no hay resultados de la demo" in m.value for m in at.info)

    # (b) Cambiar el slider a N=2 NO crea archivos en resultados_demo/
    at.slider(key="slider_semillas").set_value(2).run()
    assert not at.exception
    assert not demo_dir.exists()
    assert at.session_state["estado"] == "listo"

    # (c) Presionar el botón con N=2 crea resultados_demo/ y deja estado "terminado"
    at.button(key="btn_entrenar").click().run(timeout=600)
    assert not at.exception
    assert at.session_state["estado"] == "terminado"
    assert demo_dir.exists()
    assert (demo_dir / "resumen.csv").exists()
    assert (demo_dir / "resultados_crudos.csv").exists()
    assert "resultados_demo" in at.session_state
    assert at.session_state["resultados_demo"]["n_seeds"] == 2
