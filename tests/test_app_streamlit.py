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

    # (a) Existe el botón con key "btn_entrenar" y NO existe "btn_informe" antes de terminar
    btn = at.button(key="btn_entrenar")
    assert btn is not None
    assert "Entrenar desde cero" in btn.label
    assert all(b.key != "btn_informe" for b in at.button)

    # Estado inicial visible
    assert at.session_state["estado"] == "listo"
    assert any("Aún no hay resultados de la demo" in m.value for m in at.info)

    # (b) Cambiar el slider a N=2 NO crea archivos en resultados_demo/
    at.slider(key="slider_semillas").set_value(2).run()
    assert not at.exception
    assert not demo_dir.exists()
    assert at.session_state["estado"] == "listo"
    assert all(b.key != "btn_informe" for b in at.button)

    # (c) Presionar el botón con N=2 crea resultados_demo/, deja estado "terminado" y habilita "btn_informe"
    at.button(key="btn_entrenar").click().run(timeout=600)
    assert not at.exception
    assert at.session_state["estado"] == "terminado"
    assert demo_dir.exists()
    assert (demo_dir / "resumen.csv").exists()
    assert (demo_dir / "resultados_crudos.csv").exists()
    assert "resultados_demo" in at.session_state
    assert at.session_state["resultados_demo"]["n_seeds"] == 2

    btn_inf = at.button(key="btn_informe")
    assert btn_inf is not None
    assert "Ver informe" in btn_inf.label

    # (d) Presionar "Ver informe" muestra todas las secciones a-h y "Volver" conserva resultados
    btn_inf.click().run(timeout=120)
    assert not at.exception
    assert at.session_state["vista"] == "informe"
    headers = [h.value for h in at.header]
    for prefix in ("a)", "b)", "c)", "d)", "e)", "f)", "g)", "h)"):
        assert any(h.startswith(prefix) for h in headers), f"Falta sección {prefix} en {headers}"
    assert "auto_descargar_pdf" not in at.session_state or at.session_state["auto_descargar_pdf"] is False

    btn_back = at.button(key="btn_volver_demo")
    assert btn_back is not None
    btn_back.click().run(timeout=120)
    assert not at.exception
    assert at.session_state["vista"] == "demo"
    assert at.session_state["estado"] == "terminado"
    assert "resultados_demo" in at.session_state
