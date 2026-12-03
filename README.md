# Aprendizaje Federado con Privacidad Diferencial en Datos de Salud

Implementación reproducible y experimentalmente validada que compara entrenamiento centralizado, Aprendizaje Federado (**FedAvg**) sin privacidad diferencial y **FedAvg + DP-SGD** con distintos presupuestos de privacidad ($\varepsilon$), evaluando desempeño real en test y vulnerabilidad frente a un ataque de inferencia de pertenencia (*Membership Inference Attack*, MIA).

> El prototipo interactivo original se conserva sin uso en `legacy/Prueba.py` junto con sus salidas originales en `legacy/resultados_prototipo/`.

## Inicio rápido: entorno virtual, dependencias y Streamlit (Python 3.13.3)

### 1. Crear y activar el entorno virtual

Si aún no existe `.venv`, créalo primero:

```powershell
python -m venv .venv
```

Activa el entorno virtual según tu terminal:

- **Windows PowerShell:**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
  *(Si PowerShell bloquea la ejecución de scripts, habilítalos con `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` o usa CMD.)*
- **Windows CMD:**
  ```cmd
  .venv\Scripts\activate.bat
  ```
- **Linux / macOS:**
  ```bash
  source .venv/bin/activate
  ```

### 2. Instalar dependencias (incluye Streamlit)

Con el entorno virtual activado:

```powershell
python -m pip install -r requirements.txt
```

### 3. Ejecutar la aplicación en Streamlit (u otros modos)

```powershell
# Abrir la aplicación interactiva en Streamlit:
python -m streamlit run app.py
# (equivale a ejecutar: python main.py --app)

# Generar y abrir resultados/reporte.html sin re-entrenar (si ya existe resultados/resumen.csv):
python main.py

# Mostrar el Resumen orientativo para N semillas y confirmar antes de re-entrenar:
python main.py --run --semillas 5
```

En **PyCharm**, podés usar directamente la configuración predefinida **`Run main.py`** (`.idea/runConfigurations/Main.xml`).

En **Streamlit Community Cloud**, configurar:
- **Main file path:** `app.py`
- **Advanced settings → Python version:** `3.13` (y **Secrets** vacío)

---

## 1. Dataset utilizado

- **Nombre:** Breast Cancer Wisconsin (Diagnostic)
- **Fuente:** UCI Machine Learning Repository (Street et al., 1993), cargado localmente mediante `sklearn.datasets.load_breast_cancer`.
- **Muestras:** 569 registros de pacientes (212 casos malignos = clase `0`, 357 casos benignos = clase `1`), sin valores faltantes.
- **Variables:** 30 atributos numéricos continuos calculados sobre imágenes digitalizadas de biopsias por punción con aguja fina (media, error estándar y peor valor de 10 descriptores morfológicos del núcleo celular).
- **Preprocesamiento sin fuga de datos:** división estratificada **80 % entrenamiento (455 muestras) / 20 % test (114 muestras)** variando `split_seed = seed` en cada una de las **10 semillas** configuradas. El escalador `StandardScaler` se ajusta **exclusivamente** sobre el conjunto de entrenamiento de cada semilla y luego se aplica a test.

---

## 2. Garantías y límites de la Privacidad Diferencial implementada

- **Mecanismo implementado:** **DP-SGD** por cliente mediante recorte de gradientes por muestra (`max_grad_norm = 1.0`, `GradSampleModule` de **Opacus** con respaldo en `torch.func.vmap + grad`) y perturbación gaussiana calibrada con submuestreo de Poisson, contabilizado mediante **Rényi Differential Privacy (RDP)** de `opacus.accountants.RDPAccountant` para $\delta = 10^{-5}$.
- **Qué garantiza:** privacidad diferencial a **nivel de registro dentro de cada cliente** $(\varepsilon, \delta)$-DP. La adición o eliminación de un paciente individual en un nodo hospitalario tiene un impacto probabilístico acotado por $e^\varepsilon$ (más probabilidad residual $\delta = 10^{-5}$) sobre los parámetros compartidos por ese cliente y, por inmunidad al posprocesamiento y composición paralela sobre particiones disjuntas, sobre el modelo global agregado por FedAvg.
- **Límites:**
  1. **Privacidad por registro, no por cliente completo:** protege registros individuales dentro de un nodo, no oculta la participación completa de un hospital si todos sus pacientes cambiaran simultáneamente.
  2. **Tamaño del dataset:** con 569 registros totales (~91 por cliente en IID), presupuestos muy estrictos ($\varepsilon \le 1$) introducen ruido significativo respecto al tamaño del gradiente promedio, degradando utilidad.
  3. **Alcance del ataque evaluado:** se evalúan ataques MIA basados en umbral de pérdida por muestra (con IC 95 % por bootstrap) y 5 *shadow models* locales sobre el modelo global final; ataques de inversión sobre gradientes individuales sin agregar quedan fuera del alcance actual.

---

## 3. Estructura del proyecto

- `main.py`: punto de entrada único para abrir el informe (`python main.py`), re-entrenar (`--run`, `--semillas N`), consultar la definición de semilla (`--que-es-semilla`) o lanzar la app interactiva (`--app`).
- `app.py`: aplicación web en **Streamlit** con control de semillas, panel **"Resumen orientativo"** en vivo, botón **"▶ Entrenar desde cero"** (escribe en `resultados_demo/` sin modificar `resultados/`), botón **"📄 Ver informe"** (descarga automática en **PDF** `informe_demo.pdf` y botones de descarga en **PDF** y **HTML** autocontenido).
- `config.yaml`: hiperparámetros centralizados (modelos, rondas, épocas locales, particiones IID y Dirichlet $\alpha=0.5$, $\varepsilon$ objetivo, $\delta$, semillas y `seconds_per_run`).
- `src/data.py`: carga del dataset, división estratificada, `StandardScaler` sin fuga y particiones IID / No-IID.
- `src/models.py`: regresión logística (`Linear(30, 1)`) y MLP (`30 -> 32 -> 16 -> 1`) con `BCEWithLogitsLoss`.
- `src/privacy.py`: recorte por muestra (`torch.func`), paso DP-SGD, contador RDP (`opacus`) y calibración automática de $\sigma$.
- `src/federated.py`: entrenamiento centralizado equivalente y bucle FedAvg ponderado por tamaño local.
- `src/attacks.py`: ataque MIA por umbral de pérdida (train vs. test no visto) con IC 95 % por bootstrap (`1000` remuestreos) y ataque adicional con `5` *shadow models*.
- `src/metrics.py`: accuracy, F1 binario/macro, ROC-AUC, pérdida BCE, precisión y recall en test.
- `src/run_experiments.py`: ejecutor principal con `argparse` (`--num-seeds`, `--workers`) que genera `resultados/resultados_crudos.csv`, `resultados/resumen.csv` y `resultados/entorno.txt`, además de `run_demo_experiments(...)` para la demo en `resultados_demo/`.
- `src/make_report_assets.py`: genera tablas (`.csv`, `.md`, `.tex`) y figuras (`.png` 300 dpi y `.pdf`) a partir de los CSV.
- `src/explain.py`: lógica del panel **"Resumen orientativo"** (`resumen_semillas`) y generador único del informe completo para público general (`build_informe`, `render_streamlit`, `render_html`, `render_pdf`), sin importar `torch`.
- `src/make_dashboard.py`: genera `resultados/reporte.html` autocontenido (sin servidor ni CDN externos) reutilizando `build_informe` y `render_html`.
- `resultados/reporte.html`: informe completo pregenerado y versionado para abrir directamente offline en el navegador.
- `tests/`: pruebas unitarias y de integración (`test_pipeline.py`, `test_dashboard.py`, `test_explain.py`, `test_app_streamlit.py`) ejecutables con `pytest`.
- `.idea/runConfigurations/Main.xml`: configuración de PyCharm para ejecutar `main.py` en un clic.
- `docs/secciones_informe.md`: texto listo en español para actualizar el artículo e informe final.

---

## 4. Clonar desde cero, reproducir experimentos y ejecutar pruebas

### Clonar el repositorio

```bash
git clone https://github.com/LucasDomenica/AprendizajeFederado.git
cd AprendizajeFederado
```

Luego sigue los pasos de **Inicio rápido** para crear el entorno virtual e instalar las dependencias.

### Reproducir todos los experimentos, tablas y figuras directamente

En CMD / Bash:

```bash
python -m src.run_experiments --config config.yaml && python -m src.make_report_assets && python -m src.make_dashboard
```

En PowerShell:

```powershell
python -m src.run_experiments --config config.yaml; if ($?) { python -m src.make_report_assets; python -m src.make_dashboard }
```

### Ejecutar las pruebas unitarias y de interfaz

```bash
python -m pytest -v
```
