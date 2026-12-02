# Secciones Actualizadas para Informe Final y Artículo

> Documento generado automáticamente desde `resultados/resumen.csv`, `resultados/tabla1_comparacion_modelos.csv`, `resultados/tabla2_efecto_epsilon.csv`, `resultados/entorno.txt` y `config.yaml`.
> Todas las comparaciones numéricas y conclusiones están calculadas directamente a partir de los resultados observados.

---

## 4. Elementos del Trabajo y Metodología

### 4.1 Lenguajes, Herramientas y Entorno Experimental
La plataforma experimental se implementó en Python con PyTorch, scikit-learn, Opacus, NumPy, Pandas, SciPy y Matplotlib, reemplazando el prototipo interactivo previo por un flujo reproducible por línea de comandos (`python -m src.run_experiments --config config.yaml && python -m src.make_report_assets`). Todas las corridas se ejecutaron en modo determinista:

```text
=== Entorno de Ejecución Reproducible ===
Python: 3.14.3
Sistema operativo: Windows 11 (AMD64)
Procesador: Intel64 Family 6 Model 183 Stepping 1, GenuineIntel
Dispositivo configurado: cpu
CUDA disponible: False (GPU: N/A)
Modo determinista PyTorch: True
Backend DP activo: opacus (GradSampleModule + RDPAccountant)
Semillas (split + entrenamiento): [42, 123, 456, 789, 1024, 2024, 3141, 4242, 5555, 7777]

=== Versiones de Librerías ===
torch: 2.15.0
numpy: 2.5.5
pandas: 3.1.2
scikit-learn: 1.9.1
matplotlib: 3.11.2
scipy: 1.18.1
PyYAML: 6.0.4
pytest: 9.2.0
opacus: 1.6.0

Tiempo total de ejecución (s): 296.98
```

### 4.2 Dataset
Se utilizó el conjunto de datos público **Breast Cancer Wisconsin (Diagnostic)** (Street et al., 1993), cargado mediante `sklearn.datasets.load_breast_cancer`. Sus características principales son:

- **Tamaño y balance:** 569 muestras reales (212 tumores malignos, clase `0`, y 357 benignos, clase `1`), sin valores faltantes.
- **Variables predictoras:** 30 atributos numéricos continuos calculados sobre imágenes digitalizadas de biopsias por punción con aguja fina (media, error estándar y peor valor de 10 descriptores morfológicos del núcleo celular).
- **Preprocesamiento sin fuga de datos:** Se ejecutaron **10 repeticiones** con semillas distintas (`42, 123, 456, 789, 1024, 2024, 3141, 4242, 5555, 7777`), utilizando un split estratificado 80/20 distinto en cada repetición (`10` splits distintos). En cada repetición, `train` contiene 455 muestras y `test` contiene 114 muestras; el escalador `StandardScaler` se ajustó exclusivamente sobre el conjunto de entrenamiento correspondiente antes de transformar `test`.

### 4.3 Modelos Evaluados y Entrenamiento Centralizado
Para garantizar una comparación justa entre los esquemas centralizado y federado, se evaluaron las mismas arquitecturas con pérdida `BCEWithLogitsLoss` y optimizador `SGD` (`learning_rate = 0.05`, `batch_size = 16`, `weight_decay = 0.0`):

1. **Regresión Logística (`logreg`):** capa lineal `nn.Linear(30, 1)` (31 parámetros entrenables).
2. **Perceptrón Multicapa (`mlp`):** arquitectura `30 -> 32 -> 16 -> 1` con activaciones `ReLU` (1.537 parámetros entrenables).

La línea base **centralizada** se entrenó sobre las 455 muestras de entrenamiento durante `60` épocas totales (`30` rondas $\times$ `2` épocas locales), evaluando el conjunto de prueba completo cada `2` épocas.

### 4.4 Aprendizaje Federado (FedAvg) y Escenarios de Partición
El entrenamiento federado distribuyó el conjunto de entrenamiento de forma disjunta entre **$K = 5$ clientes** bajo las estrategias configuradas (`iid, non_iid`):

- **IID:** partición estratificada equilibrada entre los 5 nodos.
- **No-IID:** partición heterogénea mediante distribución de Dirichlet con $\alpha = 0.5$ sobre las etiquetas de clase (exigiendo un mínimo de 20 muestras por nodo).

En cada una de las $R = 30$ rondas de comunicación, cada nodo entrena localmente $E = 2$ épocas y el servidor agrega los parámetros mediante **FedAvg** ponderado por tamaño de datos local ($w_{\text{global}} = \sum_{k=1}^K \frac{n_k}{N} w_k$, McMahan et al., 2017). El modelo global se evalúa sobre las 114 muestras de test tras cada ronda.

### 4.5 Privacidad Diferencial (DP-SGD y Contabilidad RDP)
Se implementó **DP-SGD** (Abadi et al., 2016) por cliente mediante `GradSampleModule` y `RDPAccountant` de **Opacus** (con respaldo en `torch.func` + RDP analítico):

1. **Recorte por muestra:** para cada ejemplo del mini-lote obtenido por submuestreo de Poisson ($q_k = \min(16, n_k)/n_k$), se acota la norma $L_2$ de su gradiente individual a $C = 1$.
2. **Perturbación gaussiana:** sobre la suma de gradientes recortados se agrega ruido $\mathcal{N}(0, (\sigma_k C)^2 I)$ y se normaliza por el tamaño de lote esperado $q_k n_k$.
3. **Contabilidad exacta y calibración:** fijando $\delta = 1e-05$, el multiplicador $\sigma_k$ se calibra por bisección sobre el contador **RDP** (Mironov et al., 2019) para cubrir $\varepsilon_{\text{objetivo}} \in \{0.5, 1, 2, 5, 10, 20\}$ además del caso sin DP ($\varepsilon = \infty$).

**Alcance de la garantía:** provee privacidad diferencial $(\varepsilon, \delta)$-DP a **nivel de registro dentro de cada cliente**; dado que las particiones locales son disjuntas, por composición paralela e inmunidad al posprocesamiento el modelo global publicado preserva el presupuesto $\varepsilon$ alcanzado ($\max_k \varepsilon_k \le \varepsilon_{\text{objetivo}}$).

### 4.6 Ataques de Inferencia de Pertenencia (MIA)
Para auditar la fuga real de información sobre el conjunto de entrenamiento en el modelo global final de cada corrida, se ejecutaron dos evaluaciones complementarias:

1. **Ataque por umbral de pérdida (Yeom et al., 2018):** compara las pérdidas BCE por muestra del conjunto de entrenamiento (miembros) frente al conjunto de prueba no visto (no miembros), usando `-loss` como puntuación. Se reporta el **ROC-AUC**, su **intervalo de confianza al 95 % por bootstrap estratificado (`1000` remuestreos)** y la exactitud balanceada mediante validación cruzada de 5 pliegues (50/50 miembros vs. no miembros, donde azar = `0.50`).
2. **Ataque con modelos sombra (*Shadow Models*, Shokri et al., 2017):** para cada semilla y arquitectura se entrenan `5` modelos sombra sobre mitades aleatorias estratificadas de `train` (IN vs. OUT) y se ajusta un clasificador logístico sobre `[loss, conf_true, entropy]` para medir `MIA Shadow AUC` sobre el modelo objetivo.

---

## 5. Configuración Experimental y Resultados

Se ejecutaron **10 repeticiones** con semillas distintas (`42, 123, 456, 789, 1024, 2024, 3141, 4242, 5555, 7777`), utilizando un split estratificado 80/20 distinto en cada repetición (`10` splits distintos). Se reporta media $\pm$ desviación estándar muestral sobre el conjunto de prueba (`n_test = 114`).

### 5.1 Comparación Global de Esquemas (Tabla 1)

**Tabla 1.** Comparación de desempeño en test entre entrenamiento centralizado, FedAvg sin privacidad y FedAvg + DP-SGD para $\varepsilon_{\text{objetivo}} \in \{1, 5, 10\}$ (media $\pm$ DE sobre 10 repeticiones, `n_test = 114`, $\delta = 1e-05$).

| Modelo | Esquema | Partición | ε real | Accuracy | n errores test (media) | F1 (binario) | F1 (macro) | ROC-AUC | Pérdida test |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Regresión Logística | Centralizado | Centralizado | ∞ | 0.9711 ± 0.0211 | 3.30 | 0.9774 ± 0.0161 | 0.9685 ± 0.0234 | 0.9947 ± 0.0039 | 0.0882 ± 0.0281 |
| Regresión Logística | FedAvg (sin DP) | IID | ∞ | 0.9693 ± 0.0119 | 3.50 | 0.9760 ± 0.0091 | 0.9667 ± 0.0132 | 0.9942 ± 0.0044 | 0.1071 ± 0.0210 |
| Regresión Logística | FedAvg + DP-SGD (ε_obj=1) | IID | 1.000 ± 0.000 | 0.9526 ± 0.0150 | 5.40 | 0.9625 ± 0.0118 | 0.9490 ± 0.0164 | 0.9912 ± 0.0057 | 0.1231 ± 0.0293 |
| Regresión Logística | FedAvg + DP-SGD (ε_obj=5) | IID | 5.000 ± 0.000 | 0.9623 ± 0.0144 | 4.30 | 0.9705 ± 0.0111 | 0.9591 ± 0.0157 | 0.9930 ± 0.0047 | 0.1123 ± 0.0244 |
| Regresión Logística | FedAvg + DP-SGD (ε_obj=10) | IID | 10.000 ± 0.000 | 0.9605 ± 0.0161 | 4.50 | 0.9692 ± 0.0123 | 0.9571 ± 0.0179 | 0.9925 ± 0.0049 | 0.1129 ± 0.0242 |
| Regresión Logística | FedAvg (sin DP) | No-IID (Dirichlet α=0.5) | ∞ | 0.9711 ± 0.0131 | 3.30 | 0.9774 ± 0.0100 | 0.9686 ± 0.0145 | 0.9945 ± 0.0041 | 0.1023 ± 0.0216 |
| Regresión Logística | FedAvg + DP-SGD (ε_obj=1) | No-IID (Dirichlet α=0.5) | 1.000 ± 0.000 | 0.9544 ± 0.0179 | 5.20 | 0.9642 ± 0.0137 | 0.9506 ± 0.0201 | 0.9914 ± 0.0053 | 0.1232 ± 0.0332 |
| Regresión Logística | FedAvg + DP-SGD (ε_obj=5) | No-IID (Dirichlet α=0.5) | 5.000 ± 0.000 | 0.9614 ± 0.0125 | 4.40 | 0.9697 ± 0.0099 | 0.9583 ± 0.0136 | 0.9935 ± 0.0048 | 0.1061 ± 0.0258 |
| Regresión Logística | FedAvg + DP-SGD (ε_obj=10) | No-IID (Dirichlet α=0.5) | 10.000 ± 0.000 | 0.9649 ± 0.0124 | 4.00 | 0.9726 ± 0.0094 | 0.9619 ± 0.0138 | 0.9934 ± 0.0048 | 0.1057 ± 0.0250 |
| MLP (30-32-16-1) | Centralizado | Centralizado | ∞ | 0.9632 ± 0.0210 | 4.20 | 0.9710 ± 0.0164 | 0.9602 ± 0.0229 | 0.9912 ± 0.0057 | 0.1215 ± 0.0640 |
| MLP (30-32-16-1) | FedAvg (sin DP) | IID | ∞ | 0.9649 ± 0.0143 | 4.00 | 0.9725 ± 0.0110 | 0.9620 ± 0.0159 | 0.9936 ± 0.0044 | 0.0955 ± 0.0289 |
| MLP (30-32-16-1) | FedAvg + DP-SGD (ε_obj=1) | IID | 1.000 ± 0.000 | 0.9202 ± 0.0345 | 9.10 | 0.9389 ± 0.0253 | 0.9117 ± 0.0395 | 0.9696 ± 0.0176 | 0.2914 ± 0.1387 |
| MLP (30-32-16-1) | FedAvg + DP-SGD (ε_obj=5) | IID | 5.000 ± 0.000 | 0.9430 ± 0.0242 | 6.50 | 0.9563 ± 0.0177 | 0.9370 ± 0.0279 | 0.9883 ± 0.0070 | 0.1352 ± 0.0485 |
| MLP (30-32-16-1) | FedAvg + DP-SGD (ε_obj=10) | IID | 10.000 ± 0.000 | 0.9447 ± 0.0223 | 6.30 | 0.9575 ± 0.0165 | 0.9391 ± 0.0254 | 0.9900 ± 0.0058 | 0.1264 ± 0.0443 |
| MLP (30-32-16-1) | FedAvg (sin DP) | No-IID (Dirichlet α=0.5) | ∞ | 0.9623 ± 0.0131 | 4.30 | 0.9704 ± 0.0099 | 0.9591 ± 0.0147 | 0.9935 ± 0.0049 | 0.0964 ± 0.0339 |
| MLP (30-32-16-1) | FedAvg + DP-SGD (ε_obj=1) | No-IID (Dirichlet α=0.5) | 1.000 ± 0.000 | 0.9114 ± 0.0329 | 10.10 | 0.9318 ± 0.0245 | 0.9025 ± 0.0375 | 0.9586 ± 0.0309 | 0.3412 ± 0.1888 |
| MLP (30-32-16-1) | FedAvg + DP-SGD (ε_obj=5) | No-IID (Dirichlet α=0.5) | 5.000 ± 0.000 | 0.9561 ± 0.0160 | 5.00 | 0.9662 ± 0.0117 | 0.9518 ± 0.0184 | 0.9912 ± 0.0042 | 0.1182 ± 0.0373 |
| MLP (30-32-16-1) | FedAvg + DP-SGD (ε_obj=10) | No-IID (Dirichlet α=0.5) | 10.000 ± 0.000 | 0.9579 ± 0.0154 | 4.80 | 0.9674 ± 0.0114 | 0.9539 ± 0.0175 | 0.9921 ± 0.0042 | 0.1124 ± 0.0366 |

### 5.2 Efecto del Presupuesto de Privacidad $\varepsilon$ y Auditoría MIA (Tabla 2)

**Tabla 2.** Impacto del presupuesto $\varepsilon$ real alcanzado y del multiplicador $\sigma$ medio sobre utilidad en test y ataques MIA (AUC por pérdida con IC 95 % bootstrap de `1000` remuestreos, columna de distinguibilidad respecto a `0.5`, AUC con `5` *shadow models* y exactitud balanceada MIA).

| Modelo | Partición | ε objetivo | ε real | σ medio | Accuracy | F1 (binario) | ROC-AUC | MIA AUC | MIA IC95% (boot.) | Distinguible del azar | MIA Shadow AUC | MIA Acc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Regresión Logística | IID | 0.5 | 0.500 ± 0.000 | 25.673 | 0.9316 ± 0.0226 | 0.9452 ± 0.0184 | 0.9836 ± 0.0091 | 0.5192 ± 0.0306 | [0.4599, 0.5780] | No | 0.4960 ± 0.0328 | 0.5294 ± 0.0250 |
| Regresión Logística | IID | 1 | 1.000 ± 0.000 | 13.599 | 0.9526 ± 0.0150 | 0.9625 ± 0.0118 | 0.9912 ± 0.0057 | 0.5198 ± 0.0296 | [0.4606, 0.5783] | No | 0.4973 ± 0.0337 | 0.5228 ± 0.0324 |
| Regresión Logística | IID | 2 | 2.000 ± 0.000 | 7.285 | 0.9605 ± 0.0139 | 0.9690 ± 0.0107 | 0.9929 ± 0.0050 | 0.5195 ± 0.0290 | [0.4603, 0.5785] | No | 0.4997 ± 0.0309 | 0.5149 ± 0.0349 |
| Regresión Logística | IID | 5 | 5.000 ± 0.000 | 3.324 | 0.9623 ± 0.0144 | 0.9705 ± 0.0111 | 0.9930 ± 0.0047 | 0.5188 ± 0.0283 | [0.4594, 0.5787] | No | 0.5000 ± 0.0295 | 0.5066 ± 0.0321 |
| Regresión Logística | IID | 10 | 10.000 ± 0.000 | 1.946 | 0.9605 ± 0.0161 | 0.9692 ± 0.0123 | 0.9925 ± 0.0049 | 0.5185 ± 0.0283 | [0.4590, 0.5786] | No | 0.5011 ± 0.0278 | 0.5031 ± 0.0280 |
| Regresión Logística | IID | 20 | 20.000 ± 0.000 | 1.229 | 0.9614 ± 0.0156 | 0.9699 ± 0.0118 | 0.9925 ± 0.0050 | 0.5184 ± 0.0282 | [0.4588, 0.5787] | No | 0.5012 ± 0.0276 | 0.5039 ± 0.0227 |
| Regresión Logística | IID | ∞ (sin DP) | ∞ | 0.000 | 0.9693 ± 0.0119 | 0.9760 ± 0.0091 | 0.9942 ± 0.0044 | 0.5208 ± 0.0280 | [0.4610, 0.5812] | No | 0.5009 ± 0.0327 | 0.5106 ± 0.0289 |
| Regresión Logística | No-IID (Dirichlet α=0.5) | 0.5 | 0.500 ± 0.000 | 31.780 | 0.9272 ± 0.0274 | 0.9423 ± 0.0214 | 0.9825 ± 0.0076 | 0.5161 ± 0.0317 | [0.4575, 0.5762] | No | 0.4931 ± 0.0221 | 0.5184 ± 0.0289 |
| Regresión Logística | No-IID (Dirichlet α=0.5) | 1 | 1.000 ± 0.000 | 16.816 | 0.9544 ± 0.0179 | 0.9642 ± 0.0137 | 0.9914 ± 0.0053 | 0.5181 ± 0.0316 | [0.4593, 0.5775] | No | 0.4934 ± 0.0290 | 0.5161 ± 0.0407 |
| Regresión Logística | No-IID (Dirichlet α=0.5) | 2 | 2.000 ± 0.000 | 8.989 | 0.9605 ± 0.0172 | 0.9692 ± 0.0127 | 0.9930 ± 0.0049 | 0.5187 ± 0.0306 | [0.4592, 0.5781] | No | 0.4955 ± 0.0309 | 0.5066 ± 0.0339 |
| Regresión Logística | No-IID (Dirichlet α=0.5) | 5 | 5.000 ± 0.000 | 4.069 | 0.9614 ± 0.0125 | 0.9697 ± 0.0099 | 0.9935 ± 0.0048 | 0.5191 ± 0.0295 | [0.4594, 0.5789] | No | 0.4987 ± 0.0288 | 0.5097 ± 0.0359 |
| Regresión Logística | No-IID (Dirichlet α=0.5) | 10 | 10.000 ± 0.000 | 2.349 | 0.9649 ± 0.0124 | 0.9726 ± 0.0094 | 0.9934 ± 0.0048 | 0.5192 ± 0.0294 | [0.4596, 0.5791] | No | 0.5003 ± 0.0276 | 0.5031 ± 0.0384 |
| Regresión Logística | No-IID (Dirichlet α=0.5) | 20 | 20.000 ± 0.000 | 1.447 | 0.9649 ± 0.0131 | 0.9727 ± 0.0100 | 0.9934 ± 0.0047 | 0.5193 ± 0.0292 | [0.4595, 0.5793] | No | 0.5009 ± 0.0275 | 0.5062 ± 0.0358 |
| Regresión Logística | No-IID (Dirichlet α=0.5) | ∞ (sin DP) | ∞ | 0.000 | 0.9711 ± 0.0131 | 0.9774 ± 0.0100 | 0.9945 ± 0.0041 | 0.5217 ± 0.0282 | [0.4619, 0.5818] | No | 0.5025 ± 0.0318 | 0.5150 ± 0.0274 |
| MLP (30-32-16-1) | IID | 0.5 | 0.500 ± 0.000 | 25.673 | 0.8193 ± 0.0776 | 0.8661 ± 0.0500 | 0.8867 ± 0.0829 | 0.5096 ± 0.0275 | [0.4516, 0.5677] | No | 0.5083 ± 0.0312 | 0.4984 ± 0.0406 |
| MLP (30-32-16-1) | IID | 1 | 1.000 ± 0.000 | 13.599 | 0.9202 ± 0.0345 | 0.9389 ± 0.0253 | 0.9696 ± 0.0176 | 0.5153 ± 0.0270 | [0.4550, 0.5745] | No | 0.5135 ± 0.0262 | 0.5162 ± 0.0318 |
| MLP (30-32-16-1) | IID | 2 | 2.000 ± 0.000 | 7.285 | 0.9325 ± 0.0326 | 0.9482 ± 0.0240 | 0.9828 ± 0.0098 | 0.5205 ± 0.0286 | [0.4598, 0.5800] | No | 0.5146 ± 0.0277 | 0.5044 ± 0.0266 |
| MLP (30-32-16-1) | IID | 5 | 5.000 ± 0.000 | 3.324 | 0.9430 ± 0.0242 | 0.9563 ± 0.0177 | 0.9883 ± 0.0070 | 0.5215 ± 0.0307 | [0.4612, 0.5804] | No | 0.5139 ± 0.0276 | 0.5128 ± 0.0406 |
| MLP (30-32-16-1) | IID | 10 | 10.000 ± 0.000 | 1.946 | 0.9447 ± 0.0223 | 0.9575 ± 0.0165 | 0.9900 ± 0.0058 | 0.5206 ± 0.0314 | [0.4603, 0.5796] | No | 0.5136 ± 0.0273 | 0.5049 ± 0.0352 |
| MLP (30-32-16-1) | IID | 20 | 20.000 ± 0.000 | 1.229 | 0.9474 ± 0.0234 | 0.9595 ± 0.0175 | 0.9903 ± 0.0056 | 0.5201 ± 0.0310 | [0.4599, 0.5794] | No | 0.5134 ± 0.0265 | 0.5107 ± 0.0380 |
| MLP (30-32-16-1) | IID | ∞ (sin DP) | ∞ | 0.000 | 0.9649 ± 0.0143 | 0.9725 ± 0.0110 | 0.9936 ± 0.0044 | 0.5247 ± 0.0296 | [0.4648, 0.5842] | No | 0.5147 ± 0.0302 | 0.5172 ± 0.0262 |
| MLP (30-32-16-1) | No-IID (Dirichlet α=0.5) | 0.5 | 0.500 ± 0.000 | 31.780 | 0.8018 ± 0.0939 | 0.8407 ± 0.0850 | 0.8611 ± 0.0934 | 0.5036 ± 0.0190 | [0.4446, 0.5620] | No | 0.5061 ± 0.0207 | 0.4948 ± 0.0286 |
| MLP (30-32-16-1) | No-IID (Dirichlet α=0.5) | 1 | 1.000 ± 0.000 | 16.816 | 0.9114 ± 0.0329 | 0.9318 ± 0.0245 | 0.9586 ± 0.0309 | 0.5158 ± 0.0257 | [0.4560, 0.5756] | No | 0.5126 ± 0.0245 | 0.4908 ± 0.0296 |
| MLP (30-32-16-1) | No-IID (Dirichlet α=0.5) | 2 | 2.000 ± 0.000 | 8.989 | 0.9465 ± 0.0209 | 0.9587 ± 0.0155 | 0.9855 ± 0.0079 | 0.5211 ± 0.0288 | [0.4611, 0.5801] | No | 0.5135 ± 0.0261 | 0.5101 ± 0.0316 |
| MLP (30-32-16-1) | No-IID (Dirichlet α=0.5) | 5 | 5.000 ± 0.000 | 4.069 | 0.9561 ± 0.0160 | 0.9662 ± 0.0117 | 0.9912 ± 0.0042 | 0.5209 ± 0.0302 | [0.4609, 0.5799] | No | 0.5142 ± 0.0271 | 0.5167 ± 0.0317 |
| MLP (30-32-16-1) | No-IID (Dirichlet α=0.5) | 10 | 10.000 ± 0.000 | 2.349 | 0.9579 ± 0.0154 | 0.9674 ± 0.0114 | 0.9921 ± 0.0042 | 0.5209 ± 0.0316 | [0.4608, 0.5797] | No | 0.5136 ± 0.0282 | 0.5115 ± 0.0348 |
| MLP (30-32-16-1) | No-IID (Dirichlet α=0.5) | 20 | 20.000 ± 0.000 | 1.447 | 0.9596 ± 0.0138 | 0.9688 ± 0.0102 | 0.9923 ± 0.0044 | 0.5213 ± 0.0314 | [0.4614, 0.5800] | No | 0.5146 ± 0.0280 | 0.5150 ± 0.0429 |
| MLP (30-32-16-1) | No-IID (Dirichlet α=0.5) | ∞ (sin DP) | ∞ | 0.000 | 0.9623 ± 0.0131 | 0.9704 ± 0.0099 | 0.9935 ± 0.0049 | 0.5253 ± 0.0297 | [0.4659, 0.5847] | No | 0.5143 ± 0.0322 | 0.5163 ± 0.0187 |

### 5.3 Curvas de Entrenamiento y Gráficos Cuantitativos

- **Figura 1 (IID):** `resultados/fig1_curvas_ronda.png` (`resultados/fig1_curvas_ronda.pdf`).  
  *Pie de figura:* Evolución por ronda de comunicación federada (equivalente a 2 épocas centralizadas por ronda) de la pérdida BCE y exactitud en prueba bajo partición IID. Las bandas sombreadas indican $\pm 1$ DE sobre 10 repeticiones.
- **Figura 1b (No-IID):** `resultados/fig1_curvas_ronda_non_iid.png` (`resultados/fig1_curvas_ronda_non_iid.pdf`).  
  *Pie de figura:* Evolución por ronda en prueba bajo partición No-IID (Dirichlet $\alpha = 0.5$) frente al esquema centralizado.
- **Figura 2 (Compromiso privacidad-utilidad):** `resultados/fig2_privacidad_utilidad.png` (`resultados/fig2_privacidad_utilidad.pdf`).  
  *Pie de figura:* Exactitud y F1-score binario en test frente al $\varepsilon$ real alcanzado (escala logarítmica, $\delta = 1e-05$) con barras de error $\pm 1$ DE y líneas punteadas de referencia para FedAvg sin DP ($\varepsilon = \infty$).
- **Figura 3 (Efectividad del ataque MIA):** `resultados/fig3_mia_vs_epsilon.png` (`resultados/fig3_mia_vs_epsilon.pdf`).  
  *Pie de figura:* ROC-AUC y exactitud balanceada (5-fold CV) del ataque MIA por umbral de pérdida frente a $\varepsilon$, incluyendo siempre la línea de azar aleatorio (`0.50`) y el baseline centralizado ($\varepsilon = \infty$).

---

## 7. Análisis Comparativo y Discusión

Las comparaciones entre configuraciones aplican el criterio estadístico de solapamiento de intervalos al 95 % ($\text{media} \pm 1.96 \cdot \text{DE} / \sqrt{10}$) y el umbral conservador de **2 desviaciones estándar combinadas** ($|\Delta| > 2 \cdot \sqrt{\text{DE}_A^2 + \text{DE}_B^2}$) antes de afirmar superioridad o mayor degradación.

1. **Verificación del Presupuesto de Privacidad:**  
   La verificación programática sobre `resumen.csv` confirma que en las 24 configuraciones DP-SGD se cumplió $\varepsilon_{\text{real}} \le \varepsilon_{\text{objetivo}}$ (tolerancia $10^{-6}$, $\delta = 1e-05$).

2. **Centralizado vs. FedAvg sin Privacidad Diferencial:**  
   - **Regresión Logística (IID):** FedAvg sin DP obtuvo `0.9693 ± 0.0119` (IC 95 % `[0.9619, 0.9767]`) frente a `0.9711 ± 0.0211` (IC 95 % `[0.9580, 0.9841]`) en centralizado; diferencia `-0.0018` (`-0.18` pp), sus intervalos de confianza al 95 % se solapan; criterio $2\cdot\text{DE}_{\text{comb}}$: sin diferencia concluyente entre FedAvg (IID) y Centralizado (|Δ|=0.0018 ≤ 2·DE_comb=0.0484).
   - **Regresión Logística (No-IID (Dirichlet α=0.5)):** FedAvg sin DP obtuvo `0.9711 ± 0.0131` (IC 95 % `[0.9629, 0.9792]`) frente a `0.9711 ± 0.0211` (IC 95 % `[0.9580, 0.9841]`) en centralizado; diferencia `-0.0000` (`-0.00` pp), sus intervalos de confianza al 95 % se solapan; criterio $2\cdot\text{DE}_{\text{comb}}$: sin diferencia concluyente entre FedAvg (No-IID (Dirichlet α=0.5)) y Centralizado (|Δ|=0.0000 ≤ 2·DE_comb=0.0497).
   - **MLP (30-32-16-1) (IID):** FedAvg sin DP obtuvo `0.9649 ± 0.0143` (IC 95 % `[0.9560, 0.9738]`) frente a `0.9632 ± 0.0210` (IC 95 % `[0.9501, 0.9762]`) en centralizado; diferencia `+0.0018` (`+0.18` pp), sus intervalos de confianza al 95 % se solapan; criterio $2\cdot\text{DE}_{\text{comb}}$: sin diferencia concluyente entre FedAvg (IID) y Centralizado (|Δ|=0.0018 ≤ 2·DE_comb=0.0508).
   - **MLP (30-32-16-1) (No-IID (Dirichlet α=0.5)):** FedAvg sin DP obtuvo `0.9623 ± 0.0131` (IC 95 % `[0.9542, 0.9704]`) frente a `0.9632 ± 0.0210` (IC 95 % `[0.9501, 0.9762]`) en centralizado; diferencia `-0.0009` (`-0.09` pp), sus intervalos de confianza al 95 % se solapan; criterio $2\cdot\text{DE}_{\text{comb}}$: sin diferencia concluyente entre FedAvg (No-IID (Dirichlet α=0.5)) y Centralizado (|Δ|=0.0009 ≤ 2·DE_comb=0.0495).

3. **Compromiso Privacidad-Utilidad por Arquitectura:**  
   - **Regresión Logística (IID):** en $\varepsilon=0.5$ ($\sigma=25.673$) exactitud `0.9316 ± 0.0226` (sin diferencia concluyente entre FedAvg sin DP y DP ε=0.5 (|Δ|=0.0377 ≤ 2·DE_comb=0.0510)); en $\varepsilon=5$ ($\sigma=3.324$) `0.9623 ± 0.0144`; y en $\varepsilon=20$ ($\sigma=1.229$) `0.9614 ± 0.0156` (sin diferencia concluyente entre FedAvg sin DP y DP ε=20 (|Δ|=0.0079 ≤ 2·DE_comb=0.0392)).
   - **Regresión Logística (No-IID (Dirichlet α=0.5)):** en $\varepsilon=0.5$ ($\sigma=31.780$) exactitud `0.9272 ± 0.0274` (sin diferencia concluyente entre FedAvg sin DP y DP ε=0.5 (|Δ|=0.0439 ≤ 2·DE_comb=0.0608)); en $\varepsilon=5$ ($\sigma=4.069$) `0.9614 ± 0.0125`; y en $\varepsilon=20$ ($\sigma=1.447$) `0.9649 ± 0.0131` (sin diferencia concluyente entre FedAvg sin DP y DP ε=20 (|Δ|=0.0061 ≤ 2·DE_comb=0.0370)).
   - **MLP (30-32-16-1) (IID):** en $\varepsilon=0.5$ ($\sigma=25.673$) exactitud `0.8193 ± 0.0776` (sin diferencia concluyente entre FedAvg sin DP y DP ε=0.5 (|Δ|=0.1456 ≤ 2·DE_comb=0.1578)); en $\varepsilon=5$ ($\sigma=3.324$) `0.9430 ± 0.0242`; y en $\varepsilon=20$ ($\sigma=1.229$) `0.9474 ± 0.0234` (sin diferencia concluyente entre FedAvg sin DP y DP ε=20 (|Δ|=0.0175 ≤ 2·DE_comb=0.0549)).
   - **MLP (30-32-16-1) (No-IID (Dirichlet α=0.5)):** en $\varepsilon=0.5$ ($\sigma=31.780$) exactitud `0.8018 ± 0.0939` (sin diferencia concluyente entre FedAvg sin DP y DP ε=0.5 (|Δ|=0.1605 ≤ 2·DE_comb=0.1895)); en $\varepsilon=5$ ($\sigma=4.069$) `0.9561 ± 0.0160`; y en $\varepsilon=20$ ($\sigma=1.447$) `0.9596 ± 0.0138` (sin diferencia concluyente entre FedAvg sin DP y DP ε=20 (|Δ|=0.0026 ≤ 2·DE_comb=0.0381)).
   - **Comparación de degradación entre arquitecturas (IID, $\varepsilon=0.5$):** Regresión Logística cayó `0.0377` y MLP (30-32-16-1) cayó `0.1456` respecto a su línea base sin DP: sin diferencia concluyente entre degradación Regresión Logística y degradación MLP (30-32-16-1) (|Δ|=0.1079 ≤ 2·DE_comb=0.1659).
   - **Comparación de degradación entre arquitecturas (No-IID (Dirichlet α=0.5), $\varepsilon=0.5$):** Regresión Logística cayó `0.0439` y MLP (30-32-16-1) cayó `0.1605` respecto a su línea base sin DP: sin diferencia concluyente entre degradación Regresión Logística y degradación MLP (30-32-16-1) (|Δ|=0.1167 ≤ 2·DE_comb=0.1991).

4. **Efecto de la Heterogeneidad (IID vs. No-IID):**  
   - **Regresión Logística:** sin DP -> sin diferencia concluyente entre IID (sin DP) y No-IID (sin DP) (|Δ|=0.0018 ≤ 2·DE_comb=0.0354). En $\varepsilon=0.5$, No-IID requirió $\sigma=31.780$ frente a $\sigma=25.673$ en IID -> sin diferencia concluyente entre IID (ε=0.5) y No-IID (ε=0.5) (|Δ|=0.0044 ≤ 2·DE_comb=0.0711).
   - **MLP (30-32-16-1):** sin DP -> sin diferencia concluyente entre IID (sin DP) y No-IID (sin DP) (|Δ|=0.0026 ≤ 2·DE_comb=0.0388). En $\varepsilon=0.5$, No-IID requirió $\sigma=31.780$ frente a $\sigma=25.673$ en IID -> sin diferencia concluyente entre IID (ε=0.5) y No-IID (ε=0.5) (|Δ|=0.0175 ≤ 2·DE_comb=0.2436).

5. **Auditoría frente al Ataque de Inferencia de Pertenencia (MIA):**  
   En todas las configuraciones de `resumen.csv`, el `MIA AUC` por pérdida varió entre un mínimo de `0.5036 ± 0.0190` (`mlp__fedavg_dp__non_iid__eps_0.5`) y un máximo de `0.5277 ± 0.0259` (`mlp__centralized`), mientras que el `MIA Shadow AUC` se ubicó entre `0.4931` y `0.5228`. En `8` de `30` configuraciones el AUC quedó dentro de $0.5 \pm 2 \cdot \text{EE}$, y en `30` de `30` el IC 95 % por bootstrap incluyó `0.5`.

   **Conclusión metodológica sobre MIA y DP:** dado que el AUC de los modelos sin privacidad diferencial (`centralized` y `fedavg` con $\varepsilon = \infty$) NO es distinguible de `0.5` (sus intervalos incluyen `0.5` y/o permanecen dentro de $0.5 \pm 2\cdot\text{EE}$), **el experimento no permite concluir una reducción de fuga de membresía por DP-SGD**.

   Detalle en configuraciones representativas:
   - **Regresión Logística — Centralizado:** `MIA AUC = 0.5223 ± 0.0271` (`EE = 0.0086`, IC95% boot. `[0.4626, 0.5827]`, `Shadow AUC = 0.5019`): supera $0.5 \pm 2\cdot\text{EE}$; IC 95% bootstrap incluye 0.5 (no distinguible del azar).
   - **Regresión Logística — FedAvg IID (ε=∞):** `MIA AUC = 0.5208 ± 0.0280` (`EE = 0.0089`, IC95% boot. `[0.4610, 0.5812]`, `Shadow AUC = 0.5009`): supera $0.5 \pm 2\cdot\text{EE}$; IC 95% bootstrap incluye 0.5 (no distinguible del azar).
   - **Regresión Logística — DP IID (ε=0.5):** `MIA AUC = 0.5192 ± 0.0306` (`EE = 0.0097`, IC95% boot. `[0.4599, 0.5780]`, `Shadow AUC = 0.4960`): NO es distinguible del azar por $0.5 \pm 2\cdot\text{EE}$; IC 95% bootstrap incluye 0.5 (no distinguible del azar).
   - **Regresión Logística — DP IID (ε=20):** `MIA AUC = 0.5184 ± 0.0282` (`EE = 0.0089`, IC95% boot. `[0.4588, 0.5787]`, `Shadow AUC = 0.5012`): supera $0.5 \pm 2\cdot\text{EE}$; IC 95% bootstrap incluye 0.5 (no distinguible del azar).
   - **Regresión Logística — FedAvg No-IID (ε=∞):** `MIA AUC = 0.5217 ± 0.0282` (`EE = 0.0089`, IC95% boot. `[0.4619, 0.5818]`, `Shadow AUC = 0.5025`): supera $0.5 \pm 2\cdot\text{EE}$; IC 95% bootstrap incluye 0.5 (no distinguible del azar).
   - **Regresión Logística — DP No-IID (ε=0.5):** `MIA AUC = 0.5161 ± 0.0317` (`EE = 0.0100`, IC95% boot. `[0.4575, 0.5762]`, `Shadow AUC = 0.4931`): NO es distinguible del azar por $0.5 \pm 2\cdot\text{EE}$; IC 95% bootstrap incluye 0.5 (no distinguible del azar).
   - **Regresión Logística — DP No-IID (ε=20):** `MIA AUC = 0.5193 ± 0.0292` (`EE = 0.0092`, IC95% boot. `[0.4595, 0.5793]`, `Shadow AUC = 0.5009`): supera $0.5 \pm 2\cdot\text{EE}$; IC 95% bootstrap incluye 0.5 (no distinguible del azar).
   - **MLP (30-32-16-1) — Centralizado:** `MIA AUC = 0.5277 ± 0.0259` (`EE = 0.0082`, IC95% boot. `[0.4668, 0.5898]`, `Shadow AUC = 0.5228`): supera $0.5 \pm 2\cdot\text{EE}$; IC 95% bootstrap incluye 0.5 (no distinguible del azar).
   - **MLP (30-32-16-1) — FedAvg IID (ε=∞):** `MIA AUC = 0.5247 ± 0.0296` (`EE = 0.0094`, IC95% boot. `[0.4648, 0.5842]`, `Shadow AUC = 0.5147`): supera $0.5 \pm 2\cdot\text{EE}$; IC 95% bootstrap incluye 0.5 (no distinguible del azar).
   - **MLP (30-32-16-1) — DP IID (ε=0.5):** `MIA AUC = 0.5096 ± 0.0275` (`EE = 0.0087`, IC95% boot. `[0.4516, 0.5677]`, `Shadow AUC = 0.5083`): NO es distinguible del azar por $0.5 \pm 2\cdot\text{EE}$; IC 95% bootstrap incluye 0.5 (no distinguible del azar).
   - **MLP (30-32-16-1) — DP IID (ε=20):** `MIA AUC = 0.5201 ± 0.0310` (`EE = 0.0098`, IC95% boot. `[0.4599, 0.5794]`, `Shadow AUC = 0.5134`): supera $0.5 \pm 2\cdot\text{EE}$; IC 95% bootstrap incluye 0.5 (no distinguible del azar).
   - **MLP (30-32-16-1) — FedAvg No-IID (ε=∞):** `MIA AUC = 0.5253 ± 0.0297` (`EE = 0.0094`, IC95% boot. `[0.4659, 0.5847]`, `Shadow AUC = 0.5143`): supera $0.5 \pm 2\cdot\text{EE}$; IC 95% bootstrap incluye 0.5 (no distinguible del azar).
   - **MLP (30-32-16-1) — DP No-IID (ε=0.5):** `MIA AUC = 0.5036 ± 0.0190` (`EE = 0.0060`, IC95% boot. `[0.4446, 0.5620]`, `Shadow AUC = 0.5061`): NO es distinguible del azar por $0.5 \pm 2\cdot\text{EE}$; IC 95% bootstrap incluye 0.5 (no distinguible del azar).
   - **MLP (30-32-16-1) — DP No-IID (ε=20):** `MIA AUC = 0.5213 ± 0.0314` (`EE = 0.0099`, IC95% boot. `[0.4614, 0.5800]`, `Shadow AUC = 0.5146`): supera $0.5 \pm 2\cdot\text{EE}$; IC 95% bootstrap incluye 0.5 (no distinguible del azar).

---

## 10-11. Limitaciones y Conclusiones

### Limitaciones del Estudio
1. **Tamaño y separabilidad del dataset:** con 569 registros (`114` en test por repetición), pequeñas diferencias de exactitud representan pocas muestras (ver columna `n errores test (media)` en la Tabla 1) y la baja brecha de generalización limita la señal disponible para ataques MIA.
2. **Privacidad a nivel de registro vs. cliente:** DP-SGD protege registros individuales dentro de cada nodo hospitalario, no la sustitución simultánea de todos los pacientes de un nodo completo.
3. **Alcance del adversario y simulación:** la evaluación MIA contempla ataques de umbral de pérdida y `5` *shadow models* locales, bajo simulación síncrona en CPU sin latencia de red ni abandono de nodos.

### Conclusiones
Se reemplazó el prototipo previo por un experimento reproducible sobre **Breast Cancer Wisconsin (Diagnostic)** que compara entrenamiento centralizado, **FedAvg** y **FedAvg + DP-SGD** ($\delta = 1e-05$). Se ejecutaron **10 repeticiones** con semillas distintas (`42, 123, 456, 789, 1024, 2024, 3141, 4242, 5555, 7777`), utilizando un split estratificado 80/20 distinto en cada repetición (`10` splits distintos). En los esquemas con DP-SGD, Regresión Logística registró exactitudes entre `0.9272 ± 0.0274` (`non_iid`, $\varepsilon=0.5$) y `0.9649 ± 0.0124` (`non_iid`, $\varepsilon=10$); MLP (30-32-16-1) registró exactitudes entre `0.8018 ± 0.0939` (`non_iid`, $\varepsilon=0.5$) y `0.9596 ± 0.0138` (`non_iid`, $\varepsilon=20$). El `MIA AUC` observado sobre las 30 configuraciones abarcó desde `0.5036` (`mlp__fedavg_dp__non_iid__eps_0.5`) hasta `0.5277` (`mlp__centralized`); `8` de `30` configuraciones quedaron dentro de $0.5 \pm 2\cdot\text{EE}$ y en `30` de `30` el IC 95 % bootstrap incluyó `0.5`. Al no ser distinguibles de 0.5 los modelos sin DP, el experimento no permite concluir reducción por DP.

---

## 14. Referencias

- [1] M. Abadi, A. Chu, I. Goodfellow, H. B. McMahan, I. Mironov, K. Talwar, y L. Zhang. *Deep Learning with Differential Privacy*. Proceedings of ACM CCS, pp. 308–318, 2016.
- [2] H. B. McMahan, E. Moore, D. Ramage, S. Hampson, y B. A. y Arcas. *Communication-Efficient Learning of Deep Networks from Decentralized Data*. Proceedings of AISTATS, pp. 1273–1282, 2017.
- [3] I. Mironov, K. Talwar, y L. Zhang. *Rényi Differential Privacy of the Sampled Gaussian Mechanism*. arXiv:1908.10530, 2019.
- [4] B. Balle, G. Barthe, M. Gaboardi, J. Hsu, y T. Sato. *Hypothesis Testing Interpretations and Rényi Differential Privacy*. Proceedings of AISTATS, pp. 2496–2506, 2020.
- [5] S. Yeom, I. Giacomelli, M. Fredrikson, y S. Jha. *Privacy Risk in Machine Learning: Analyzing the Connection to Overfitting*. IEEE CSF, pp. 268–282, 2018.
- [6] R. Shokri, M. Stronati, C. Song, y V. Shmatikov. *Membership Inference Attacks Against Machine Learning Models*. IEEE S&P, pp. 3–18, 2017.
- [7] W. N. Street, W. H. Wolberg, y O. L. Mangasarian. *Nuclear feature extraction for breast tumor diagnosis*. SPIE, vol. 1905, pp. 861–870, 1993.
