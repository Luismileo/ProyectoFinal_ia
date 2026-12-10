# Detección de gatos y perros con YOLO11

Proyecto final de Inteligencia Artificial. El objetivo es **localizar y clasificar gatos y perros** en imágenes: el sistema dibuja una caja por animal y muestra la clase (`gato` o `perro`) con su confianza.

La particularidad del trabajo es el punto de partida: se usa un detector **entrenado para vehículos de tráfico**, que **no conoce las clases gato ni perro**, y se lo ajusta (*fine-tuning*) al problema. La comparación obligatoria contra ese mismo modelo **sin ajustar** se reporta con métricas y ejemplos.

## Resultados principales

| Modelo | mAP50 gato | mAP50 perro | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| Base de vehículos, **sin ajustar** | 0.000 | 0.000 | 0.000 | 0.000 |
| **Ajustado a gato/perro** | **0.820** | **0.642** | **0.731** | **0.545** |

Sobre el conjunto de test (349 imágenes, 420 animales), el modelo ajustado obtiene **mAP50 = 0.731** y **mAP50-95 = 0.545**. El modelo sin ajustar no puede emitir las clases gato/perro, por lo que su mAP para ellas es 0 por construcción; además, en esas mismas imágenes detecta 130 vehículos en 103 imágenes, evidencia de que está mirando los objetos equivocados.

El detalle, las curvas, la matriz de confusión, los ejemplos visuales y las hipótesis de error están en las secciones siguientes. Todos los números salen de artefactos generados por los scripts de este repositorio; no hay métricas estimadas a mano.

---

## 1. Problema y objetivos

Dado un modelo de detección de objetos preentrenado en un dominio ajeno (vehículos), se busca:

1. Adaptarlo a un dominio nuevo con solo dos clases: `gato` (0) y `perro` (1).
2. Evaluar la detección con métricas estándar (mAP50, mAP50-95, precisión, recall) globales y por clase.
3. Comparar contra el modelo original sin ajustar para cuantificar la mejora.
4. Analizar errores con ejemplos reales e hipótesis verificables.

El caso de uso es académico, pero el flujo (dataset → entrenamiento → evaluación → análisis) es el de un proyecto de visión por computadora real.

## 2. Dataset

### Fuente y descarga

Se usa **MS COCO 2017 Instances**, que tiene anotaciones oficiales de cajas delimitadoras para `cat` y `dog`.

- Fuente oficial: <https://cocodataset.org/#download>
- Categorías de COCO: <https://docs.ultralytics.com/datasets/detect/coco/>
- Anotaciones: `instances_train2017.json` y `instances_val2017.json`.
- IDs oficiales de COCO: gato = 17, perro = 18. El script los convierte a las clases locales **0 = gato** y **1 = perro**.

El dataset **no se coloca a mano**: lo descarga y construye `src/descargar_dataset_coco.py`, que baja solo las anotaciones y las imágenes seleccionadas (no los ZIP completos de COCO). Las imágenes quedan cacheadas en `data/raw/` y el dataset YOLO se genera en `data/coco_gatos_perros/`.

La selección prioriza imágenes con gatos e incluye imágenes solo de perro para que el modelo aprenda ambas clases. No se descarga COCO completo (118.287 imágenes de train y 5.000 de val): sería innecesario para este objetivo.

### Particiones

Las imágenes de `train2017` se dividen en entrenamiento y validación con semilla fija. Las imágenes de `val2017` se reservan como **test** y nunca se usan para entrenar ni para elegir épocas.

| Split | Imágenes | Instancias gato | Instancias perro | Imágenes con gato | Imágenes con perro |
|---|---:|---:|---:|---:|---:|
| train | 2.125 | 1.853 | 773 | 1.601 | 605 |
| val | 375 | 316 | 137 | 274 | 113 |
| test | 349 | 202 | 218 | 184 | 177 |

![Distribución del dataset](docs/figuras/dataset_distribucion.png)

![Muestras con cajas](docs/figuras/dataset_muestras.jpg)

**Integridad:** las particiones no comparten imágenes. El script verifica que ningún archivo de train/val aparezca en test. El conjunto de test quedó en 349 imágenes porque `val2017` no contiene más imágenes con gato o perro; no es un recorte arbitrario.

**Advertencia honesta sobre la distribución:** el entrenamiento está sesgado hacia gatos (1.853 de 2.626 instancias, 71 %), mientras que test está casi balanceado (202 gatos y 218 perros). Esa diferencia es parte del experimento y explica varios errores que se analizan más abajo. No se balanceó el dataset para no ocultar el efecto.

## 3. Modelo base y estrategia

### Por qué un detector de vehículos

El enunciado pide partir de un modelo de un dominio **no relacionado** con gatos/perros y comparar contra el modelo sin ajustar. Se eligió [`danny2507/vn-vehicle-yolo11n`](https://huggingface.co/danny2507/vn-vehicle-yolo11n):

- Arquitectura **YOLO11n** (Ultralytics), licencia **Apache-2.0**.
- Entrenado para tráfico: clases `car`, `motorbike`, `bus`, `truck`.
- **No tiene clases gato ni perro.** Su cabeza de salida no puede representar animales.
- Checkpoint descargado y verificado por `src/descargar_pesos_base.py` (tamaño y SHA256), con metadatos en `models/pesos_base.json`.
- 2.590.620 parámetros en el checkpoint base.

Esto hace la comparación exigida más fuerte: no es un modelo COCO que ya “sabe” lo que es un gato y solo se reetiqueta. Es un detector de otro dominio.

### Transferencia y reemplazo de cabeza

Al entrenar con el dataset local, Ultralytics **reemplaza automáticamente la cabeza de 4 clases por una de 2** (`gato`, `perro`) y ajusta todo el modelo. El backbone conserva rasgos visuales genéricos (bordes, texturas, formas), pero la salida se aprende desde cero para las nuevas clases. El modelo final tiene 2.582.542 parámetros.

Es importante no exagerar: parte del backbone pudo haberse preentrenado originalmente en un dataset genérico antes del ajuste a vehículos. Lo que sí es verificable es que **la cabeza del modelo base no contiene gato/perro** y que el modelo, tal como se descarga, no puede detectarlos.

### Configuración del entrenamiento

| Parámetro | Valor |
|---|---|
| Punto de partida | `models/vn-vehicle-yolo11n.pt` |
| Épocas | 40 |
| Tamaño de imagen | 640 |
| Batch | 8 |
| Dispositivo | `mps` (Apple M4, 16 GB) |
| Workers | 4 |
| Semilla | 42 |
| Early stopping | paciencia 12 |
| Duración real | 76,6 min (~115 s/época con validación) |

Comando exacto:

```bash
python src/entrenar.py --epochs 40 --imgsz 640 --batch 8 --device mps --workers 4
```

El mejor checkpoint quedó en `runs/yolo11n_vehiculos_gatos_perros/weights/best.pt`.

## 4. Resultados en validación

La mejor época fue la **36**, elegida por mAP50-95:

| Métrica (val, época 36) | Valor |
|---|---:|
| mAP50 | 0.7285 |
| mAP50-95 | 0.5203 |
| Precisión | 0.7736 |
| Recall | 0.6501 |

En la última validación (época 40) el desglose por clase fue:

| Clase | Imágenes | Instancias | Precisión | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|
| gato | 274 | 316 | 0.829 | 0.804 | 0.862 | 0.647 |
| perro | 113 | 137 | 0.721 | 0.496 | 0.596 | 0.393 |
| global | 375 | 453 | 0.728 | 0.704 | 0.721 | 0.518 |

![Curvas de entrenamiento](docs/figuras/curvas_entrenamiento.png)

Las curvas muestran una mejora sostenida hasta cerca de la época 30 y luego oscilaciones pequeñas. No hay señales claras de sobreajuste severo: la pérdida de validación no se dispara. La brecha gato/perro ya aparece en validación y se confirma en test.

## 5. Resultados en test

Test es el conjunto reservado de `val2017`, nunca usado para entrenar ni para elegir la época. Se evaluó con `model.val()` y los resultados quedaron en `results/metricas/metricas_test.json` y `.csv`.

### Global y por clase

| Clase | Precisión | Recall | F1 | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|
| gato | 0.739 | 0.852 | 0.791 | **0.820** | **0.620** |
| perro | 0.737 | 0.528 | 0.615 | **0.642** | **0.471** |
| **global** | **0.738** | **0.690** | — | **0.731** | **0.545** |

Lectura rápida:

- **Gato funciona muy bien**: mAP50 0.82 y recall 0.85. Es la clase prioritaria del proyecto.
- **Perro es claramente más débil**: mAP50 0.64 y recall 0.53. La precisión es similar a la de gato, pero se le escapan muchos perros.
- El rendimiento en test (mAP50 0.731) es coherente con validación (0.729), así que no hay indicios de que la época elegida esté sobreajustada al split de validación.

### Comparación contra el modelo sin ajustar

| Modelo | mAP50 gato | mAP50 perro | mAP50 | mAP50-95 | Recall test |
|---|---:|---:|---:|---:|---:|
| Base de vehículos, sin ajustar | 0.000 | 0.000 | 0.000 | 0.000 | — |
| Ajustado a gato/perro | 0.820 | 0.642 | 0.731 | 0.545 | 0.690 |

El baseline no es un modelo “malo” en abstracto: es un detector de vehículos competente aplicado al problema equivocado. Sobre las 349 imágenes de test:

- Detecta **130 vehículos** (45 `car`, 34 `motorbike`, 44 `truck`, 7 `bus`) en **103 imágenes (29,5 %)**.
- Su **recall de localización ignorando la clase** (¿alguna caja de vehículo cubre al animal con IoU ≥ 0,5?) es **26/420 = 6,2 %** (gato 4,0 %, perro 8,3 %). Es decir, incluso cuando “mira” donde está el animal, casi siempre lo etiqueta como vehículo.
- No puede emitir `gato` ni `perro`, así que su mAP50 para ambas clases es 0.

La comparación cuantifica la brecha que cierra el fine-tuning: **de 0 a 0.731 mAP50**.

![Ejemplos del modelo sin ajustar](docs/figuras/baseline_ejemplos.jpg)

En `results/baseline_vehiculos/` y `results/metricas/baseline_vehiculos.json` están los ejemplos y el detalle completo.

### Matriz de confusión y curva precisión-recall

![Matriz de confusión normalizada](docs/figuras/matriz_confusion.png)

![Curva precisión-recall](docs/figuras/curva_pr.png)

La diagonal está dominada por las clases correctas, pero se ve la asimetría: los gatos se recuperan mucho mejor que los perros. La matriz también muestra detecciones de fondo (falsos positivos) en ambas clases.

## 6. Análisis de errores

Además de `model.val()`, se corrió un conteo propio con umbral de confianza 0,25 e IoU 0,5 (`src/analizar_errores.py`), que permite descomponer los errores. Los conteos pueden diferir levemente de mAP porque mAP integra toda la curva precisión-recall; sirven para entender *qué tipo* de error domina.

| Clase | TP | FP | FN |
|---|---:|---:|---:|
| gato | 177 | 88 | 25 |
| perro | 127 | 57 | 91 |
| **global** | **304** | **145** | **116** |

Al emparejar las cajas sin exigir la clase, los 145 falsos positivos se separan en:

- **~112 detecciones de fondo**: 60 predichas como gato y 52 como perro, sin ningún animal en esa región.
- **~32 confusiones gato ↔ perro**: 27 perros predichos como gato y 5 gatos predichos como perro.

Los 116 falsos negativos se separan en:

- **19 gatos no localizados** y **64 perros no localizados**.
- **32 animales localizados pero con la clase equivocada** (los mismos 27 + 5 de arriba), que cuentan como FN para su clase real.

### Ejemplos de errores y aciertos

![Grilla de errores](docs/figuras/errores_contacto.jpg)

En la grilla de errores: verde = caja real detectada, naranja = animal real no detectado (FN), azul = predicción correcta, rojo = predicción sin caja real (FP).

![Grilla de aciertos](docs/figuras/predicciones_contacto.jpg)

Las imágenes anotadas individuales quedan en `results/errores/`.

### Hipótesis de error (con evidencia)

1. **Los perros pequeños o lejanos se pierden.** El área mediana de los perros no detectados es **15.563 px²**, frente a **40.701 px²** en los perros detectados. En gatos la brecha es menor (41.082 vs 69.032 px²), consistente con que el gato es la clase dominante. Un objeto pequeño ocupa pocos píxeles útiles y el modelo lo descarta.
2. **Sesgo hacia el gato por desbalance del entrenamiento.** Hay 1.853 instancias de gato contra 773 de perro en train (71 % gato). En test la proporción se invierte casi a la par. Eso explica que 27 perros se etiqueten como gato y que el recall de perro (0,53) sea mucho menor que el de gato (0,85).
3. **Confusión gato/perro en animales ambiguos o parcialmente ocluidos.** Cuerpos tumbados, borrosos, en sombra o vistos de espaldas comparten forma y textura. La matriz de confusión muestra que esta confusión existe pero es minoritaria frente a los objetos no detectados.
4. **Falsos positivos sobre texturas y formas de fondo.** Aparecen 112 cajas de fondo, a confianza media ~0,5. Son regiones con pelaje, almohadones, mantas o formas redondeadas que se parecen a un animal. El umbral 0,25 es permisivo: subirlo reduce FP pero también recall.
5. **Oclusiones y grupos.** Cuando hay varios animales juntos, las cajas se superponen y el emparejamiento uno-a-uno deja animales sin detectar o duplicados. Las imágenes con más errores del JSON suelen ser escenas con varios animales o animales muy juntos.
6. **Animales cortados por el borde de la imagen.** COCO etiqueta solo la parte visible; si el animal está truncado, la caja es ambigua y el modelo puede dudar entre detectarlo y no detectarlo.
7. **Anotaciones oficiales como ruido de referencia.** Se usan las cajas de COCO sin curación manual. Si una caja oficial es imprecisa o incluye varias partes, parte del “error” es en realidad desacuerdo con la etiqueta, no fallo del detector.

Las peores imágenes priorizando errores de gato quedan registradas en `results/metricas/errores_test.json` (campo `peores_imagenes`), por ejemplo escenas con varios gatos y falsos positivos múltiples.

## 7. Limitaciones

- **Una sola corrida, una sola semilla.** No se reportan medias ni desvíos entre repeticiones; las diferencias de pocas centésimas no deben interpretarse como mejoras significativas.
- **Test pequeño y no perfectamente representativo.** 349 imágenes y 420 instancias permiten conclusiones razonables, pero no equivalen a un benchmark. Además, la distribución de test (balanceada) difiere de train (sesgada a gato).
- **Solo dos clases y un dominio acotado.** No se evaluó en fotos reales de usuarios, razas difíciles, animales nocturnos ni imágenes de baja calidad.
- **El baseline no puede detectar gato/perro por diseño.** La comparación es válida como referencia de “modelo sin ajustar”, pero el 0 no significa que el detector sea inútil: detecta vehículos correctamente en su dominio.
- **Umbral de confianza fijo en el conteo de errores.** El análisis de FP/FN usa 0,25; otras aplicaciones podrían priorizar precisión (umbral más alto) o recall (más bajo). Las curvas PR permiten elegir otro punto.
- **El modelo no está calibrado para producción.** No se midió latencia, tamaño en disco ni comportamiento en video más allá de la inferencia básica.

## 8. Conclusiones

1. **El fine-tuning funciona y cierra una brecha grande.** Un detector de vehículos sin clases de animales pasa de mAP50 = 0 a **mAP50 = 0.731** en test, con **mAP50-95 = 0.545**.
2. **Gato se aprende mucho mejor que perro.** mAP50 0.820 vs 0.642, y recall 0.852 vs 0.528. El desbalance del dataset (71 % gato en train) es la hipótesis principal, apoyada por las confusiones perro→gato y por el menor tamaño de los perros no detectados.
3. **El modelo sin ajustar no es una alternativa viable para este problema.** No solo da mAP 0: en 29,5 % de las imágenes detecta vehículos, y su recall de localización ignorando clase es apenas 6,2 %.
4. **Los errores dominantes no son confusiones entre clases, sino animales no detectados y falsos positivos de fondo.** Mejorar el modelo pasa más por datos y umbrales (más perros, más escenas pequeñas/ocluidas, ajuste de confianza) que por separar mejor gato de perro.
5. **El pipeline es reproducible de punta a punta.** Dataset descargado por script, entrenamiento con semilla fija, evaluación y análisis de errores sobre artefactos guardados, notebooks que leen los resultados reales.

## 9. Reproducción

### Requisitos

Python 3.12 de 64 bits y [`uv`](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

En Windows, reemplazar `.venv/bin/python` por `.venv\Scripts\python.exe`. También funciona con `python -m venv` + `pip install -r requirements.txt`.

Versiones usadas en esta entrega: Python 3.12.14, torch 2.15.0, ultralytics 8.4.231, numpy 2.5.5, pandas 3.1.2, matplotlib 3.11.2, OpenCV 5.1.0, macOS en Apple M4 (16 GB, MPS).

### Orden de ejecución

```bash
# 1. Dataset (descarga anotaciones e imágenes seleccionadas de COCO)
python src/descargar_dataset_coco.py

# 2. Checkpoint base de vehículos (verifica SHA256 y que no tenga gato/perro)
python src/descargar_pesos_base.py

# 3. Baseline del modelo sin ajustar
python src/baseline.py --device mps

# 4. Entrenamiento (en Apple Silicon; usar --device 0 en NVIDIA o --device cpu)
python src/entrenar.py --epochs 40 --imgsz 640 --batch 8 --device mps --workers 4

# 5. Evaluación en test + figuras para el informe
python src/evaluar.py --device mps

# 6. Análisis de errores y grillas
python src/analizar_errores.py --device mps

# 7. Detección sobre una imagen, carpeta o video
python src/detectar.py "ruta/a/imagen.jpg"
```

Tiempos de referencia en este equipo: ~2 min por época (76,6 min las 40 épocas), ~1 min de evaluación, ~3 min de baseline y ~5 min de análisis de errores.

### Notebooks

Los notebooks leen los artefactos reales y no contienen métricas inventadas. Orden:

1. `notebooks/01_analisis_dataset.ipynb`: distribución, muestras y balance.
2. `notebooks/02_entrenamiento_yolo.ipynb`: hiperparámetros, curvas y mejor época. No vuelve a entrenar.
3. `notebooks/03_evaluacion_y_errores.ipynb`: métricas en test, comparación con el baseline, matriz de confusión, curvas y errores.

Para refrescar sus salidas:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_analisis_dataset.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_entrenamiento_yolo.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_evaluacion_y_errores.ipynb
```

El notebook 03 requiere haber corrido antes `entrenar.py`, `evaluar.py`, `analizar_errores.py` y `baseline.py`.

### Artefactos generados

- `data/coco_gatos_perros/`: dataset YOLO y `resumen_dataset.json`.
- `models/vn-vehicle-yolo11n.pt` y `models/pesos_base.json`: checkpoint base verificado.
- `runs/yolo11n_vehiculos_gatos_perros/`: pesos (`best.pt`, `last.pt`), `results.csv` y gráficos de Ultralytics.
- `results/metricas/metricas_test.json` y `.csv`: métricas en test.
- `results/metricas/baseline_vehiculos.json`: baseline sin ajustar.
- `results/metricas/errores_test.json`: TP/FP/FN, AP50 propio y peores imágenes.
- `results/evaluacion_test/`: matrices y curvas de `model.val()`.
- `results/baseline_vehiculos/`, `results/errores/`, `results/predicciones/`: imágenes anotadas.
- `docs/figuras/`: figuras embebidas en este README.

## 10. Estructura del repositorio

```text
ProyectoFinal_ia/
├── configs/coco_gatos_perros.yaml      # dataset con ruta relativa (generado)
├── data/                               # dataset local (ignorado por git)
│   ├── raw/                            # anotaciones y caché de imágenes COCO
│   └── coco_gatos_perros/              # images/, labels/, resumen_dataset.json
├── docs/
│   ├── enunciado_profesor.pdf
│   ├── figuras/                        # figuras del README
│   └── plan_trabajo.md
├── models/                             # checkpoint base y metadatos (ignorado por git)
├── notebooks/                          # 01 dataset, 02 entrenamiento, 03 evaluación
├── results/                            # métricas y artefactos generados
├── runs/                               # corridas de Ultralytics (ignorado por git)
├── src/
│   ├── comun.py                        # utilidades de dataset, etiquetas y métricas
│   ├── descargar_dataset_coco.py
│   ├── descargar_pesos_base.py
│   ├── baseline.py
│   ├── entrenar.py
│   ├── evaluar.py
│   ├── analizar_errores.py
│   └── detectar.py
├── requirements.txt
├── INICIAR_PROYECTO.txt
└── README.md
```

## 11. Licencias y uso de datos

- El checkpoint base es Apache-2.0 según su ficha de Hugging Face.
- Las imágenes y anotaciones de COCO tienen sus propias licencias y términos de uso; revisarlos antes de redistribuir el dataset. Este repositorio no incluye las imágenes.
- El código de este proyecto se entrega con fines académicos.
