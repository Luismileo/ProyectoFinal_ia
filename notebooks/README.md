# Notebooks del proyecto

Kernel del proyecto (registrado desde el entorno `.venv`, Python 3.12):

```bash
.venv/bin/python -m ipykernel install --user --name=proyecto-ia --display-name="Python (Proyecto IA)"
```

Orden y contenido:

1. `01_analisis_dataset.ipynb`: distribución de imágenes e instancias por split, muestras con cajas
   delimitadoras y balance de clases.
2. `02_entrenamiento_yolo.ipynb`: hiperparámetros reales de la corrida, curvas de pérdida y mAP,
   mejor época y clases del modelo base. No vuelve a entrenar.
3. `03_evaluacion_y_errores.ipynb`: métricas en test, comparación contra el modelo de vehículos sin
   ajustar, matriz de confusión, curva precisión-recall y ejemplos de errores y aciertos.

Los notebooks leen los artefactos reales del proyecto (`data/`, `runs/`, `results/`). No contienen
métricas inventadas. Para volver a ejecutarlos y refrescar las salidas:

```bash
source .venv/bin/activate
jupyter nbconvert --to notebook --execute --inplace notebooks/01_analisis_dataset.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_entrenamiento_yolo.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_evaluacion_y_errores.ipynb
```

Antes del notebook 03 hay que haber ejecutado `src/entrenar.py`, `src/evaluar.py`,
`src/analizar_errores.py` y `src/baseline.py`.
