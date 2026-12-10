Aquí se generan los resultados al ejecutar los scripts. No contiene métricas inventadas.

- `metricas/metricas_test.json` y `metricas/metricas_test.csv`: mAP50, mAP50-95, precisión, recall y F1 globales y por clase del modelo ajustado en test (generados por `src/evaluar.py`).
- `metricas/baseline_vehiculos.json`: evaluación del modelo de vehículos **sin ajustar** sobre test, con mAP50 de gato/perro = 0 y recall de localización ignorando la clase (generado por `src/baseline.py`).
- `metricas/errores_test.json`: TP/FP/FN por clase, AP50 propio y peores imágenes del modelo ajustado (generado por `src/analizar_errores.py`).
- `models/pesos_base.json`: origen, clases y SHA256 del checkpoint base.
- `evaluacion_test/`: gráficos y artefactos de `model.val()` (matriz de confusión, curvas PR/F1).
- `baseline_vehiculos/`: imágenes de test con las predicciones del modelo sin ajustar.
- `errores/`: imágenes anotadas con aciertos y errores del modelo ajustado.
- `predicciones/`: imágenes de salida de `src/detectar.py`.
