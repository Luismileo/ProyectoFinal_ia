# Plan de trabajo y criterios de control

1. **Verificación del entorno:** registrar versión de Python, RAM, CPU, GPU y espacio libre.
2. **Dataset:** ejecutar el descargador; revisar `resumen_dataset.json`; visualizar muestras de train/val/test y comprobar que los cuadros cubren animales completos.
3. **Integridad:** verificar que las particiones no compartan imágenes; test permanece fuera del entrenamiento.
4. **Baseline:** ejecutar `src/descargar_pesos_base.py` y `src/baseline.py` para medir el detector de vehículos sin ajustar sobre test (mAP50 gato/perro = 0, detecciones de vehículos y recall de localización ignorando la clase).
5. **Fine-tuning:** entrenar el YOLO11n de vehículos en las dos clases locales (gato=0, perro=1).
6. **Evaluación:** ejecutar `src/evaluar.py` y reportar mAP50, mAP50-95, precisión y recall en test, globales y por clase (`results/metricas/metricas_test.json` y `.csv`).
7. **Errores:** recopilar falsos positivos y falsos negativos, priorizando errores de gatos.
8. **Documentación:** notebooks reproducibles, README con resultados reales, dependencias y presentación.

## Decisiones técnicas

- Dataset base: COCO 2017 Instances; selección local de imágenes que contienen gatos y perros.
- Prioridad de selección: imágenes con gato; el perro se mantiene como clase secundaria necesaria.
- Clases locales: `0 gato`, `1 perro`.
- Modelo inicial: `danny2507/vn-vehicle-yolo11n` (YOLO11n de tráfico: car/motorbike/bus/truck, sin gato/perro; Apache-2.0).
- División: train/validation desde COCO train2017; test desde COCO val2017.
- No se comprometen imágenes ni pesos grandes al repositorio.
