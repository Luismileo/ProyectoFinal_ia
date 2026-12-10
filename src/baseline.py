"""Evalúa el modelo base de vehículos SIN ajustar sobre el conjunto de test.

Cuantifica la referencia obligatoria del proyecto:

- el modelo no tiene clases gato/perro, así que su mAP50 de gato/perro es 0;
- mide cuántos vehículos detecta en las imágenes de animales;
- mide el *recall de localización ignorando la clase* (si alguna caja predicha,
  sea del vehículo que sea, cubre al animal con IoU >= 0.5);
- guarda ejemplos anotados donde detecta vehículos e ignora al gato/perro.

Salidas:
    results/baseline_vehiculos/          imágenes anotadas de ejemplo
    results/metricas/baseline_vehiculos.json
    docs/figuras/baseline_ejemplos.jpg
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun import (  # noqa: E402
    CLASS_NAMES,
    cargar_yaml,
    emparejar,
    grilla,
    imagenes_de,
    leer_etiquetas,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = ROOT / "models" / "vn-vehicle-yolo11n.pt"


def dibujar(
    imagen: np.ndarray,
    preds: list[tuple[str, np.ndarray, float]],
    gt: list[tuple[int, np.ndarray]],
    gt_localizadas: set[int],
) -> np.ndarray:
    """Dibuja cajas de vehículos y cajas reales de gato/perro."""
    salida = imagen.copy()
    for nombre, caja, conf in preds:
        x1, y1, x2, y2 = (int(v) for v in caja)
        cv2.rectangle(salida, (x1, y1), (x2, y2), (200, 120, 0), 2)
        cv2.putText(
            salida,
            f"{nombre} {conf:.2f}",
            (x1, max(14, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (200, 120, 0),
            1,
            cv2.LINE_AA,
        )
    for idx, (cls, caja) in enumerate(gt):
        color = (60, 170, 60) if idx in gt_localizadas else (0, 140, 255)
        etiqueta = f"GT {CLASS_NAMES.get(cls, cls)}" + ("" if idx in gt_localizadas else " (ignorado)")
        x1, y1, x2, y2 = (int(v) for v in caja)
        cv2.rectangle(salida, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            salida,
            etiqueta,
            (x1, max(14, y1 - 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )
    return salida


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS), help="Checkpoint base de vehículos.")
    parser.add_argument("--data", default=str(ROOT / "configs" / "coco_gatos_perros.yaml"))
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5, help="IoU para el recall de localización.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="")
    parser.add_argument("--ejemplos", type=int, default=9, help="Imágenes anotadas a guardar.")
    args = parser.parse_args()

    weights = Path(args.weights)
    if not weights.is_absolute() and not weights.exists():
        weights = ROOT / weights
    if not weights.exists():
        raise FileNotFoundError(
            f"No se encontró {weights}. Ejecuta primero: python src/descargar_pesos_base.py"
        )

    data = Path(args.data)
    if not data.exists():
        raise FileNotFoundError(f"No se encontró {data}. Ejecuta primero src/descargar_dataset_coco.py")
    root, test_rel = cargar_yaml(data)
    imagenes = imagenes_de(root, test_rel)
    if not imagenes:
        raise FileNotFoundError(f"No hay imágenes de test en {root / test_rel}")
    labels_dir = root / "labels" / Path(test_rel).name

    model = YOLO(str(weights))
    nombres = {int(k): v for k, v in model.names.items()}
    if any(nombre.lower() in {"cat", "dog", "gato", "perro"} for nombre in nombres.values()):
        raise SystemExit(f"El modelo base contiene clases de gato/perro: {nombres}")

    resultados = model.predict(
        source=[str(p) for p in imagenes],
        imgsz=args.imgsz,
        conf=args.conf,
        device=args.device or None,
        verbose=False,
        stream=False,
    )

    detecciones = Counter()
    imagenes_con = Counter()
    localizadas = {clase: 0 for clase in CLASS_NAMES}
    instancias_gt = {clase: 0 for clase in CLASS_NAMES}
    total_detecciones = 0
    imagenes_con_alguna = 0
    candidatos: list[tuple[int, Path, np.ndarray, list, list, set[int]]] = []

    for imagen_path, res in zip(imagenes, resultados):
        img = cv2.imread(str(imagen_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        gt = leer_etiquetas(labels_dir / f"{imagen_path.stem}.txt", w, h)

        preds: list[tuple[str, np.ndarray, float]] = []
        if res.boxes is not None and len(res.boxes) > 0:
            cajas = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clases = res.boxes.cls.cpu().numpy().astype(int)
            for caja, conf, clase in zip(cajas, confs, clases):
                preds.append((nombres.get(int(clase), str(clase)), caja, float(conf)))

        if preds:
            imagenes_con_alguna += 1
            total_detecciones += len(preds)
        for nombre, _, _ in preds:
            detecciones[nombre] += 1
        for nombre in {p[0] for p in preds}:
            imagenes_con[nombre] += 1

        # Recall de localización: ¿alguna caja predicha cubre al animal, sin importar la clase?
        gt_localizadas: set[int] = set()
        if gt and preds:
            gt_localizadas, _ = emparejar([c for _, c in gt], [p[1] for p in preds], args.iou)
        for idx, (clase, _) in enumerate(gt):
            instancias_gt[clase] += 1
            if idx in gt_localizadas:
                localizadas[clase] += 1

        if preds:
            candidatos.append((len(preds), imagen_path, img, preds, gt, gt_localizadas))

    # AP50 de gato/perro: el modelo no puede emitir esas clases, así que es 0.
    # No hay predicciones de esas clases contra las que calcular una curva PR.
    ap_por_clase = {CLASS_NAMES[c]: 0.0 for c in CLASS_NAMES}
    map50 = 0.0

    resumen_loc = {}
    for clase, nombre in CLASS_NAMES.items():
        n = instancias_gt[clase]
        hit = localizadas[clase]
        resumen_loc[nombre] = {
            "instancias": n,
            "localizadas_ignorando_clase": hit,
            "recall_localizacion": round(hit / n, 4) if n else None,
        }
    total_gt = sum(instancias_gt.values())
    total_hit = sum(localizadas.values())
    resumen_loc["global"] = {
        "instancias": total_gt,
        "localizadas_ignorando_clase": total_hit,
        "recall_localizacion": round(total_hit / total_gt, 4) if total_gt else None,
    }

    # Guardar ejemplos con más detecciones de vehículos (muestran que mira tráfico, no animales).
    candidatos.sort(key=lambda t: t[0], reverse=True)
    out_dir = ROOT / "results" / "baseline_vehiculos"
    out_dir.mkdir(parents=True, exist_ok=True)
    guardadas: list[Path] = []
    for _, imagen_path, img, preds, gt, gt_localizadas in candidatos[: args.ejemplos]:
        anotada = dibujar(img, preds, gt, gt_localizadas)
        destino = out_dir / imagen_path.name
        cv2.imwrite(str(destino), anotada)
        guardadas.append(destino)
    grilla(guardadas, ROOT / "docs" / "figuras" / "baseline_ejemplos.jpg", columnas=3, alto=260)

    resumen = {
        "modelo": weights.name,
        "arquitectura": "YOLO11n",
        "dominio": "detección de vehículos en tráfico",
        "clases_modelo": nombres,
        "tiene_clases_gato_perro": False,
        "conjunto": "test",
        "imagenes_test": len(imagenes),
        "conf": args.conf,
        "iou_localizacion": args.iou,
        "instancias_gt": {CLASS_NAMES[c]: n for c, n in instancias_gt.items()},
        "detecciones_totales": total_detecciones,
        "detecciones_por_clase": dict(detecciones),
        "imagenes_con_deteccion_por_clase": dict(imagenes_con),
        "imagenes_con_alguna_deteccion": imagenes_con_alguna,
        "map50_gato_perro": map50,
        "ap50_por_clase": {k: (round(v, 4) if v is not None else None) for k, v in ap_por_clase.items()},
        "localizacion_ignorando_clase": resumen_loc,
        "ejemplos_guardados": [p.name for p in guardadas],
        "nota": (
            "El modelo base no tiene clases gato/perro: su mAP50 para esas clases es 0 por construcción. "
            "El recall de localización mide si alguna caja de vehículo cubre al animal con IoU >= "
            f"{args.iou}, aunque la clase sea incorrecta."
        ),
    }

    out_json = ROOT / "results" / "metricas" / "baseline_vehiculos.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")

    print("Baseline: modelo de vehículos SIN ajustar")
    print(f"  Imágenes de test: {len(imagenes)}")
    print(f"  Imágenes con alguna detección: {imagenes_con_alguna} ({imagenes_con_alguna / len(imagenes):.1%})")
    print(f"  Detecciones por clase: {dict(detecciones)}")
    print(f"  mAP50 gato/perro: {map50:.3f} (el modelo no tiene esas clases)")
    for nombre, datos in resumen_loc.items():
        recall = datos["recall_localizacion"]
        recall_txt = f"{recall:.3f}" if recall is not None else "n/a"
        print(
            f"  Localización {nombre:<6}: {datos['localizadas_ignorando_clase']}/"
            f"{datos['instancias']} (recall={recall_txt})"
        )
    print(f"\nResumen: {out_json}")
    print(f"Ejemplos: {out_dir}")


if __name__ == "__main__":
    main()
