"""Analiza los errores del modelo ajustado sobre el conjunto de test.

Recorre las imágenes de test, compara las predicciones con las cajas oficiales y
clasifica cada detección como verdadero positivo (TP), falso positivo (FP) o falso
negativo (FN) usando IoU >= 0.5 y coincidencia de clase. También calcula AP50 con
el mismo criterio.

Genera:
- results/metricas/errores_test.json
- results/errores/*.jpg con las peores imágenes anotadas
- docs/figuras/errores_contacto.jpg (grilla de errores para el README)
- docs/figuras/predicciones_contacto.jpg (grilla de aciertos para el README)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun import (  # noqa: E402
    CLASS_NAMES,
    ap50,
    cargar_yaml,
    emparejar,
    grilla,
    imagenes_de,
    leer_etiquetas,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = ROOT / "runs" / "yolo11n_vehiculos_gatos_perros" / "weights" / "best.pt"
COLORES = {
    "gt_ok": (60, 170, 60),      # BGR verde: caja real detectada
    "gt_miss": (0, 140, 255),    # BGR naranja: caja real no detectada (FN)
    "pred_ok": (200, 120, 0),    # BGR azul: predicción correcta (TP)
    "pred_bad": (0, 0, 220),     # BGR rojo: predicción sin caja real (FP)
}


def dibujar(
    imagen: np.ndarray,
    gt: list[tuple[int, np.ndarray]],
    gt_ok: set[int],
    pred: list[tuple[int, np.ndarray, float]],
    pred_ok: set[int],
) -> np.ndarray:
    salida = imagen.copy()
    for idx, (cls, caja) in enumerate(gt):
        color = COLORES["gt_ok"] if idx in gt_ok else COLORES["gt_miss"]
        etiqueta = f"GT {CLASS_NAMES.get(cls, cls)}" + ("" if idx in gt_ok else " (no detectado)")
        x1, y1, x2, y2 = (int(v) for v in caja)
        cv2.rectangle(salida, (x1, y1), (x2, y2), color, 2)
        cv2.putText(salida, etiqueta, (x1, max(12, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    for idx, (cls, caja, conf) in enumerate(pred):
        color = COLORES["pred_ok"] if idx in pred_ok else COLORES["pred_bad"]
        etiqueta = f"{CLASS_NAMES.get(cls, cls)} {conf:.2f}" + ("" if idx in pred_ok else " (falsa)")
        x1, y1, x2, y2 = (int(v) for v in caja)
        cv2.rectangle(salida, (x1, y1), (x2, y2), color, 1)
        cv2.putText(salida, etiqueta, (x1, max(12, y1 - 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return salida


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--data", default=str(ROOT / "configs" / "coco_gatos_perros.yaml"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5, help="IoU mínimo para considerar una detección correcta.")
    parser.add_argument("--device", default="")
    parser.add_argument("--top", type=int, default=12, help="Cantidad de peores imágenes a guardar.")
    parser.add_argument("--aciertos", type=int, default=6, help="Aciertos a incluir en la grilla del README.")
    args = parser.parse_args()

    weights = Path(args.weights)
    if not weights.is_absolute() and not weights.exists():
        weights = ROOT / weights
    if not weights.exists():
        raise FileNotFoundError(f"No se encontró {weights}. Ejecuta primero src/entrenar.py")

    data_yaml = Path(args.data)
    root, test_rel = cargar_yaml(data_yaml)
    imagenes = imagenes_de(root, test_rel)
    if not imagenes:
        raise FileNotFoundError(f"No hay imágenes de test en {root / test_rel}")
    labels_dir = root / "labels" / Path(test_rel).name

    modelo = YOLO(str(weights))
    resultados = modelo.predict(
        source=[str(p) for p in imagenes],
        imgsz=args.imgsz,
        conf=args.conf,
        device=args.device or None,
        verbose=False,
        stream=False,
    )

    resumen = {nombre: {"tp": 0, "fp": 0, "fn": 0} for nombre in CLASS_NAMES.values()}
    total = {"tp": 0, "fp": 0, "fn": 0}
    gt_por_clase = {clase: 0 for clase in CLASS_NAMES}
    registros: dict[int, list[tuple[float, bool]]] = {clase: [] for clase in CLASS_NAMES}
    por_imagen = []
    aciertos: list[tuple[int, Path, np.ndarray]] = []

    for imagen_path, res in zip(imagenes, resultados):
        img = cv2.imread(str(imagen_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        gt = leer_etiquetas(labels_dir / f"{imagen_path.stem}.txt", w, h)
        for clase, _ in gt:
            gt_por_clase[clase] += 1

        cajas_pred: list[tuple[int, np.ndarray, float]] = []
        if res.boxes is not None and len(res.boxes) > 0:
            clases = res.boxes.cls.cpu().numpy().astype(int)
            cajas = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            for c, caja, p in zip(clases, cajas, confs):
                if int(c) in CLASS_NAMES:
                    cajas_pred.append((int(c), caja, float(p)))

        gt_ok_total: set[int] = set()
        pred_ok_total: set[int] = set()
        errores_clase = {0: {"tp": 0, "fp": 0, "fn": 0}, 1: {"tp": 0, "fp": 0, "fn": 0}}
        for clase in CLASS_NAMES:
            gt_c = [caja for c, caja in gt if c == clase]
            pred_idx = [i for i, (c, _, _) in enumerate(cajas_pred) if c == clase]
            pred_c = [cajas_pred[i][1] for i in pred_idx]
            ok_gt, ok_pred = emparejar(gt_c, pred_c, args.iou)
            tp, fp, fn = len(ok_gt), len(pred_c) - len(ok_gt), len(gt_c) - len(ok_gt)
            errores_clase[clase] = {"tp": tp, "fp": fp, "fn": fn}
            resumen[CLASS_NAMES[clase]]["tp"] += tp
            resumen[CLASS_NAMES[clase]]["fp"] += fp
            resumen[CLASS_NAMES[clase]]["fn"] += fn
            total["tp"] += tp
            total["fp"] += fp
            total["fn"] += fn
            for local_j, j_global in enumerate(pred_idx):
                registros[clase].append((cajas_pred[j_global][2], local_j in ok_pred))
            indices_gt = [k for k, (c, _) in enumerate(gt) if c == clase]
            for i in ok_gt:
                gt_ok_total.add(indices_gt[i])
            for j in ok_pred:
                pred_ok_total.add(pred_idx[j])

        score = 2 * (errores_clase[0]["fp"] + errores_clase[0]["fn"]) + (errores_clase[1]["fp"] + errores_clase[1]["fn"])
        por_imagen.append(
            {
                "imagen": imagen_path.name,
                "score": score,
                "gato": errores_clase[0],
                "perro": errores_clase[1],
            }
        )

        anotada = None
        tp_imagen = errores_clase[0]["tp"] + errores_clase[1]["tp"]
        if score > 0:
            anotada = dibujar(img, gt, gt_ok_total, cajas_pred, pred_ok_total)
            salida = ROOT / "results" / "errores" / imagen_path.name
            salida.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(salida), anotada)
        elif tp_imagen >= 2:
            aciertos.append((tp_imagen, imagen_path, dibujar(img, gt, gt_ok_total, cajas_pred, pred_ok_total)))
            if len(aciertos) > 30:
                aciertos.sort(key=lambda t: t[0], reverse=True)
                del aciertos[12:]

    ap_por_clase = {CLASS_NAMES[c]: ap50(registros[c], gt_por_clase[c]) for c in CLASS_NAMES}
    validos = [v for v in ap_por_clase.values() if v is not None]
    map50 = float(np.mean(validos)) if validos else None

    peores = sorted(por_imagen, key=lambda d: (d["score"], d["gato"]["fn"], d["gato"]["fp"]), reverse=True)[: args.top]
    salida_json = ROOT / "results" / "metricas" / "errores_test.json"
    salida_json.parent.mkdir(parents=True, exist_ok=True)
    salida_json.write_text(
        json.dumps(
            {
                "modelo": (
                    str(weights.resolve().relative_to(ROOT))
                    if weights.resolve().is_relative_to(ROOT)
                    else weights.name
                ),
                "tipo": "ajustado gato/perro (base de vehículos)",
                "split": "test",
                "iou_umbral": args.iou,
                "confianza": args.conf,
                "imagenes": len(imagenes),
                "instancias_gt_por_clase": {CLASS_NAMES[c]: n for c, n in gt_por_clase.items()},
                "global": total,
                "por_clase": resumen,
                "ap50_por_clase": {k: (round(v, 4) if v is not None else None) for k, v in ap_por_clase.items()},
                "map50_custom": round(map50, 4) if map50 is not None else None,
                "peores_imagenes": peores,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    rutas_peores = [ROOT / "results" / "errores" / d["imagen"] for d in peores]
    rutas_peores = [p for p in rutas_peores if p.exists()]
    grilla(rutas_peores, ROOT / "docs" / "figuras" / "errores_contacto.jpg")

    # Grilla de aciertos: las mejores imágenes anotadas sin errores.
    aciertos.sort(key=lambda t: t[0], reverse=True)
    rutas_aciertos: list[Path] = []
    for _, imagen_path, anotada in aciertos[: args.aciertos]:
        destino = ROOT / "results" / "errores" / f"acierto_{imagen_path.name}"
        cv2.imwrite(str(destino), anotada)
        rutas_aciertos.append(destino)
    grilla(rutas_aciertos, ROOT / "docs" / "figuras" / "predicciones_contacto.jpg")

    print(f"Modelo ajustado | imágenes: {len(imagenes)}")
    print(
        f"Global: TP={total['tp']} FP={total['fp']} FN={total['fn']} "
        f"(precisión={total['tp'] / max(1, total['tp'] + total['fp']):.3f}, "
        f"recall={total['tp'] / max(1, total['tp'] + total['fn']):.3f})"
    )
    for nombre_clase, c in resumen.items():
        ap = ap_por_clase.get(nombre_clase)
        ap_txt = f"{ap:.3f}" if ap is not None else "n/a"
        print(f"  {nombre_clase:<6} TP={c['tp']:<4} FP={c['fp']:<4} FN={c['fn']:<4} AP50={ap_txt}")
    print(f"  mAP50 (mismo criterio): {map50:.3f}" if map50 is not None else "  mAP50: n/a")
    print(f"\nResumen: {salida_json}")
    print(f"Errores: {ROOT / 'results' / 'errores'}")


if __name__ == "__main__":
    main()
