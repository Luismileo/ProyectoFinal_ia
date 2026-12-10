"""Evalúa el mejor YOLO ajustado en el conjunto de prueba reservado."""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

from ultralytics import YOLO

from comun import yaml_con_ruta_absoluta

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default=str(ROOT / "runs" / "yolo11n_vehiculos_gatos_perros" / "weights" / "best.pt"))
    parser.add_argument("--data", default=str(ROOT / "configs" / "coco_gatos_perros.yaml"))
    parser.add_argument("--device", default="")
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    weights, data = Path(args.weights), Path(args.data)
    if not weights.exists():
        raise FileNotFoundError(f"No se encontró {weights}. Ejecuta primero src/entrenar.py")
    if not data.exists():
        raise FileNotFoundError(f"No se encontró {data}. Ejecuta primero src/descargar_dataset_coco.py")

    model = YOLO(str(weights))
    data_ultralytics = yaml_con_ruta_absoluta(data)
    try:
        metrics = model.val(
            data=str(data_ultralytics),
            split="test",
            imgsz=args.imgsz,
            device=args.device or None,
            project=str(ROOT / "results"),
            name="evaluacion_test",
            plots=True,
            exist_ok=True,
        )
    finally:
        data_ultralytics.unlink(missing_ok=True)

    box = metrics.box
    names = {int(k): v for k, v in (getattr(metrics, "names", None) or model.names).items()}
    filas = []
    for pos, class_id in enumerate(box.ap_class_index):
        p, r, ap50, ap = box.class_result(pos)
        filas.append(
            {
                "clase": names.get(int(class_id), str(class_id)),
                "precision": round(float(p), 4),
                "recall": round(float(r), 4),
                "f1": round(float(box.f1[pos]), 4),
                "map50": round(float(ap50), 4),
                "map50_95": round(float(ap), 4),
            }
        )

    resumen = {
        "split": "test",
        "imgsz": args.imgsz,
        "global": {
            "precision": round(float(box.mp), 4),
            "recall": round(float(box.mr), 4),
            "map50": round(float(box.map50), 4),
            "map50_95": round(float(box.map), 4),
        },
        "por_clase": filas,
    }

    out_dir = ROOT / "results" / "metricas"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metricas_test.json").write_text(
        json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (out_dir / "metricas_test.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["clase", "precision", "recall", "f1", "map50", "map50_95"])
        writer.writeheader()
        writer.writerows(filas)

    print("Resultados de prueba (test):")
    print(f"  mAP50:      {resumen['global']['map50']:.4f}")
    print(f"  mAP50-95:   {resumen['global']['map50_95']:.4f}")
    print(f"  Precisión:  {resumen['global']['precision']:.4f}")
    print(f"  Recall:     {resumen['global']['recall']:.4f}")
    if filas:
        print("\nDesglose por clase:")
        print(f"  {'clase':<8}{'P':>8}{'R':>8}{'F1':>8}{'mAP50':>8}{'mAP50-95':>10}")
        for fila in filas:
            print(
                f"  {fila['clase']:<8}{fila['precision']:>8.4f}{fila['recall']:>8.4f}"
                f"{fila['f1']:>8.4f}{fila['map50']:>8.4f}{fila['map50_95']:>10.4f}"
            )
    else:
        print("\nAdvertencia: no se calcularon métricas por clase (¿conjunto de test vacío?).")
    print(f"\nGuardado en: {out_dir / 'metricas_test.json'} y {out_dir / 'metricas_test.csv'}")
    print(f"Gráficos de Ultralytics en: {ROOT / 'results' / 'evaluacion_test'}")

    # Copiar las figuras clave a docs/figuras para embeberlas en el README.
    figuras = ROOT / "docs" / "figuras"
    figuras.mkdir(parents=True, exist_ok=True)
    copias = {
        "confusion_matrix_normalized.png": "matriz_confusion.png",
        "BoxPR_curve.png": "curva_pr.png",
    }
    for origen, destino in copias.items():
        ruta = ROOT / "results" / "evaluacion_test" / origen
        if ruta.exists():
            shutil.copyfile(ruta, figuras / destino)
            print(f"Figura: {figuras / destino}")


if __name__ == "__main__":
    main()
