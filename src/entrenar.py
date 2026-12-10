"""Ajusta un YOLO11n de vehículos para detectar gatos y perros."""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml
from ultralytics import YOLO

from comun import yaml_con_ruta_absoluta

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "vn-vehicle-yolo11n.pt"
DEFAULT_NAME = "yolo11n_vehiculos_gatos_perros"


def resolve_dataset_root(data_yaml: Path) -> Path:
    """Devuelve la raíz del dataset declarada en el YAML.

    Las rutas relativas se resuelven contra el directorio del YAML (no contra
    ~/datasets, que es lo que hace Ultralytics por defecto).
    """
    with data_yaml.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    root = Path(str(cfg.get("path", "")))
    return root if root.is_absolute() else (data_yaml.parent / root).resolve()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(ROOT / "configs" / "coco_gatos_perros.yaml"))
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL),
        help="Pesos iniciales. Por defecto, el detector de vehículos sin clases gato/perro.",
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--patience", type=int, default=12, help="Épocas sin mejora antes de detener.")
    parser.add_argument(
        "--device",
        default="",
        help="Vacío=automático (CUDA/MPS/CPU); mps=GPU Apple Silicon; 0=NVIDIA; cpu=procesador.",
    )
    parser.add_argument("--workers", type=int, default=4, help="0 si el dataloader se cuelga en macOS.")
    parser.add_argument(
        "--name", default=DEFAULT_NAME, help="Nombre de la corrida (carpeta dentro de runs/)."
    )
    args = parser.parse_args()

    data = Path(args.data)
    if not data.exists():
        raise FileNotFoundError(
            "No existe la configuración del dataset. Ejecuta primero: python src/descargar_dataset_coco.py"
        )
    dataset_root = resolve_dataset_root(data)
    if not (dataset_root / "images" / "train").is_dir():
        raise FileNotFoundError(
            f"No se encontraron imágenes de entrenamiento en {dataset_root}.\n"
            "Ejecuta primero: python src/descargar_dataset_coco.py"
        )

    weights = Path(args.model)
    if not weights.is_absolute() and not weights.exists():
        weights = ROOT / weights
    if not weights.exists():
        raise FileNotFoundError(
            f"No se encontró el modelo base {weights}.\n"
            "Ejecuta primero: python src/descargar_pesos_base.py"
        )

    model = YOLO(str(weights))
    clases_base = {int(k): v for k, v in model.names.items()}
    if any(nombre.lower() in {"cat", "dog", "gato", "perro"} for nombre in clases_base.values()):
        raise SystemExit(f"El modelo base contiene clases de gato/perro: {clases_base}")
    print(f"Modelo base: {weights.name} | clases: {clases_base}")

    data_ultralytics = yaml_con_ruta_absoluta(data)
    try:
        model.train(
            data=str(data_ultralytics),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device or None,
            workers=args.workers,
            seed=42,
            patience=args.patience,
            project=str(ROOT / "runs"),
            name=args.name,
            exist_ok=True,
            plots=True,
            save=True,
            verbose=True,
        )
    finally:
        data_ultralytics.unlink(missing_ok=True)

    save_dir = Path(model.trainer.save_dir)
    best = Path(model.trainer.best)
    print("Entrenamiento terminado. Resultados:", save_dir)
    if best.exists():
        print("Mejores pesos:", best)
    if model.metrics is not None:
        print(f"mAP50 (validación): {model.metrics.box.map50:.4f}")
        print(f"mAP50-95 (validación): {model.metrics.box.map:.4f}")


if __name__ == "__main__":
    main()
