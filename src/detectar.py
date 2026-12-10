"""Ejecuta detección en una imagen, carpeta o video."""
from __future__ import annotations
import argparse
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Ruta de imagen, carpeta o video.")
    parser.add_argument("--weights", default=str(ROOT / "runs" / "yolo11n_vehiculos_gatos_perros" / "weights" / "best.pt"))
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="")
    args = parser.parse_args()
    weights = Path(args.weights)
    if not weights.exists():
        raise FileNotFoundError(f"No se encontró {weights}. Entrena primero el modelo.")
    if not Path(args.source).exists():
        raise FileNotFoundError(f"No existe el archivo/carpeta: {args.source}")
    model = YOLO(str(weights))
    results = model.predict(source=args.source, conf=args.conf, device=args.device or None,
                            save=True, project=str(ROOT / "results"), name="predicciones", exist_ok=True)
    print(f"Predicciones guardadas en: {ROOT / 'results' / 'predicciones'}")
    print(f"Elementos procesados: {len(results)}")


if __name__ == "__main__":
    main()
