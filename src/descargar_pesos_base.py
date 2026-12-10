"""Descarga y verifica el checkpoint base de vehículos (sin clases gato/perro).

El modelo de partida es un YOLO11n ajustado a tráfico vehicular
(`car`, `motorbike`, `bus`, `truck`). No tiene clases de animales, que es lo
que exige el proyecto: partir de un dominio no relacionado y transferir a
gato/perro mediante fine-tuning.

Uso:
    python src/descargar_pesos_base.py
    python src/descargar_pesos_base.py --force   # vuelve a descargar
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "models" / "vn-vehicle-yolo11n.pt"
DEFAULT_URL = "https://huggingface.co/danny2507/vn-vehicle-yolo11n/resolve/main/yolo11n_vn_v2_deploy.pt"
DEFAULT_SHA256 = "abd6f9ca1d0c24e652b9ea5c80d1488b3a11a0d6dcb62b95e09dcfa3006542cf"
DEFAULT_BYTES = 5517059
METADATA = ROOT / "models" / "pesos_base.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for bloque in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(bloque)
    return digest.hexdigest()


def descargar(url: str, destino: Path) -> None:
    destino.parent.mkdir(parents=True, exist_ok=True)
    parcial = destino.with_suffix(destino.suffix + ".part")
    print(f"Descargando {url}")
    request = Request(url, headers={"User-Agent": "proyecto-ia/1.0"})
    with urlopen(request, timeout=120) as respuesta, parcial.open("wb") as f:
        total = int(respuesta.headers.get("Content-Length", 0) or 0)
        leido = 0
        while True:
            bloque = respuesta.read(1024 * 1024)
            if not bloque:
                break
            f.write(bloque)
            leido += len(bloque)
            if total:
                print(f"\r  {leido / total * 100:5.1f}% ({leido / 1024 / 1024:.1f} MB)", end="")
    print()
    parcial.replace(destino)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(DEFAULT_OUT))
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--sha256", default=DEFAULT_SHA256)
    parser.add_argument("--bytes", type=int, default=DEFAULT_BYTES)
    parser.add_argument("--force", action="store_true", help="Descargar aunque el archivo ya exista.")
    args = parser.parse_args()

    destino = Path(args.output)
    if destino.exists() and not args.force:
        print(f"Ya existe {destino} (usar --force para volver a descargar).")
    else:
        descargar(args.url, destino)

    tamano = destino.stat().st_size
    if tamano != args.bytes:
        raise SystemExit(f"Tamaño inesperado: {tamano} bytes (se esperaban {args.bytes}).")
    hash_real = sha256_file(destino)
    if hash_real.lower() != args.sha256.lower():
        raise SystemExit(f"SHA256 no coincide:\n  real:    {hash_real}\n  esperado: {args.sha256}")
    print(f"OK: {destino} ({tamano / 1024 / 1024:.1f} MB)")
    print(f"SHA256: {hash_real}")

    from ultralytics import YOLO

    modelo = YOLO(str(destino))
    clases = {int(k): v for k, v in modelo.names.items()}
    if any(nombre.lower() in {"cat", "dog", "gato", "perro"} for nombre in clases.values()):
        raise SystemExit(f"El checkpoint contiene clases de gato/perro: {clases}")
    print(f"Clases del modelo base: {clases}")

    METADATA.parent.mkdir(parents=True, exist_ok=True)
    METADATA.write_text(
        json.dumps(
            {
                "modelo": "danny2507/vn-vehicle-yolo11n",
                "arquitectura": "YOLO11n",
                "dominio": "detección de vehículos en tráfico (Vietnam)",
                "clases": clases,
                "tiene_clases_gato_perro": False,
                "licencia": "Apache-2.0",
                "url": args.url,
                "sha256": hash_real,
                "bytes": tamano,
                "descargado_en": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Metadatos: {METADATA}")


if __name__ == "__main__":
    main()
