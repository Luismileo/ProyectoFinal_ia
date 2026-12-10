"""Descarga y prepara un subconjunto de COCO 2017 para detección de gatos/perros.

Usa las cajas oficiales de COCO. Selecciona imágenes con gatos y perros, priorizando
imágenes que contienen gatos. Separa train2017 en train/val y reserva val2017 como test.
No descarga los ZIP gigantes de imágenes completos: baja solo las imágenes seleccionadas.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "coco_gatos_perros"
ANNOTATIONS_URL = "https://images.cocodataset.org/annotations/annotations_trainval2017.zip"
COCO_CATEGORIES = {17: 0, 18: 1}  # COCO category IDs: cat=17, dog=18
CLASS_NAMES = {0: "gato", 1: "perro"}


def coco_urls(url: str) -> list[str]:
    """Devuelve URLs candidatas para un recurso de COCO.

    `images.cocodataset.org` es un alias de un bucket S3 cuyo certificado no cubre ese
    dominio, así que HTTPS falla al verificar el nombre. Se usa el endpoint path-style de
    S3 (certificado válido) y se deja HTTP como respaldo, igual que los enlaces oficiales.
    """
    if url.startswith("http://"):
        https = "https://" + url[len("http://"):]
    else:
        https = url
    candidates = []
    if https.startswith("https://images.cocodataset.org/"):
        candidates.append(
            https.replace(
                "https://images.cocodataset.org/",
                "https://s3.amazonaws.com/images.cocodataset.org/",
                1,
            )
        )
    candidates.append(https)
    candidates.append("http://" + https[len("https://"):] if https.startswith("https://") else https)
    return list(dict.fromkeys(candidates))


def download_file(urls: str | list[str], destination: Path, retries: int = 3) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        return
    urls = [urls] if isinstance(urls, str) else urls
    last_error: Exception | None = None
    for url in urls:
        for attempt in range(retries):
            try:
                req = Request(url, headers={"User-Agent": "IA-Course-Project/1.0"})
                with urlopen(req, timeout=60) as response, destination.open("wb") as out:
                    shutil.copyfileobj(response, out)
                return
            except (HTTPError, URLError, TimeoutError, OSError) as exc:
                last_error = exc
                if destination.exists():
                    destination.unlink()
                if attempt == retries - 1:
                    break
                time.sleep(2 ** attempt)
    raise RuntimeError(f"No se pudo descargar {urls[0]}: {last_error}") from last_error


def load_coco_annotations(split: str) -> dict:
    annotation_file = RAW / "annotations" / f"instances_{split}2017.json"
    if not annotation_file.exists():
        archive = RAW / "annotations_trainval2017.zip"
        download_file(coco_urls(ANNOTATIONS_URL), archive)
        (RAW / "annotations").mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as zf:
            wanted = f"annotations/instances_{split}2017.json"
            if wanted not in zf.namelist():
                raise RuntimeError(f"No se encontró {wanted} en el ZIP oficial de COCO.")
            zf.extract(wanted, RAW)
    with annotation_file.open("r", encoding="utf-8") as f:
        return json.load(f)


def select_images(coco: dict, limit: int, cat_ratio: float, seed: int) -> list[dict]:
    """Selecciona imágenes priorizando las que tienen gato; conserva perros como clase."""
    image_by_id = {im["id"]: im for im in coco["images"]}
    cats: dict[int, set[int]] = {}
    for ann in coco["annotations"]:
        if ann.get("iscrowd", 0) or ann["category_id"] not in COCO_CATEGORIES:
            continue
        cats.setdefault(ann["image_id"], set()).add(COCO_CATEGORIES[ann["category_id"]])

    with_cat = [image_by_id[i] for i, labels in cats.items() if 0 in labels]
    dog_only = [image_by_id[i] for i, labels in cats.items() if labels == {1}]
    rng = random.Random(seed)
    rng.shuffle(with_cat)
    rng.shuffle(dog_only)
    if limit <= 0:
        return with_cat + dog_only
    cat_target = min(len(with_cat), max(1, int(limit * cat_ratio)))
    chosen = with_cat[:cat_target]
    remaining = limit - len(chosen)
    if remaining > 0:
        chosen.extend(dog_only[:remaining])
    # If there are fewer dog-only examples than planned, fill with additional cat images.
    if len(chosen) < limit:
        already = {im["id"] for im in chosen}
        extras = [im for im in with_cat[cat_target:] if im["id"] not in already]
        chosen.extend(extras[: limit - len(chosen)])
    return chosen


def write_split(
    coco: dict, selected: list[dict], split_name: str, source_split: str, workers: int
) -> tuple[Counter, Counter]:
    """Escribe imágenes y etiquetas YOLO del split.

    Las descargas se guardan en una caché por split de origen (data/raw/images) para no
    volver a bajarlas si se regenera el dataset. Devuelve (instancias por clase, imágenes por clase).
    """
    image_dir = OUT / "images" / split_name
    label_dir = OUT / "labels" / split_name
    cache_dir = RAW / "images" / f"{source_split}2017"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    selected_ids = {im["id"] for im in selected}
    annotations: dict[int, list[dict]] = {i: [] for i in selected_ids}
    for ann in coco["annotations"]:
        if ann["image_id"] in selected_ids and ann.get("iscrowd", 0) == 0 and ann["category_id"] in COCO_CATEGORIES:
            annotations[ann["image_id"]].append(ann)

    def fetch(im: dict) -> tuple[int, str]:
        filename = im["file_name"]
        cached = cache_dir / filename
        url = im.get("coco_url") or f"https://images.cocodataset.org/{source_split}2017/{filename}"
        download_file(coco_urls(url), cached)
        dest = image_dir / filename
        if dest.exists():
            dest.unlink()
        try:
            os.link(cached, dest)  # hardlink: reutiliza los bytes de la caché sin duplicar espacio
        except OSError:
            shutil.copy2(cached, dest)
        return im["id"], filename

    errors = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fetch, im) for im in selected]
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as exc:  # keep a visible list; fail if any selected image is missing
                errors.append(str(exc))
    if errors:
        raise RuntimeError("Fallaron descargas de imágenes:\n" + "\n".join(errors[:10]))

    counts = Counter()
    image_counts = Counter()
    image_meta = {im["id"]: im for im in selected}
    for image_id, anns in annotations.items():
        im = image_meta[image_id]
        width, height = im["width"], im["height"]
        rows = []
        labels_in_image = set()
        for ann in anns:
            x, y, w, h = ann["bbox"]
            if w <= 0 or h <= 0 or width <= 0 or height <= 0:
                continue
            cls = COCO_CATEGORIES[ann["category_id"]]
            xc = max(0.0, min(1.0, (x + w / 2) / width))
            yc = max(0.0, min(1.0, (y + h / 2) / height))
            wn = max(0.0, min(1.0, w / width))
            hn = max(0.0, min(1.0, h / height))
            rows.append(f"{cls} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")
            counts[CLASS_NAMES[cls]] += 1
            labels_in_image.add(CLASS_NAMES[cls])
        for name in labels_in_image:
            image_counts[name] += 1
        (label_dir / (Path(im["file_name"]).stem + ".txt")).write_text("\n".join(rows), encoding="utf-8")
    return counts, image_counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-train", type=int, default=2500, help="Imágenes de entrenamiento (antes de separar validación). 0 = todas.")
    parser.add_argument("--max-test", type=int, default=500, help="Imágenes de test tomadas de COCO val2017. 0 = todas.")
    parser.add_argument("--cat-ratio", type=float, default=0.75, help="Proporción objetivo de imágenes con gato (0-1).")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Proporción de validación tomada de train2017.")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0 < args.cat_ratio <= 1 or not 0 < args.val_ratio < 0.5:
        parser.error("cat-ratio debe estar en (0,1] y val-ratio en (0,0.5).")

    print("Descargando/leyendo anotaciones oficiales de COCO 2017...")
    train_coco = load_coco_annotations("train")
    val_coco = load_coco_annotations("val")
    train_selected = select_images(train_coco, args.max_train, args.cat_ratio, args.seed)
    test_selected = select_images(val_coco, args.max_test, args.cat_ratio, args.seed + 1)
    rng = random.Random(args.seed)
    rng.shuffle(train_selected)
    val_count = max(1, int(len(train_selected) * args.val_ratio))
    val_selected = train_selected[:val_count]
    train_selected = train_selected[val_count:]

    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True, exist_ok=True)
    totals = {}
    images_per_class = {}
    print(f"Train: {len(train_selected)} | Val: {len(val_selected)} | Test: {len(test_selected)} imágenes")
    totals["train"], images_per_class["train"] = write_split(
        train_coco, train_selected, "train", "train", args.workers
    )
    totals["val"], images_per_class["val"] = write_split(train_coco, val_selected, "val", "train", args.workers)
    totals["test"], images_per_class["test"] = write_split(val_coco, test_selected, "test", "val", args.workers)

    # Ruta relativa al YAML para que el repositorio sea portable entre máquinas.
    ruta_dataset = os.path.relpath(OUT.resolve(), (ROOT / "configs").resolve()).replace("\\", "/")
    data_yaml = {
        "path": ruta_dataset,
        "train": "images/train", "val": "images/val", "test": "images/test",
        "names": {0: "gato", 1: "perro"},
    }
    yaml_path = ROOT / "configs" / "coco_gatos_perros.yaml"
    yaml_path.write_text(
        yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True, width=10**6), encoding="utf-8"
    )
    report = {
        "fuente": "MS COCO 2017 Instances (train2017 y val2017)",
        "criterio": "imágenes con gato priorizadas; se incluyen imágenes solo de perro para aprender ambas clases",
        "semilla": args.seed,
        "imagenes": {"train": len(train_selected), "val": len(val_selected), "test": len(test_selected)},
        "instancias_por_clase": {s: dict(c) for s, c in totals.items()},
        "imagenes_por_clase": {s: dict(c) for s, c in images_per_class.items()},
        "clases": {"0": "gato", "1": "perro"},
    }
    (OUT / "resumen_dataset.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nDataset preparado en:", OUT)
    print("Configuración YOLO:", yaml_path)
    print("Resumen:", json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
