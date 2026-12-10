"""Utilidades compartidas para dataset, etiquetas y métricas de detección."""
from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np
import yaml

CLASS_NAMES = {0: "gato", 1: "perro"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def cargar_yaml(data_yaml: Path) -> tuple[Path, str]:
    """Devuelve la raíz del dataset y la ruta relativa del split de test."""
    data_yaml = Path(data_yaml)
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    root = Path(str(cfg.get("path", "")))
    if not root.is_absolute():
        root = (data_yaml.parent / root).resolve()
    return root, str(cfg.get("test", "images/test"))


def yaml_con_ruta_absoluta(data_yaml: Path) -> Path:
    """Copia el YAML del dataset con la raíz resuelta en absoluto.

    Ultralytics resuelve las rutas relativas contra su carpeta de datasets
    (~/datasets), no contra el YAML. Para que el repositorio sea portable se
    guarda una ruta relativa y, al entrenar/evaluar, se le pasa un YAML
    temporal con la ruta ya resuelta. El archivo devuelto debe borrarse.
    """
    data_yaml = Path(data_yaml)
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    root = Path(str(cfg.get("path", "")))
    if not root.is_absolute():
        root = (data_yaml.parent / root).resolve()
    cfg["path"] = str(root)
    with tempfile.NamedTemporaryFile(
        "w", suffix=".yaml", prefix="dataset_", delete=False, encoding="utf-8"
    ) as tmp:
        yaml.safe_dump(cfg, tmp, sort_keys=False, allow_unicode=True)
        return Path(tmp.name)


def imagenes_de(root: Path, rel: str) -> list[Path]:
    """Lista ordenada de imágenes de un split."""
    return sorted(p for p in (Path(root) / rel).glob("*") if p.suffix.lower() in IMAGE_SUFFIXES)


def leer_etiquetas(
    label_path: Path,
    w: int,
    h: int,
    class_names: dict[int, str] | None = None,
) -> list[tuple[int, np.ndarray]]:
    """Lee un .txt YOLO y devuelve (clase, caja xyxy en píxeles)."""
    nombres = CLASS_NAMES if class_names is None else class_names
    cajas: list[tuple[int, np.ndarray]] = []
    label_path = Path(label_path)
    if not label_path.exists():
        return cajas
    for linea in label_path.read_text(encoding="utf-8").splitlines():
        partes = linea.split()
        if len(partes) != 5:
            continue
        cls = int(float(partes[0]))
        if cls not in nombres:
            continue
        xc, yc, bw, bh = (float(v) for v in partes[1:])
        cajas.append(
            (
                cls,
                np.array(
                    [
                        (xc - bw / 2) * w,
                        (yc - bh / 2) * h,
                        (xc + bw / 2) * w,
                        (yc + bh / 2) * h,
                    ],
                    dtype=np.float32,
                ),
            )
        )
    return cajas


def iou(a: np.ndarray, b: np.ndarray) -> float:
    """IoU entre dos cajas xyxy."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return float(inter / (area_a + area_b - inter + 1e-9))


def emparejar(
    gt: list[np.ndarray], pred: list[np.ndarray], umbral: float = 0.5
) -> tuple[set[int], set[int]]:
    """Empareja cajas reales y predichas por IoU (greedy de mayor a menor)."""
    pares = [(iou(g, p), i, j) for i, g in enumerate(gt) for j, p in enumerate(pred)]
    gt_usadas: set[int] = set()
    pred_usadas: set[int] = set()
    for valor, i, j in sorted(pares, reverse=True, key=lambda t: t[0]):
        if valor < umbral:
            break
        if i in gt_usadas or j in pred_usadas:
            continue
        gt_usadas.add(i)
        pred_usadas.add(j)
    return gt_usadas, pred_usadas


def ap50(registros: list[tuple[float, bool]], n_gt: int) -> float | None:
    """AP50 con interpolación de todos los puntos (estilo VOC2010+)."""
    if n_gt == 0:
        return None
    registros = sorted(registros, key=lambda t: t[0], reverse=True)
    tp = fp = 0
    precisiones, recalls = [], []
    for _, es_tp in registros:
        tp += int(es_tp)
        fp += int(not es_tp)
        precisiones.append(tp / (tp + fp))
        recalls.append(tp / n_gt)
    mrec = [0.0] + recalls + [1.0]
    mpre = [0.0] + precisiones + [0.0]
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    return float(sum((mrec[i + 1] - mrec[i]) * mpre[i + 1] for i in range(len(mrec) - 1)))


def grilla(rutas: list[Path], destino: Path, columnas: int = 3, alto: int = 300) -> None:
    """Arma una grilla de imágenes anotadas para el README."""
    if not rutas:
        return
    tiles = []
    for ruta in rutas:
        img = cv2.imread(str(ruta))
        if img is None:
            continue
        escala = alto / img.shape[0]
        img = cv2.resize(img, (int(img.shape[1] * escala), alto))
        tiles.append((Path(ruta).stem, img))
    if not tiles:
        return
    ancho = max(t[1].shape[1] for t in tiles)
    filas = (len(tiles) + columnas - 1) // columnas
    lienzo = np.full((filas * (alto + 24), columnas * ancho, 3), 255, dtype=np.uint8)
    for pos, (nombre, img) in enumerate(tiles):
        f, c = divmod(pos, columnas)
        y, x = f * (alto + 24), c * ancho
        lienzo[y : y + alto, x : x + img.shape[1]] = img
        cv2.putText(
            lienzo, nombre, (x + 6, y + alto + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1, cv2.LINE_AA
        )
    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(destino), lienzo)
