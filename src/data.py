"""使用冻结清单选择数据，按需从原始档案读取图像。"""

import csv
from dataclasses import dataclass
import hashlib
from io import BytesIO, StringIO
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageOps

from scripts.course_images import iter_course_images
from scripts.dataset_reference import (
    COURSE_SPEC, AuditError, load_reference, read_json,
)


DEFAULT_SPLITS = Path("data/splits/course-seed42/splits.csv")
SPLITS_SHA256 = "6e8a5ba7abc7615ea1f4a415344114ded165828705269d47bfdece93af8df74c"


@dataclass(frozen=True)
class Sample:
    path: str
    label: int
    content: bytes


def read_split_rows(splits: Path, labels: list[str]) -> dict[str, list[tuple[str, int]]]:
    raw = splits.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SPLITS_SHA256:
        raise AuditError("划分清单与课程 seed42 冻结版本的 SHA-256 不一致。")
    rows = {"train": [], "val": [], "test": []}
    for row in csv.DictReader(StringIO(raw.decode("utf-8"))):
        label = int(row["class_id"])
        if labels[label] != row["label"]:
            raise AuditError("课程划分的类别编号与固定标签顺序不一致。")
        rows[row["split"]].append((row["path"], label))
    return rows


def load_samples(
    data: Path, splits: Path, manifest: Path, partitions: tuple[str, ...],
    per_class: int | None = None,
) -> tuple[list[str], dict[str, list[Sample]]]:
    spec = read_json(COURSE_SPEC)
    labels = spec["classes"]
    reference = load_reference(manifest, spec, False)
    groups = read_split_rows(splits, labels)
    chosen = {split: groups[split] for split in partitions}
    if per_class is not None:
        rng = random.Random(42)
        chosen = {
            split: [
                pair for label in range(len(labels))
                for pair in rng.sample([row for row in rows if row[1] == label], per_class)
            ]
            for split, rows in chosen.items()
        }
    selected = {path: reference[path] for rows in chosen.values() for path, _ in rows}
    images = dict(iter_course_images(data, spec["subset"], selected))
    return labels, {
        split: [Sample(path, label, images[path]) for path, label in rows]
        for split, rows in chosen.items()
    }


def decode_image(content: bytes, mode: str) -> Image.Image:
    with Image.open(BytesIO(content)) as image:
        return ImageOps.exif_transpose(image).convert(mode)


def resize_pad(image: Image.Image, size: int) -> np.ndarray:
    """等比例保持完整画面，并复制边缘像素填满正方形。"""
    scale = size / max(image.size)
    width, height = (max(1, round(dimension * scale)) for dimension in image.size)
    resized = np.asarray(image.resize((width, height), Image.Resampling.BILINEAR))
    top, left = (size - height) // 2, (size - width) // 2
    padding = ((top, size - height - top), (left, size - width - left))
    if resized.ndim == 3:
        padding += ((0, 0),)
    return np.pad(resized, padding, mode="edge")
