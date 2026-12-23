"""固定 HOG 描述子与 RBF SVM 基线。"""

from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import joblib
import numpy as np
import PIL
import skimage
from skimage.feature import hog
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.data import Sample, decode_image, resize_pad
from src.reporting import scores


HOG_OPTIONS = {
    "orientations": 9, "pixels_per_cell": (8, 8), "cells_per_block": (2, 2),
    "block_norm": "L2-Hys", "feature_vector": True,
}


def features(samples: list[Sample], size: int) -> np.ndarray:
    return np.stack([
        hog(resize_pad(decode_image(sample.content, "L"), size).astype(np.float32) / 255, **HOG_OPTIONS)
        for sample in samples
    ])


def cached_features(
    samples: list[Sample], size: int, split: str, cache: Path | None,
) -> tuple[np.ndarray, bool]:
    if cache is None:
        return features(samples, size), False
    if split not in {"train", "val"}:
        raise ValueError("HOG 缓存仅用于训练和验证。")
    key = sha256(json.dumps(
        {
            "size": size, "hog": HOG_OPTIONS, "preprocessing": "gray-exif-bilinear-edge-v1",
            "skimage": skimage.__version__, "pillow": PIL.__version__, "numpy": np.__version__,
        },
        sort_keys=True,
    ).encode("utf-8"))
    for sample in samples:
        key.update(sample.path.encode("utf-8") + b"\0")
        key.update(sha256(sample.content).digest())
    path = cache / f"{split}-{key.hexdigest()}.npy"
    if path.is_file():
        matrix = np.load(path, allow_pickle=False)
        width = (size // 8 - 1) ** 2 * 2 * 2 * 9
        if matrix.shape != (len(samples), width) or matrix.dtype != np.float32:
            raise ValueError(f"HOG 缓存形状或类型无效：{path}")
        return matrix, True
    matrix = features(samples, size)
    cache.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=cache, suffix=".npy", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        np.save(temporary, matrix, allow_pickle=False)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return matrix, False


def train(
    config: dict, train_samples: list[Sample], val_samples: list[Sample],
    labels: list[str], output: Path, cache: Path | None,
) -> tuple[Path, dict]:
    start = perf_counter()
    size = config["image_size"]
    X_train, train_hit = cached_features(train_samples, size, "train", cache)
    X_val, val_hit = cached_features(val_samples, size, "val", cache)
    feature_seconds = perf_counter() - start
    y_train = [s.label for s in train_samples]
    y_val = [s.label for s in val_samples]
    best, best_score, selected = None, -1.0, {}
    history = []
    search_start = perf_counter()
    for c, gamma in product(config["c_values"], config["gamma_values"]):
        model = Pipeline([
            ("scale", StandardScaler()),
            ("svc", SVC(C=c, gamma=gamma, cache_size=config["svc_cache_mb"], kernel="rbf")),
        ])
        fit_start = perf_counter()
        model.fit(X_train, y_train)
        fit_seconds = perf_counter() - fit_start
        metrics = scores(y_val, model.predict(X_val), labels)
        row = {
            "C": c, "gamma": gamma, "fit_seconds": fit_seconds,
            "val_accuracy": metrics["accuracy"], "val_macro_f1": metrics["macro_f1"],
        }
        history.append(row)
        print(f"C={c}, gamma={gamma}, val macro F1={metrics['macro_f1']:.4f}", flush=True)
        if row["val_macro_f1"] > best_score:
            best, best_score, selected = model, row["val_macro_f1"], row
    search_seconds = perf_counter() - search_start
    checkpoint = output / "model.joblib"
    joblib.dump(best, checkpoint)
    reloaded = joblib.load(checkpoint)
    if not np.array_equal(best.predict(X_val), reloaded.predict(X_val)):
        raise RuntimeError("SVM 保存前后的验证预测不一致。")
    return checkpoint, {
        "history": history, "selected": selected,
        "feature_dimension": int(X_train.shape[1]), "feature_seconds": feature_seconds,
        "cache_hits": {"train": train_hit, "val": val_hit},
        "search_seconds": search_seconds, "training_seconds": selected["fit_seconds"],
        "checkpoint_reload_matches": True,
    }
