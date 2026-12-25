"""固定 HOG 描述子与 RBF SVM 基线。"""

from hashlib import sha256
from itertools import product
import json
from math import isfinite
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
from src.reporting import plot_hog_search, scores, write_json


HOG_OPTIONS = {
    "orientations": 9, "pixels_per_cell": (8, 8), "cells_per_block": (2, 2),
    "block_norm": "L2-Hys", "feature_vector": True,
}


def features(samples: list[Sample], size: int) -> np.ndarray:
    return np.stack([
        describe(prepare_image(decode_image(sample.content, "L"), size))
        for sample in samples
    ])


def prepare_image(image: PIL.Image.Image, size: int) -> np.ndarray:
    return resize_pad(image.convert("L"), size).astype(np.float32) / 255


def describe(gray: np.ndarray, *, visualize: bool = False):
    return hog(gray, **HOG_OPTIONS, visualize=visualize)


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
    print(f"准备 HOG 特征：训练 {len(train_samples)}，验证 {len(val_samples)}", flush=True)
    X_train, train_hit = cached_features(train_samples, size, "train", cache)
    X_val, val_hit = cached_features(val_samples, size, "val", cache)
    feature_seconds = perf_counter() - start
    print(f"HOG 特征 {X_train.shape[1]} 维已就绪，耗时 {feature_seconds:.2f} 秒，缓存命中 {train_hit}/{val_hit}", flush=True)
    y_train = [s.label for s in train_samples]
    y_val = [s.label for s in val_samples]
    progress = output / "search_progress.json"
    state = json.loads(progress.read_text(encoding="utf-8")) if progress.is_file() else {
        "history": [], "feature_seconds": feature_seconds,
        "cache_hits": {"train": train_hit, "val": val_hit},
    }
    history = state["history"]
    candidates = list(product(config["c_values"], config["gamma_values"]))
    if [(row["C"], row["gamma"]) for row in history] != candidates[:len(history)]:
        raise ValueError("已有 SVM 搜索记录与当前配置不一致。")
    for index, (c, gamma) in enumerate(candidates[len(history):], start=len(history) + 1):
        print(f"开始 SVM {index}/{len(candidates)}：C={c:g}，gamma={gamma}", flush=True)
        candidate_start = perf_counter()
        model = Pipeline([
            ("scale", StandardScaler()),
            ("svc", SVC(C=c, gamma=gamma, cache_size=config["svc_cache_mb"], kernel="rbf")),
        ])
        fit_start = perf_counter()
        model.fit(X_train, y_train)
        fit_seconds = perf_counter() - fit_start
        metrics = scores(y_val, model.predict(X_val), labels)
        gamma_effective = float(model.named_steps["svc"]._gamma)
        if not isfinite(gamma_effective):
            raise RuntimeError("SVM 生效 gamma 不是有限值。")
        row = {
            "C": c, "gamma": gamma, "gamma_effective": gamma_effective, "fit_seconds": fit_seconds,
            "val_accuracy": metrics["accuracy"], "val_macro_f1": metrics["macro_f1"],
            "val_metrics": metrics,
        }
        if not history or row["val_macro_f1"] > max(item["val_macro_f1"] for item in history):
            name = f"candidate-{index:02d}.joblib"
            temporary = output / f"{name}.tmp"
            joblib.dump(model, temporary)
            temporary.replace(output / name)
            state["best_model"] = name
        row["fit_and_validation_seconds"] = perf_counter() - candidate_start
        history.append(row)
        write_json(progress, state)
        print(
            f"SVM {index}/{len(candidates)} 完成：拟合 {fit_seconds:.2f}s，"
            f"实际 gamma={gamma_effective:.8g}，验证宏 F1={metrics['macro_f1']:.4f}",
            flush=True,
        )
    selected = max(history, key=lambda row: row["val_macro_f1"])
    best = joblib.load(output / state["best_model"])
    checkpoint = output / "model.joblib"
    joblib.dump(best, checkpoint)
    reloaded = joblib.load(checkpoint)
    if not np.array_equal(best.predict(X_val), reloaded.predict(X_val)):
        raise RuntimeError("SVM 保存前后的验证预测不一致。")
    plot_hog_search(output, history)
    return checkpoint, {
        "history": history, "selected": selected,
        "feature_dimension": int(X_train.shape[1]), "feature_seconds": state["feature_seconds"],
        "cache_hits": state["cache_hits"],
        "search_seconds": sum(row["fit_and_validation_seconds"] for row in history),
        "training_seconds": selected["fit_seconds"],
        "checkpoint_reload_matches": True,
    }
