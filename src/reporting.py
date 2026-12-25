"""统一四分类评价、推理计时与本地产物。"""

from collections.abc import Callable, Sequence
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from src.data import Sample


def scores(y_true: Sequence[int], y_pred: Sequence[int], labels: list[str]) -> dict:
    ids = list(range(len(labels)))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=ids, average=None, zero_division=0,
    )
    counts = confusion_matrix(y_true, y_pred, labels=ids)
    row_totals = counts.sum(axis=1, keepdims=True)
    normalized = np.divide(counts, row_totals, out=np.zeros_like(counts, dtype=float), where=row_totals != 0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "per_class": {
            name: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(n)}
            for name, p, r, f, n in zip(labels, precision, recall, f1, support, strict=True)
        },
        "class_order": labels,
        "confusion_matrix": counts.tolist(),
        "confusion_matrix_normalized": normalized.tolist(),
    }


def time_prediction(
    samples: list[Sample], batch_size: int, prepare: Callable, predict: Callable,
    synchronize: Callable | None = None,
) -> tuple[list[int], dict]:
    # 图像字节已经读取。分别记录解码/预处理和预处理之后的模型阶段。
    def sync() -> None:
        if synchronize is not None:
            synchronize()

    warmup = samples[:batch_size]
    for _ in range(2):
        predict(prepare(warmup))
        sync()
    predictions, prepare_times, model_times = [], [], []
    for offset in range(0, len(samples), batch_size):
        batch = samples[offset:offset + batch_size]
        start = perf_counter()
        inputs = prepare(batch)
        prepared = perf_counter()
        predicted = predict(inputs)
        sync()
        elapsed = perf_counter()
        predictions.extend(predicted)
        prepare_times.append(prepared - start)
        model_times.append(elapsed - prepared)
    total = sum(prepare_times) + sum(model_times)
    return predictions, {
        "samples": len(samples),
        "warmup_batches": 2,
        "batch_size": batch_size,
        "preprocess_seconds": sum(prepare_times),
        "model_seconds": sum(model_times),
        "end_to_end_seconds_excluding_archive_io": total,
        "end_to_end_ms_per_sample": 1000 * total / len(samples),
        "model_ms_per_sample": 1000 * sum(model_times) / len(samples),
        "end_to_end_samples_per_second": len(samples) / total,
        "archive_io_included": False,
        "device_transfer_included_in_model": synchronize is not None,
    }


def write_json(path: Path, result: dict | list) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def save_evaluation(
    output: Path, samples: list[Sample], labels: list[str], predicted: list[int], details: dict,
) -> dict:
    staging = output.with_name(output.name + ".partial")
    staging.mkdir(exist_ok=True)
    metrics = scores([s.label for s in samples], predicted, labels)
    write_json(staging / "metrics.json", {**details, **metrics})
    with (staging / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("path", "true_label", "predicted_label"))
        writer.writerows((s.path, labels[s.label], labels[p]) for s, p in zip(samples, predicted, strict=True))
    plot_confusion(staging, labels, metrics)
    staging.rename(output)
    return metrics


def save_figure(figure, filename: Path) -> None:
    import matplotlib.pyplot as plt

    figure.savefig(filename.with_suffix(".png"), dpi=300)
    figure.savefig(filename.with_suffix(".pdf"))
    plt.close(figure)


def plot_confusion(output: Path, labels: list[str], metrics: dict) -> None:
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    from scripts.analyze_dataset import configure_fonts

    configure_fonts(None)
    short = {"czjyz_lw": "裂纹", "czjyz_ps": "破损", "czjyz_sl": "闪络", "dx_jypps": "导线绝缘皮破损"}

    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), layout="constrained")
    for axis, key, title, fmt in zip(
        axes, ("confusion_matrix", "confusion_matrix_normalized"),
        ("样本数", "按真实类别归一化"), ("d", ".2f"), strict=True,
    ):
        display = ConfusionMatrixDisplay(np.asarray(metrics[key]), display_labels=[short.get(label, label) for label in labels])
        display.plot(ax=axis, colorbar=False, cmap="Blues", values_format=fmt, xticks_rotation=28)
        axis.set(title=title, xlabel="预测类别", ylabel="真实类别")
    save_figure(figure, output / "confusion")


def plot_learning(output: Path, history: list[dict]) -> None:
    import matplotlib.pyplot as plt
    from scripts.analyze_dataset import configure_fonts

    configure_fonts(None)

    figure, axes = plt.subplots(1, 2, figsize=(8.7, 3.5), layout="constrained")
    epochs = [row["epoch"] for row in history]
    for key, name in (("train_loss", "训练"), ("val_loss", "验证")):
        axes[0].plot(epochs, [row[key] for row in history], "o-", label=name)
    axes[0].legend()
    axes[0].set(xlabel="轮次", ylabel="交叉熵损失")
    for key, name in (("accuracy", "准确率"), ("macro_f1", "宏平均 F1")):
        axes[1].plot(epochs, [row[f"train_{key}"] for row in history], "--", label=f"训练{name}")
        axes[1].plot(epochs, [row[f"val_{key}"] for row in history], "o-", label=f"验证{name}")
    axes[1].legend()
    axes[1].set(xlabel="轮次", ylabel="分类指标", ylim=(0, 1))
    head_epochs = [row["epoch"] for row in history if row["stage"] == "head"]
    for axis in axes:
        axis.set_xticks(epochs)
        axis.grid(alpha=0.2)
        if head_epochs:
            axis.axvspan(0.5, head_epochs[-1] + 0.5, color="#4B8CCE", alpha=0.12)
    if head_epochs:
        figure.suptitle("MobileNetV3-Small 训练曲线（蓝色区间为冻结特征层）")
    save_figure(figure, output / "learning_curves")


def plot_hog_search(output: Path, history: list[dict]) -> None:
    import matplotlib.pyplot as plt
    from scripts.analyze_dataset import configure_fonts

    configure_fonts(None)
    figure, axis = plt.subplots(figsize=(8, 4), layout="constrained")
    names = [f"C={row['C']:g}\nγ={row['gamma']}" for row in history]
    bars = axis.bar(names, [row["val_macro_f1"] for row in history], color="#205BA7")
    axis.bar_label(bars, fmt="%.4f", padding=3)
    axis.set(title="HOG + SVM 参数对比", ylabel="验证集宏平均 F1", ylim=(0, 1.05))
    save_figure(figure, output / "parameter_search")
