"""从三种模型已保存的正式验证结果生成性能汇总。"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.analyze_dataset import configure_fonts
from scripts.dataset_reference import read_json
from src.reporting import save_figure, write_json


MODELS = {
    "hog_svm": "HOG + SVM", "cnn": "自建 CNN", "mobilenet_v3_small": "MobileNetV3-Small",
}
METRICS = {"accuracy": "准确率", "macro_precision": "宏精确率", "macro_recall": "宏召回率", "macro_f1": "宏 F1"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    args = parser.parse_args()
    results = []
    hashes = set()
    for name, title in MODELS.items():
        root = args.runs / name
        run = read_json(root / "run.json")
        metrics = read_json(root / "val" / "metrics.json")
        training = read_json(root / "training.json")
        if run["mode"] != "formal" or metrics["split"] != "val" or metrics["timing"]["samples"] != 1527:
            raise ValueError(f"{root} 缺少完整的正式验证集结果。")
        hashes.add(run["input"]["splits_sha256"])
        timing = metrics["timing"]
        results.append({
            "model": title, "device": metrics["device"], **{key: metrics[key] for key in METRICS},
            "training_seconds": training["training_seconds"],
            "fit_and_validation_seconds": training.get("fit_and_validation_seconds", training.get("search_seconds")),
            "feature_seconds": training.get("feature_seconds"),
            "model_size_bytes": training["model_size_bytes"],
            "preprocess_ms_per_sample": 1000 * timing["preprocess_seconds"] / timing["samples"],
            "model_ms_per_sample": timing["model_ms_per_sample"],
            "end_to_end_ms_per_sample": timing["end_to_end_ms_per_sample"],
            "peak_gpu_allocated_bytes": max(row.get("peak_gpu_allocated_bytes", 0) for row in training["history"]),
            "peak_gpu_reserved_bytes": max(row.get("peak_gpu_reserved_bytes", 0) for row in training["history"]),
        })
    if len(hashes) != 1:
        raise ValueError("三种模型的划分指纹不同。")
    output = args.runs / "summary"
    output.mkdir(exist_ok=True)
    write_json(output / "validation_summary.json", {"split": "val", "samples": 1527, "splits_sha256": hashes.pop(), "models": results})
    with (output / "validation_summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    configure_fonts(None)
    figure, axis = plt.subplots(figsize=(10.2, 4.7), layout="constrained")
    center = np.arange(len(METRICS))
    for index, model in enumerate(results):
        bars = axis.bar(center + (index - 1) * 0.23, [model[k] for k in METRICS], 0.22, label=model["model"])
        axis.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
    axis.set(title="三种模型在固定验证集上的性能", ylim=(0, 1.11), ylabel="指标值")
    axis.set_xticks(center, list(METRICS.values()))
    axis.legend(ncols=3, loc="upper center")
    axis.set_axisbelow(True)
    axis.grid(axis="y", alpha=0.15)
    save_figure(figure, output / "validation_comparison")

    figure, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), layout="constrained")
    names = [f"{row['model']}\n{row['device'].upper()}" for row in results]
    for axis, title, values in (
        (axes[0], "最佳模型文件大小（MiB）", [m["model_size_bytes"] / 2**20 for m in results]),
        (axes[1], "训练或所选 SVM 拟合（秒）", [m["training_seconds"] for m in results]),
    ):
        bars = axis.bar(names, values, color="#205BA7")
        axis.bar_label(bars, fmt="%.2f", fontsize=8, padding=3)
        axis.margins(y=0.2)
        axis.set_title(title)
    prep = [m["preprocess_ms_per_sample"] for m in results]
    predict = [m["model_ms_per_sample"] for m in results]
    axes[2].bar(names, prep, label="解码与预处理", color="#138876")
    axes[2].bar(names, predict, bottom=prep, label="模型与设备传输", color="#82B5DF")
    axes[2].set_title("验证推理（毫秒／张，批大小 16）")
    axes[2].legend(fontsize=8)
    for axis in axes:
        axis.tick_params(axis="x", labelsize=8)
    figure.suptitle("实验资源与效率（训练及推理设备见各模型标签）")
    save_figure(figure, output / "runtime_comparison")


if __name__ == "__main__":
    main()
