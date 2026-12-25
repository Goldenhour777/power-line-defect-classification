"""课程实验的中文汇总图和解释样例。"""

import csv
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.analyze_dataset import CLASS_NAMES, configure_fonts
from src.data import Sample, decode_image
from src.final_inference import Predictor, grad_cam, perturb
from src.models.hog_svm import describe, prepare_image
from src.reporting import save_figure, write_json


NAMES = {"hog_svm": "HOG + SVM", "cnn": "自建 CNN", "mobile_a": "MobileNet A", "mobile_b": "MobileNet B"}
METRICS = {"accuracy": "准确率", "macro_precision": "宏精确率", "macro_recall": "宏召回率", "macro_f1": "宏 F1"}
PERTURBATIONS = {"brightness": "亮度倍率", "blur": "高斯模糊半径（像素）", "noise": "高斯噪声标准差（像素值）"}
COLORS = ["#205BA7", "#9460A4", "#0C8574", "#BA641F"]


def csv_rows(path: Path, rows: list[dict]) -> None:
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, keys)
        writer.writeheader()
        writer.writerows(rows)


def grouped_bars(path: Path, title: str, labels: list[str], series: dict[str, list[float]]) -> None:
    import matplotlib.pyplot as plt

    configure_fonts(None)
    fig, ax = plt.subplots(figsize=(10, 4.6), layout="constrained")
    x = np.arange(len(labels))
    width = 0.78 / len(series)
    for i, (name, values) in enumerate(series.items()):
        bars = ax.bar(x + width * (i - (len(series) - 1) / 2), values, width * 0.91, label=NAMES[name], color=COLORS[i])
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
    ax.set(title=title, ylabel="指标值", ylim=(0, 1.14))
    ax.set_xticks(x, labels)
    ax.legend(ncols=len(series), loc="upper center")
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.17)
    save_figure(fig, path)


def plot_training_ab(path: Path, histories: dict[str, list[dict]]) -> None:
    import matplotlib.pyplot as plt

    configure_fonts(None)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1), layout="constrained")
    for i, (name, rows) in enumerate(histories.items()):
        epochs = [r["epoch"] for r in rows]
        for tag, style, label in (("train", "--", "训练"), ("val", "-", "验证")):
            axes[0].plot(epochs, [r[f"{tag}_loss"] for r in rows], style, color=COLORS[i], label=f"{NAMES[name]} · {label}")
        axes[1].plot(epochs, [r["val_macro_f1"] for r in rows], "o-", color=COLORS[i], label=NAMES[name])
    for ax in axes:
        ax.axvspan(0.8, 3.5, color="#A2BBD5", alpha=0.18)
        ax.set_xlabel("训练轮次（阴影为冻结特征层）")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.18)
    axes[0].set_ylabel("交叉熵损失")
    axes[1].set_ylabel("验证集宏 F1")
    fig.suptitle("MobileNetV3-Small 数据增强对照")
    save_figure(fig, path)


def plot_perturbation_examples(path: Path, samples: list[Sample], policy: dict, labels: list[str]) -> None:
    import matplotlib.pyplot as plt

    configure_fonts(None)
    fig, axes = plt.subplots(len(samples), 7, figsize=(14, 7), layout="constrained", squeeze=False)
    variants = [(name, value) for name in PERTURBATIONS for value in policy[name]]
    for row, sample in enumerate(samples):
        original = decode_image(sample.content, "RGB")
        axes[row, 0].imshow(original)
        axes[row, 0].set_title(CLASS_NAMES[labels[sample.label]], fontsize=9)
        for col, (name, value) in enumerate(variants, 1):
            axes[row, col].imshow(perturb(original, name, value, policy["seed"], sample.path))
            if row == 0:
                unit = {"brightness": "亮度 ×", "blur": "模糊半径 ", "noise": "噪声 σ="}[name]
                axes[row, col].set_title(f"{unit}{value:g}", fontsize=9)
        for ax in axes[row]:
            ax.axis("off")
    fig.suptitle("冻结前的验证样例与六种扰动")
    save_figure(fig, path)


def plot_robustness(path: Path, rows: list[dict]) -> None:
    import matplotlib.pyplot as plt

    configure_fonts(None)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2), layout="constrained")
    for col, (kind, xlabel) in enumerate(PERTURBATIONS.items()):
        for row_index, metric in enumerate(("accuracy", "macro_f1")):
            axis = axes[row_index, col]
            for i, (key, model_name) in enumerate(NAMES.items()):
                entries = [r for r in rows if r["model"] == key]
                clean = next(r for r in entries if r["condition"] == "clean")
                neutral = 1.0 if kind == "brightness" else 0.0
                points = sorted([(neutral, clean[metric]), *[(r["level"], r[metric]) for r in entries if r["condition"] == kind]])
                axis.plot(*zip(*points), "o-", color=COLORS[i], label=model_name)
            axis.set(xlabel=xlabel, ylabel=METRICS[metric], ylim=(0, 1.03))
            axis.grid(alpha=0.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=4, frameon=False)
    save_figure(fig, path)


def plot_efficiency(path: Path, rows: list[dict]) -> None:
    import matplotlib.pyplot as plt

    configure_fonts(None)
    fig, axes = plt.subplots(1, 2, figsize=(11.7, 4.5), layout="constrained")
    for ax, device in zip(axes, ("cpu", "cuda"), strict=True):
        entries = [row for row in rows if row["device"] == device]
        names = [NAMES[row["model"]] for row in entries]
        baseline = np.zeros(len(entries))
        for key, name, color in (
            ("preprocess_ms_per_sample", "解码与预处理", "#609AC5"),
            ("feature_ms_per_sample", "独立 HOG 提取", "#D69342"),
            ("prediction_ms_per_sample", "预测阶段", "#138876"),
        ):
            values = np.array([row[key] or 0 for row in entries])
            ax.bar(names, values, bottom=baseline, label=name, color=color)
            baseline += values
        ax.set(title=f"{device.upper()} 批量推理", ylabel="毫秒／张")
        ax.tick_params(axis="x", labelrotation=15)
        ax.legend(fontsize=8)
    save_figure(fig, path)


def case_indices(samples: list[Sample], predictions: list[int], confidence: list[float], label: int, correct: bool) -> int | None:
    eligible = [
        i for i, (sample, predicted) in enumerate(zip(samples, predictions, strict=True))
        if sample.label == label and (predicted == label) == correct
    ]
    return min(eligible, key=lambda i: (-confidence[i], samples[i].path), default=None)


def explain(path: Path, model_key: str, predictor: Predictor, samples: list[Sample], labels: list[str],
            predictions: list[int], confidence: list[float], rule: dict) -> None:
    import matplotlib.pyplot as plt

    configure_fonts(None)
    fig, axes = plt.subplots(len(labels), 4, figsize=(10, 9), layout="constrained")
    notes = []
    for label in range(len(labels)):
        for offset, correct in ((0, True), (2, False)):
            panels = axes[label, offset:offset + 2]
            for ax in panels:
                ax.axis("off")
            idx = case_indices(samples, predictions, confidence, label, correct)
            if idx is None:
                panels[0].text(.5, .5, "此类没有该结果的样本", ha="center", va="center")
                continue
            sample = samples[idx]
            predicted = predictions[idx]
            truth_name, predicted_name = CLASS_NAMES[labels[label]], CLASS_NAMES[labels[predicted]]
            record = {"path": sample.path, "true": labels[label], "predicted": labels[predicted], "correct": correct,
                      "score": confidence[idx], "score_kind": rule["svm_score"] if predictor.is_hog else rule["torch_score"]}
            score_name = "间隔" if predictor.is_hog else "Softmax"
            original = decode_image(sample.content, "RGB")
            panels[0].imshow(original)
            panels[0].set_title(f"{'正确' if correct else '误判'} · {truth_name}\n预测 {predicted_name} · {score_name} {confidence[idx]:.3f}", fontsize=8)
            record.update(original_size=list(original.size), mean_brightness=float(np.asarray(original.convert("L")).mean()))
            if predictor.is_hog:
                gray = prepare_image(decode_image(sample.content, "L"), predictor.config["image_size"])
                _, visual = describe(gray, visualize=True)
                panels[1].imshow(visual, cmap="gray", vmax=max(float(np.quantile(visual, .995)), 1e-6))
                panels[1].set_title("HOG 梯度方向响应", fontsize=9)
                record["interpretation"] = "HOG 显示局部梯度，无法单独表明 SVM 分类决策依赖哪块区域。"
            else:
                layer = rule["cnn_layer"] if model_key == "cnn" else rule["mobile_layer"]
                image, heatmap = grad_cam(predictor, sample, predicted, layer)
                panels[1].imshow(image)
                panels[1].imshow(heatmap, cmap="jet", alpha=0.65 * heatmap, vmin=0, vmax=1)
                panels[1].set_title("预测类 Grad-CAM", fontsize=9)
                y, x = np.unravel_index(heatmap.argmax(), heatmap.shape)
                size = predictor.config["image_size"]
                width, height = [max(1, round(dimension * size / max(original.size))) for dimension in original.size]
                top, left = (size - height) // 2, (size - width) // 2
                total = float(heatmap.sum())
                inner = float(heatmap[top:top + height, left:left + width].sum())
                record.update(layer=layer, heatmap_max=float(heatmap.max()),
                              strongest_position_xy=[float(x / (heatmap.shape[1] - 1)), float(y / (heatmap.shape[0] - 1))] if total else None,
                              heatmap_mass_in_padding=float(np.clip(1 - inner / total, 0, 1)) if total else None)
            notes.append(record)
    fig.suptitle(f"{NAMES[model_key]} 的正确预测与误判案例")
    save_figure(fig, path / "cases")
    write_json(path / "cases.json", {"selection": rule, "cases": notes,
               "scope": "代表性个案按模型得分排序，热图是模型相关性线索，非因果证明。"})
