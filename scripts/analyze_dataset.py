"""完整解码课程版 JPEG，输出统计和中文图表。"""

import argparse
from collections import Counter
from io import BytesIO
import json
import os
from pathlib import Path
import random
import sys
from zipfile import BadZipFile

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.figure import Figure
from PIL import Image, ImageOps

from scripts.course_images import iter_course_images
from scripts.dataset_reference import (
    COURSE_SPEC, DEFAULT_MANIFEST, SPLITS, AuditError, Manifest, load_reference, read_json,
)


CLASS_NAMES = {
    "czjyz_lw": "瓷柱绝缘子裂纹",
    "czjyz_ps": "瓷柱绝缘子破损",
    "czjyz_sl": "瓷柱绝缘子闪络",
    "dx_jypps": "导线绝缘皮破损",
}
SPLIT_NAMES = {"train": "原始训练集", "test": "原始测试集"}
COLORS = {"train": "#205BA7", "test": "#138876"}


def configure_fonts(font: Path | None) -> str:
    if font is None and os.name == "nt":
        candidate = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "msyh.ttc"
        if candidate.is_file():
            font = candidate
    if font is not None:
        font_manager.fontManager.addfont(str(font))
        family = font_manager.FontProperties(fname=font).get_name()
    else:
        available = {entry.name for entry in font_manager.fontManager.ttflist}
        family = next(
            (name for name in ("Noto Sans CJK SC", "Source Han Sans SC", "Microsoft YaHei", "SimHei")
             if name in available),
            None,
        )
        if family is None:
            raise AuditError("找不到支持中文的字体，请通过 --font 指定字体文件。")
    plt.rcParams.update({
        "font.family": family,
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": "#24364A",
        "text.color": "#162638",
        "axes.edgecolor": "#B8C5D1",
        "xtick.color": "#35495D",
        "ytick.color": "#35495D",
    })
    return family


def pick_examples(reference: Manifest) -> dict[str, list[str]]:
    rng = random.Random(42)
    return {
        label: rng.sample(sorted(path for path in reference if path.startswith(f"train/{label}/")), k=3)
        for label in CLASS_NAMES
    }


def scan_images(
    data: Path, spec: dict, reference: Manifest, sample_names: set[str],
) -> tuple[dict, dict[str, Image.Image], dict[str, Counter[tuple[int, int]]]]:
    sizes: dict[str, Counter[tuple[int, int]]] = {split: Counter() for split in SPLITS}
    modes: dict[str, Counter[str]] = {split: Counter() for split in SPLITS}
    channels: dict[str, Counter[int]] = {split: Counter() for split in SPLITS}
    counts: dict[str, Counter[str]] = {split: Counter() for split in SPLITS}
    examples = {}
    corrupt = []
    for path, content in iter_course_images(data, spec["subset"], reference):
        split, label, _ = path.split("/")
        counts[split][label] += 1
        try:
            with Image.open(BytesIO(content)) as image:
                if image.format != "JPEG":
                    raise ValueError(f"预期为 JPEG，实际为 {image.format}")
                image.load()
                sizes[split][image.size] += 1
                modes[split][image.mode] += 1
                channels[split][len(image.getbands())] += 1
                if path in sample_names:
                    examples[path] = ImageOps.exif_transpose(image).convert("RGB")
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
            corrupt.append({"path": path, "reason": str(exc)})
    totals = {split: sum(counts[split].values()) for split in SPLITS}
    summary = {
        "upstream_commit": spec["commit"],
        "classes": CLASS_NAMES,
        "counts": counts,
        "totals": totals,
        "proportions": {
            split: {label: counts[split][label] / totals[split] for label in CLASS_NAMES}
            for split in SPLITS
        },
        "largest_to_smallest_ratio": {
            split: max(counts[split].values()) / min(counts[split].values()) for split in SPLITS
        },
        "decoded": {split: sizes[split].total() for split in SPLITS},
        "image_modes": modes,
        "channel_counts": channels,
        "dimensions": {
            split: {
                "width_range": [min(widths), max(widths)] if widths else [],
                "height_range": [min(heights), max(heights)] if heights else [],
                "unique_sizes": len(sizes[split]),
                "size_counts": {f"{w}×{h}": count for (w, h), count in sorted(sizes[split].items())},
            }
            for split in SPLITS
            for widths, heights in [
                ([w for w, _ in sizes[split]], [h for _, h in sizes[split]])
            ]
        },
        "corrupt": corrupt,
    }
    return summary, examples, sizes


def save_figure(figure: Figure, output: Path, stem: str) -> None:
    for suffix in ("png", "pdf"):
        figure.savefig(output / f"{stem}.{suffix}", dpi=300, facecolor="white")
    plt.close(figure)


def plot_classes(summary: dict, output: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11.2, 4.0), layout="constrained", sharey=True)
    figure.suptitle("课程版输电线路缺陷图像的类别分布", fontsize=16, fontweight="bold")
    labels = list(CLASS_NAMES)
    for axis, split in zip(axes, SPLITS, strict=True):
        counts = [summary["counts"][split][label] for label in labels]
        shares = [summary["proportions"][split][label] for label in labels]
        bars = axis.barh(list(CLASS_NAMES.values()), counts, color=COLORS[split], height=0.52)
        axis.bar_label(bars, labels=[f"{n:,}  ({p:.1%})" for n, p in zip(counts, shares)], padding=5)
        axis.set_xlim(0, max(counts) * 1.36)
        axis.set_xlabel("图像数量（张）")
        axis.set_title(f"{SPLIT_NAMES[split]}  ·  {sum(counts):,} 张", loc="left", fontsize=11)
        axis.grid(axis="x", alpha=0.18)
        axis.set_axisbelow(True)
    axes[0].invert_yaxis()
    save_figure(figure, output, "class_distribution")


def plot_sizes(sizes: dict[str, Counter[tuple[int, int]]], output: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(9.6, 4.6), layout="constrained", sharex=True, sharey=True)
    figure.suptitle("课程版图像的宽高分布", fontsize=16, fontweight="bold")
    for axis, split in zip(axes, SPLITS, strict=True):
        points = sorted(sizes[split].items())
        if points:
            axis.scatter(
                [shape[0] for shape, _ in points],
                [shape[1] for shape, _ in points],
                s=[5 + 5 * count ** 0.5 for _, count in points],
                alpha=0.46, color=COLORS[split], edgecolors="none",
            )
        axis.axline((0, 0), slope=1, color="#8191A1", linewidth=0.9, linestyle="--")
        axis.set(xlabel="宽度（像素）", xlim=(92, 264), ylim=(92, 264), aspect="equal")
        axis.set_title(f"{SPLIT_NAMES[split]}  ·  点面积随该尺寸样本数增加", fontsize=10)
        axis.grid(alpha=0.17)
        axis.set_axisbelow(True)
    axes[0].set_ylabel("高度（像素）")
    save_figure(figure, output, "image_dimensions")


def plot_examples(
    examples: dict[str, Image.Image], selected: dict[str, list[str]], output: Path,
) -> None:
    figure, axes = plt.subplots(4, 3, figsize=(8.5, 8.9), layout="constrained")
    figure.suptitle("课程版原始训练图像示例", fontsize=16, fontweight="bold")
    for row, label in enumerate(CLASS_NAMES):
        for column, path in enumerate(selected[label]):
            axis = axes[row, column]
            axis.set_axis_off()
            if path in examples:
                axis.imshow(examples[path], interpolation="nearest")
            else:
                axis.text(0.5, 0.5, "解码失败", ha="center", va="center", transform=axis.transAxes)
            if column == 0:
                axis.set_title(CLASS_NAMES[label], loc="left", fontsize=10)
    save_figure(figure, output, "training_examples")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/data_analysis"))
    parser.add_argument("--course-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--font", type=Path)
    args = parser.parse_args()
    try:
        source = args.data.resolve()
        output = args.output.resolve()
        if output == source or (args.data.is_dir() and output.is_relative_to(source)):
            raise AuditError("数据图表必须写到原始数据之外。")
        font = configure_fonts(args.font)
        spec = read_json(COURSE_SPEC)
        reference = load_reference(args.course_manifest, spec, False)
        selected = pick_examples(reference)
        sample_names = {name for paths in selected.values() for name in paths}
        summary, examples, sizes = scan_images(args.data, spec, reference, sample_names)
        summary.update({"font": font, "example_seed": 42, "training_examples": selected})
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
        plot_classes(summary, args.output)
        plot_sizes(sizes, args.output)
        plot_examples(examples, selected, args.output)
        print(f"解码成功：{summary['decoded']}，损坏 {len(summary['corrupt'])} 张，字体 {font}。")
        print(f"分析结果：{args.output}")
    except (AuditError, BadZipFile, OSError, ValueError) as exc:
        print(f"数据分析失败：{exc}", file=sys.stderr)
        return 2
    return int(bool(summary["corrupt"]))


if __name__ == "__main__":
    sys.exit(main())
