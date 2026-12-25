"""用固定训练样例比较官方中心裁剪和等比例边缘填充。"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import center_crop, resize

from scripts.analyze_dataset import CLASS_NAMES, configure_fonts
from scripts.dataset_reference import DEFAULT_MANIFEST
from src.data import DEFAULT_SPLITS, decode_image, load_samples, resize_pad
from src.models.neural import MOBILE_WEIGHTS
from src.reporting import save_figure, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    # 使用固定训练侧样例，包含每类最窄的一张和另一张接近方形的图。
    labels, samples = load_samples(args.data, DEFAULT_SPLITS, DEFAULT_MANIFEST, ("train",), per_class=12)
    decoded = [(sample, decode_image(sample.content, "RGB")) for sample in samples["train"]]
    chosen = []
    for index in range(len(labels)):
        group = sorted(
            ((sample, image) for sample, image in decoded if sample.label == index),
            key=lambda pair: min(pair[1].size) / max(pair[1].size),
        )
        chosen.extend((group[0], group[-1]))
    preset = MOBILE_WEIGHTS.transforms()
    args.output.mkdir(parents=True, exist_ok=False)
    configure_fonts(None)
    figure, axes = plt.subplots(4, 6, figsize=(13, 8.5), layout="constrained")
    figure.suptitle("MobileNetV3-Small 输入几何变换比较（仅训练样例）")
    rows = []
    for index, (sample, image) in enumerate(chosen):
        scaled = resize(image, preset.resize_size, InterpolationMode.BILINEAR)
        cropped = center_crop(scaled, preset.crop_size)
        area = cropped.width * cropped.height / (scaled.width * scaled.height)
        row = index // 2
        label = CLASS_NAMES[labels[sample.label]]
        for col, (shown, caption) in enumerate(zip(
            (image, cropped, resize_pad(image, 224)),
            (f"{label} {image.width}×{image.height}", f"官方裁剪保留 {area:.0%} 面积", "等比例边缘填充"),
            strict=True,
        )):
            axis = axes[row, index % 2 * 3 + col]
            axis.imshow(shown)
            axis.set_title(caption, fontsize=9)
            axis.axis("off")
        rows.append({"path": sample.path, "original_size": image.size, "crop_retained_area": area})
    save_figure(figure, args.output / "geometry")
    write_json(args.output / "review.json", {
        "split": "train", "examples": rows, "mean": preset.mean, "std": preset.std,
        "selected_geometry": "edge_pad",
    })


if __name__ == "__main__":
    main()
