"""对课程版原始训练图分层，保留字节相同的图像在同一集合。"""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import sys
from zipfile import BadZipFile

from scripts.course_images import iter_course_images
from scripts.dataset_reference import (
    COURSE_SPEC, DEFAULT_MANIFEST, AuditError, load_reference, read_json,
)


SEED = 42
SPLITS = ("train", "val", "test")


def validation_targets(counts: dict[str, int], labels: list[str]) -> dict[str, int]:
    targets = {label: counts[label] // 5 for label in labels}
    remainder = (sum(counts.values()) + 2) // 5 - sum(targets.values())
    ranked = sorted(labels, key=lambda label: -(counts[label] % 5))
    for label in ranked[:remainder]:
        targets[label] += 1
    return targets


def assign_splits(
    files: dict[str, list[str]], labels: list[str], seed: int = SEED,
) -> list[tuple[str, str, str, int]]:
    label_ids = {label: index for index, label in enumerate(labels)}
    groups: dict[str, list[list[str]]] = {label: [] for label in labels}
    rows = []
    counts: Counter[str] = Counter()
    for members in files.values():
        original_train = sorted(path for path in members if path.startswith("train/"))
        original_test = sorted(path for path in members if path.startswith("test/"))
        if original_train and original_test:
            raise AuditError("发现训练图与测试图字节相同，需要复核课程数据版本。")
        for path in original_test:
            label = path.split("/")[1]
            rows.append((path, "test", label, label_ids[label]))
        if original_train:
            group_labels = {path.split("/")[1] for path in original_train}
            if len(group_labels) != 1:
                raise AuditError("发现字节相同的训练图使用不同标签，需要复核课程数据版本。")
            label = next(iter(group_labels))
            groups[label].append(original_train)
            counts[label] += len(original_train)
    targets = validation_targets(counts, labels)
    rng = random.Random(seed)
    for label in labels:
        label_groups = sorted(groups[label])
        rng.shuffle(label_groups)
        remaining = targets[label]
        # 随机排列完整的字节重复组，选择大小适合剩余额度的组。
        for group in label_groups:
            split = "train"
            if len(group) <= remaining:
                split = "val"
                remaining -= len(group)
            rows.extend((path, split, label, label_ids[label]) for path in group)
        if remaining:
            raise AuditError(f"{label} 的重复组无法满足验证集的精确配额。")
    split_order = {split: index for index, split in enumerate(SPLITS)}
    return sorted(rows, key=lambda row: (split_order[row[1]], row[3], row[0]))


def write_splits(
    data: Path, output: Path, manifest_path: Path,
) -> dict:
    spec = read_json(COURSE_SPEC)
    reference = load_reference(manifest_path, spec, False)
    files = defaultdict(list)
    for name, content in iter_course_images(data, spec["subset"], reference):
        files[hashlib.sha256(content).hexdigest()].append(name)
    rows = assign_splits(files, spec["classes"])
    observed = Counter((split, label) for _, split, label, _ in rows)
    counts = {
        split: {label: observed[(split, label)] for label in spec["classes"]} for split in SPLITS
    }
    data_root = data.resolve()
    if output.resolve() == data_root or (data.is_dir() and output.resolve().is_relative_to(data_root)):
        raise AuditError("划分清单必须写到原始数据之外。")
    output.mkdir(parents=True, exist_ok=False)
    with (output / "splits.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("path", "split", "label", "class_id"))
        writer.writerows(rows)
    summary = {
        "upstream_commit": spec["commit"],
        "course_manifest_sha256": spec["manifest_sha256"],
        "seed": SEED,
        "label_mapping": {label: index for index, label in enumerate(spec["classes"])},
        "counts": counts,
        "total": {split: sum(classes.values()) for split, classes in counts.items()},
        "duplicate_training_groups": sum(
            len(paths) > 1 and all(path.startswith("train/") for path in paths)
            for paths in files.values()
        ),
        "splits_csv_sha256": hashlib.sha256((output / "splits.csv").read_bytes()).hexdigest(),
    }
    with (output / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/splits/course-seed42"))
    parser.add_argument("--course-manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()
    try:
        summary = write_splits(args.data, args.output, args.course_manifest)
    except (AuditError, BadZipFile, OSError, ValueError) as exc:
        print(f"划分失败：{exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
