"""审计图片版本、结构、字节重复和同源候选。"""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile
from zlib import error as DecompressionError

from scripts.dataset_inputs import Entry, open_dataset
from scripts.dataset_reference import (
    COURSE_SPEC,
    DEFAULT_MANIFEST,
    JPEG_SUFFIXES,
    SPLITS,
    AuditError,
    Manifest,
    load_reference,
    read_json,
)


SOURCE_NAME = re.compile(r"[0-9]+_cropped_(?P<namespace>.+?)_JPEGImages_(?P<original>.+)")


@dataclass(frozen=True)
class ImageRecord:
    size: int
    sha256: str
    git_blob: str


def canonical_path(entry: Entry, reference: Manifest) -> tuple[str, str | None]:
    original = entry.path
    if original in reference or not entry.legacy_encoding or original.isascii():
        return original, None
    try:
        decoded = original.encode("cp437").decode("gb18030")
    except UnicodeError:
        return original, None
    if decoded in reference:
        return decoded, "matched_course_path"
    if any("\u3400" <= character <= "\u9fff" for character in decoded):
        return decoded, "inferred_legacy_encoding"
    return original, None


def validate_path(name: str, classes: list[str]) -> tuple[str, str]:
    parts = name.split("/")
    if (
        len(parts) != 3
        or parts[0] not in SPLITS
        or parts[1] not in classes
        or "\\" in name
        or ":" in name
        or "\0" in name
        or PurePosixPath(parts[2]).suffix.lower() not in JPEG_SUFFIXES
    ):
        raise AuditError(f"不符合 train/test/类别/图片.jpg 结构：{name}")
    return parts[0], parts[1]


def hash_image(entry: Entry, name: str) -> ImageRecord:
    sha256 = hashlib.sha256()
    # Git blob 的 ID 基于类型、字节数和内容，可以离线核对课程版。
    git_blob = hashlib.sha1(f"blob {entry.size}\0".encode("ascii"), usedforsecurity=False)
    try:
        with entry.open_binary() as stream:
            header = stream.read(3)
            if header != b"\xff\xd8\xff":
                raise AuditError(f"JPEG 文件签名无效：{name}")
            sha256.update(header)
            git_blob.update(header)
            size = len(header)
            while chunk := stream.read(1 << 20):
                size += len(chunk)
                sha256.update(chunk)
                git_blob.update(chunk)
    except (BadZipFile, DecompressionError, EOFError, OSError, RuntimeError) as exc:
        raise AuditError(f"图片读取或 CRC 校验失败：{name}（{exc}）") from exc
    if size != entry.size:
        raise AuditError(f"图像字节数与读取前记录不符：{name}")
    return ImageRecord(size, sha256.hexdigest(), git_blob.hexdigest())


def byte_duplicates(images: dict[str, ImageRecord]) -> list[dict]:
    by_hash = defaultdict(list)
    for path, record in images.items():
        by_hash[record.sha256].append(path)
    return [
        {
            "sha256": digest,
            "members": sorted(paths),
            "cross_split": len({path.split("/")[0] for path in paths}) > 1,
            "cross_label": len({path.split("/")[1] for path in paths}) > 1,
        }
        for digest, paths in sorted(by_hash.items())
        if len(paths) > 1
    ]


def source_candidates(paths: list[str]) -> dict:
    groups = defaultdict(list)
    namespaces = defaultdict(set)
    unresolved = []
    for path in sorted(paths):
        name = PurePosixPath(path).stem
        match = SOURCE_NAME.fullmatch(name)
        if match is None:
            unresolved.append({"path": path, "basis": "no_parseable_source_identifier"})
            continue
        namespace, original = match.group("namespace", "original")
        groups[(namespace, original)].append(path)
        namespaces[original].add(namespace)

    suspected = []
    multi_label_count = 0
    cross_split_members = Counter()
    for (namespace, original), members in sorted(groups.items()):
        parts = [path.split("/") for path in members]
        splits = {part[0] for part in parts}
        labels = sorted({part[1] for part in parts})
        multi_label_count += len(labels) > 1
        if len(splits) > 1:
            cross_split_members.update(part[0] for part in parts)
            suspected.append(
                {
                    "source_namespace": namespace,
                    "original_image_stem": original,
                    "basis": "same_full_source_identifier_after_removing_crop_index",
                    "labels": labels,
                    "members": members,
                }
            )
    return {
        "confirmed": [],
        "confirmation_rule": "requires_original_image_metadata_or_manual_review",
        "suspected": suspected,
        "unresolved": unresolved,
        "source_groups": len(groups),
        "multi_label_source_groups": multi_label_count,
        "cross_split_multi_label_groups": sum(len(group["labels"]) > 1 for group in suspected),
        "cross_split_members": {split: cross_split_members[split] for split in SPLITS},
        "same_basename_across_namespaces": {
            original: sorted(values)
            for original, values in sorted(namespaces.items())
            if len(values) > 1
        },
    }


def audit(data: Path, spec: dict, reference: Manifest) -> dict:
    images = {}
    counts = Counter()
    extensions = Counter()
    normalized = []
    with open_dataset(data, spec["subset"]) as (layout, entries):
        for entry in entries:
            path, encoding = canonical_path(entry, reference)
            split, label = validate_path(path, spec["classes"])
            if path in images:
                raise AuditError(f"存在重复路径（包括编码转换后的重名）：{path}")
            images[path] = hash_image(entry, path)
            counts[(split, label)] += 1
            extensions[PurePosixPath(path).suffix.lower()] += 1
            if encoding:
                normalized.append({"path": path, "raw_path": entry.path, "basis": encoding})

    seen_splits = {split for split, _ in counts}
    scope = [split for split in SPLITS if split in seen_splits]
    if not scope:
        raise AuditError("未找到可审计的 JPEG 图片。")
    if layout in {"nested_zip", "split_zip_directory"} and scope != list(SPLITS):
        raise AuditError("成对的 ZIP 必须同时提供训练和测试图像。")
    for split in scope:
        for label in spec["classes"]:
            if not counts[(split, label)]:
                raise AuditError(f"类别目录缺失或没有图片：{split}/{label}")

    expected = {path for path in reference if path.split("/")[0] in scope}
    found = images.keys() & expected
    changed = {
        path for path in found
        if (images[path].git_blob, images[path].size) != reference[path]
    }
    matched = sorted(found - changed)
    return {
        "course_version": {key: value for key, value in spec.items() if key not in {"classes", "counts"}},
        "layout": layout,
        "scope": scope,
        "counts": {split: {label: counts[(split, label)] for label in spec["classes"]} for split in scope},
        "extensions": dict(sorted(extensions.items())),
        "jpeg_signatures_checked": len(images),
        "zip_crc": "passed" if layout != "directory" else "not_applicable",
        "course_comparison": {
            "expected": len(expected),
            "matched": len(matched),
            "extra": sorted(images.keys() - expected),
            "missing": sorted(expected - images.keys()),
            "content_mismatch": sorted(changed),
        },
        "normalized_paths": sorted(normalized, key=lambda item: item["path"]),
        "byte_duplicates": byte_duplicates(images),
        "same_source": {"all_local": source_candidates(list(images)), "course": source_candidates(matched)},
        "files": {path: asdict(images[path]) for path in sorted(images)},
    }


def print_summary(report: dict) -> None:
    print(f"数据形态：{report['layout']}，范围：{', '.join(report['scope'])}")
    for split, counts in report["counts"].items():
        print(f"{split}：{sum(counts.values())} 张，{', '.join(f'{key}={value}' for key, value in counts.items())}")
    version = report["course_comparison"]
    print(
        f"课程版匹配：{version['matched']}/{version['expected']}，额外 {len(version['extra'])}，"
        f"缺失 {len(version['missing'])}，内容不符 {len(version['content_mismatch'])}"
    )
    confirmed_paths = sum(item["basis"] == "matched_course_path" for item in report["normalized_paths"])
    print(f"路径编码恢复：课程清单确认 {confirmed_paths}，根据编码推定 {len(report['normalized_paths']) - confirmed_paths}")
    print(f"JPEG 签名检查：{report['jpeg_signatures_checked']}，ZIP CRC：{report['zip_crc']}")
    duplicates = report["byte_duplicates"]
    print(f"字节重复：{len(duplicates)} 组，跨集合 {sum(group['cross_split'] for group in duplicates)} 组")
    for name, source in report["same_source"].items():
        print(
            f"{name} 同源审计：已确认 {len(source['confirmed'])} 组，"
            f"跨集合疑似 {len(source['suspected'])} 组，"
            f"其中跨类别 {source['cross_split_multi_label_groups']} 组，"
            f"无法解析来源 {len(source['unresolved'])} 张"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="外层 ZIP、图片 ZIP、内包目录或解压目录")
    parser.add_argument("--course-manifest", type=Path, default=DEFAULT_MANIFEST, help="固定课程版本的本地清单")
    parser.add_argument("--fetch-course-manifest", action="store_true", help="本地清单缺失时获取固定提交的元数据")
    parser.add_argument("--report", type=Path, help="详细 JSON 的新建路径，建议放在忽略的 runs/ 下")
    args = parser.parse_args()
    try:
        if not args.data.exists():
            raise AuditError(f"数据路径不存在：{args.data}")
        data_path = args.data.resolve()
        for output in (args.report, args.course_manifest if args.fetch_course_manifest else None):
            if output is not None:
                output_path = output.resolve()
                if output_path == data_path or (args.data.is_dir() and output_path.is_relative_to(data_path)):
                    raise AuditError(f"报告和清单必须写到原始数据之外：{output}")
        spec = read_json(COURSE_SPEC)
        reference = load_reference(args.course_manifest, spec, args.fetch_course_manifest)
        report = audit(args.data, spec, reference)
        print_summary(report)
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            with args.report.open("x", encoding="utf-8") as stream:
                json.dump(report, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
            print(f"详细审计报告：{args.report}")
    except (BadZipFile, DecompressionError, EOFError) as exc:
        print(f"数据审计失败：无法读取 ZIP {args.data}（{exc}）", file=sys.stderr)
        return 2
    except (AuditError, OSError, ValueError, RuntimeError) as exc:
        print(f"数据审计失败：{exc}", file=sys.stderr)
        return 2
    differences = report["course_comparison"]
    return int(bool(differences["missing"] or differences["content_mismatch"]))


if __name__ == "__main__":
    sys.exit(main())
