"""打开并逐项验证课程版图像，供数据统计、划分和后续实验复用。"""

import hashlib
from collections.abc import Iterator
from pathlib import Path
from zipfile import BadZipFile

from scripts.check_dataset import canonical_path
from scripts.dataset_inputs import open_dataset
from scripts.dataset_reference import SPLITS, AuditError, Manifest


def iter_course_images(
    data: Path, subset: str, reference: Manifest,
) -> Iterator[tuple[str, bytes]]:
    seen: set[str] = set()
    partitions = tuple(split for split in SPLITS if any(name.startswith(f"{split}/") for name in reference))
    with open_dataset(data, subset, partitions) as (_, entries):
        for entry in entries:
            name, _ = canonical_path(entry, reference)
            if name not in reference:
                continue
            if name in seen:
                raise AuditError(f"课程图像在输入中出现多次：{name}")
            expected_blob, expected_size = reference[name]
            if entry.size != expected_size:
                raise AuditError(f"课程图像尺寸（字节数）不匹配：{name}")
            try:
                with entry.open_binary() as stream:
                    content = stream.read(expected_size + 1)
            except (BadZipFile, OSError, RuntimeError) as exc:
                raise AuditError(f"无法读取课程图像 {name}（{exc}）") from exc
            blob = hashlib.sha1(
                f"blob {len(content)}\0".encode("ascii") + content, usedforsecurity=False,
            ).hexdigest()
            if len(content) != expected_size or blob != expected_blob:
                raise AuditError(f"课程图像字节数或内容不匹配：{name}")
            seen.add(name)
            yield name, content
    if missing := reference.keys() - seen:
        raise AuditError(f"输入缺少 {len(missing)} 张课程图像，例如 {min(missing)}")
