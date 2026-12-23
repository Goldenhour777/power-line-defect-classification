"""从 ZIP 或解压目录读取数据，原始文件始终以只读方式打开。"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from io import BytesIO
from pathlib import Path
from typing import BinaryIO
from zipfile import ZipFile

from scripts.dataset_reference import AuditError, SPLITS


@dataclass(frozen=True)
class Entry:
    path: str
    size: int
    open_binary: Callable[[], BinaryIO]
    legacy_encoding: bool


def zip_entries(archive: ZipFile, split: str | None = None) -> Iterator[Entry]:
    images = [info for info in archive.infolist() if not info.is_dir()]
    if not images:
        raise AuditError(f"{split or '图片'} ZIP 不含文件。")
    for info in images:
        if split is not None and info.orig_filename.partition("/")[0] != split:
            raise AuditError(f"{split}.zip 包含错误的集合路径：{info.orig_filename}")
        yield Entry(
            info.orig_filename,
            info.file_size,
            partial(archive.open, info),
            not bool(info.flag_bits & 0x800),
        )


def paired_zip_entries(train: ZipFile, test: ZipFile) -> Iterator[Entry]:
    yield from zip_entries(train, "train")
    yield from zip_entries(test, "test")


def directory_entries(root: Path, splits: tuple[str, ...]) -> Iterator[Entry]:
    for split in splits:
        split_path = root / split
        for path in sorted(split_path.rglob("*")):
            if path.is_symlink() or path.is_junction():
                raise AuditError(f"数据目录存在链接：{path.relative_to(root)}")
            if path.is_file():
                yield Entry(
                    path.relative_to(root).as_posix(),
                    path.stat().st_size,
                    partial(path.open, "rb"),
                    True,  # 允许修复已解压时保留下来的旧 ZIP 乱码。
                )


def check_directory(path: Path) -> None:
    if path.is_symlink() or path.is_junction():
        raise AuditError(f"数据目录存在链接：{path}")


@contextmanager
def open_dataset(
    path: Path, subset: str, partitions: tuple[str, ...] = SPLITS,
) -> Iterator[tuple[str, Iterator[Entry]]]:
    if path.is_dir():
        check_directory(path)
        wrapped = path / subset
        root = wrapped if wrapped.is_dir() else path
        check_directory(root)
        splits = tuple(split for split in SPLITS if (root / split).is_dir())
        archives = tuple(root / f"{split}.zip" for split in SPLITS if (root / f"{split}.zip").is_file())
        if splits and archives:
            raise AuditError(f"{root} 同时包含解压目录和 ZIP，请指定一个明确的输入。")
        if splits:
            if splits != SPLITS:
                raise AuditError(f"{root} 缺少一个集合目录；如需单集合审计，请直接指定 train 或 test。")
            selected = tuple(split for split in splits if split in partitions)
            for split in selected:
                check_directory(root / split)
            yield "directory", directory_entries(root, selected)
        elif len(archives) == len(SPLITS):
            if len(partitions) == 1:
                split = partitions[0]
                with ZipFile(root / f"{split}.zip") as selected_archive:
                    yield "split_zip_directory", zip_entries(selected_archive, split)
                return
            with ZipFile(archives[0]) as train, ZipFile(archives[1]) as test:
                yield "split_zip_directory", paired_zip_entries(train, test)
        elif path.name in partitions:
            yield "directory", directory_entries(path.parent, (path.name,))
        else:
            raise AuditError(f"找不到 train/test 图像目录或内层 ZIP：{path}")
        return

    if not path.is_file():
        raise AuditError(f"数据路径不存在：{path}")
    if path.suffix.lower() != ".zip":
        raise AuditError(f"数据文件必须是 ZIP：{path}")
    with ZipFile(path) as outer:
        names = [info.orig_filename for info in outer.infolist() if not info.is_dir()]
        if not names:
            raise AuditError(f"ZIP 不含文件：{path}")
        if any(name.partition("/")[0] in SPLITS for name in names):
            entries = zip_entries(outer)
            if partitions != SPLITS:
                entries = (entry for entry in entries if entry.path.partition("/")[0] in partitions)
            yield "image_zip", entries
            return
        for prefix in ("", f"{subset}/"):
            expected = {f"{prefix}{split}.zip" for split in SPLITS}
            if len(names) == len(expected) and set(names) == expected:
                if len(partitions) == 1:
                    split = partitions[0]
                    with ZipFile(BytesIO(outer.read(f"{prefix}{split}.zip"))) as selected_archive:
                        yield "nested_zip", zip_entries(selected_archive, split)
                    return
                train_path, test_path = (f"{prefix}{split}.zip" for split in SPLITS)
                # 完整读取内包时，zipfile 会校验外包中两个 ZIP 条目的 CRC。
                with (
                    ZipFile(BytesIO(outer.read(train_path))) as train,
                    ZipFile(BytesIO(outer.read(test_path))) as test,
                ):
                    yield "nested_zip", paired_zip_entries(train, test)
                return
        raise AuditError(f"ZIP 内找不到约定的图片目录或训练、测试内层 ZIP：{path}")
