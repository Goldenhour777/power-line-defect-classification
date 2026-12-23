import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from scripts.check_dataset import audit, canonical_path, source_candidates
from scripts.dataset_inputs import Entry
from scripts.dataset_reference import AuditError


class DatasetAuditTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="power-line-audit-test-")
        self.root = Path(self.temp.name).resolve()
        self.assertEqual(self.root.parent, Path(tempfile.gettempdir()).resolve())
        self.addCleanup(self.temp.cleanup)
        self.spec = {"subset": "classification", "classes": ["czjyz_lw"]}
        self.image_name = "train/czjyz_lw/1_cropped_source_JPEGImages_a.jpg"
        # 只构造签名及测试字节。标准库审计不验证 JPEG 能否解码。
        self.image = b"\xff\xd8\xfffixture-bytes"

    def test_chinese_legacy_path_prefers_pinned_reference(self) -> None:
        name = "train/czjyz_lw/1_cropped_source_JPEGImages_绝缘子.jpg"
        legacy = name.encode("gb18030").decode("cp437")
        entry = Entry(legacy, 0, io.BytesIO, True)
        self.assertEqual(canonical_path(entry, {name: ("", 0)}), (name, "matched_course_path"))
        self.assertEqual(canonical_path(entry, {}), (name, "inferred_legacy_encoding"))
        self.assertEqual(canonical_path(Entry(name, 0, io.BytesIO, False), {}), (name, None))

    def test_source_candidates_preserve_namespace_and_flag_cross_label(self) -> None:
        names = [
            "train/czjyz_lw/1_cropped_source_A_JPEGImages_same.jpg",
            "test/czjyz_ps/2_cropped_source_A_JPEGImages_same.jpg",
            "test/czjyz_lw/3_cropped_source_B_JPEGImages_same.jpg",
            "train/czjyz_lw/no_origin.jpg",
        ]
        result = source_candidates(names)
        self.assertEqual(len(result["suspected"]), 1)
        self.assertEqual(set(result["suspected"][0]["members"]), set(names[:2]))
        self.assertEqual(result["cross_split_multi_label_groups"], 1)
        self.assertEqual(result["same_basename_across_namespaces"], {"same": ["source_A", "source_B"]})
        self.assertEqual(result["unresolved"][0]["path"], names[-1])
        self.assertEqual(result["confirmed"], [])

    def test_directory_versions_and_duplicate_bytes(self) -> None:
        test_name = "test/czjyz_lw/2_cropped_source_JPEGImages_a.jpg"
        for name in (self.image_name, test_name):
            path = self.root / name
            path.parent.mkdir(parents=True)
            path.write_bytes(self.image)
        git_blob = hashlib.sha1(
            f"blob {len(self.image)}\0".encode("ascii") + self.image, usedforsecurity=False
        ).hexdigest()
        reference = {
            self.image_name: (git_blob, len(self.image)),
            test_name: ("modified", len(self.image)),
            "train/czjyz_lw/missing.jpg": (git_blob, len(self.image)),
        }
        report = audit(self.root, self.spec, reference)
        self.assertEqual(report["course_comparison"]["matched"], 1)
        self.assertEqual(report["course_comparison"]["missing"], ["train/czjyz_lw/missing.jpg"])
        self.assertEqual(report["course_comparison"]["content_mismatch"], [test_name])
        self.assertTrue(report["byte_duplicates"][0]["cross_split"])

    def test_modified_zip_payload_fails_crc(self) -> None:
        archive = self.root / "train.zip"
        with ZipFile(archive, "w") as store:
            store.writestr(self.image_name, self.image)
        raw = archive.read_bytes()
        damaged = self.image[:-1] + b"x"
        self.assertEqual(raw.count(self.image), 1)
        archive.write_bytes(raw.replace(self.image, damaged, 1))
        with self.assertRaisesRegex(AuditError, "CRC 校验失败.*czjyz_lw"):
            audit(archive, self.spec, {})


if __name__ == "__main__":
    unittest.main()
