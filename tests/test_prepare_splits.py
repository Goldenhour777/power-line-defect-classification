import unittest
from collections import Counter

from scripts.prepare_splits import assign_splits, validation_targets


class PrepareSplitsTests(unittest.TestCase):
    def test_course_class_validation_targets(self) -> None:
        counts = {"a": 1589, "b": 4007, "c": 1254, "d": 785}
        self.assertEqual(validation_targets(counts, list(counts)), {"a": 318, "b": 801, "c": 251, "d": 157})

    def test_groups_remain_together_and_order_is_deterministic(self) -> None:
        files = {
            "duplicate": ["train/a/i.jpg", "train/a/j.jpg"],
            **{f"train_{i}": [f"train/a/{i}.jpg"] for i in range(8)},
            "test": ["test/a/new.jpg"],
        }
        rows = assign_splits(files, ["a"])
        reverse = {digest: list(reversed(paths)) for digest, paths in reversed(list(files.items()))}
        self.assertEqual(rows, assign_splits(reverse, ["a"]))
        self.assertEqual(Counter(split for _, split, _, _ in rows), {"train": 8, "val": 2, "test": 1})
        assignment = {path: split for path, split, _, _ in rows}
        self.assertEqual(assignment["train/a/i.jpg"], assignment["train/a/j.jpg"])
        self.assertEqual(assignment["test/a/new.jpg"], "test")


if __name__ == "__main__":
    unittest.main()
