import unittest

import numpy as np
from PIL import Image

from src.data import Sample
from src.final_figures import case_indices
from src.final_inference import perturb


class FinalInferenceTests(unittest.TestCase):
    def test_noise_is_path_seeded_and_preserves_input(self) -> None:
        image = Image.new("RGB", (20, 20), (100, 100, 100))
        original = np.asarray(image).copy()
        first = np.asarray(perturb(image, "noise", 25, 42, "a.jpg"))
        second = np.asarray(perturb(image, "noise", 25, 42, "a.jpg"))
        other = np.asarray(perturb(image, "noise", 25, 42, "b.jpg"))
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(original, np.asarray(image))
        self.assertFalse(np.array_equal(first, other))

    def test_cases_are_stratified_and_have_stable_ties(self) -> None:
        samples = [Sample(name, label, b"") for name, label in (("b", 0), ("a", 0), ("c", 1), ("d", 0))]
        self.assertEqual(case_indices(samples, [0, 0, 0, 1], [.9, .9, .99, .8], 0, True), 1)
        self.assertEqual(case_indices(samples, [0, 0, 0, 1], [.9, .9, .99, .8], 0, False), 3)
        self.assertIsNone(case_indices(samples, [0, 0, 0, 1], [.9, .9, .99, .8], 1, True))


if __name__ == "__main__":
    unittest.main()
