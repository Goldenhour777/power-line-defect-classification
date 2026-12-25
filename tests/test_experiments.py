import argparse
from hashlib import sha1
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

from scripts.course_images import iter_course_images
from scripts.run_experiment import evaluate_command
from src.config import CONFIG_DIR, read_config, smoke_config
from src.data import Sample, resize_pad
from src.models.hog_svm import features
from src.models.neural import configure_stage, image_transform, model_and_initialization
from src.reporting import scores
from src.models import neural


def example() -> Sample:
    data = BytesIO()
    Image.new("RGB", (40, 24), (90, 130, 170)).save(data, format="JPEG")
    return Sample("train/czjyz_lw/sample.jpg", 0, data.getvalue())


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(1)

    def test_config_and_smoke_override(self) -> None:
        config = read_config(CONFIG_DIR / "mobilenet_v3_small.json")
        self.assertEqual(config["weights"], "IMAGENET1K_V1")
        self.assertEqual(smoke_config(config)["epochs"], 1)
        self.assertIsNone(smoke_config(config)["weights"])
        self.assertEqual(smoke_config(config)["cpu_threads"], 1)

    def test_padding_preserves_edge_and_hog_shape(self) -> None:
        image = Image.fromarray(np.tile(np.arange(8, dtype=np.uint8), (4, 1)))
        padded = resize_pad(image, 8)
        self.assertEqual(padded.shape, (8, 8))
        np.testing.assert_array_equal(padded[0], np.arange(8))
        matrix = features([example()], 128)
        self.assertEqual(matrix.shape, (1, 8100))
        self.assertEqual(matrix.dtype, np.float32)

    def test_neural_logits_input_and_freeze(self) -> None:
        for name in ("cnn", "mobilenet_v3_small"):
            with self.subTest(model=name):
                config = read_config(CONFIG_DIR / f"{name}.json")
                model, initialization = model_and_initialization(config, 4)
                self.assertEqual(initialization, {"type": "random"})
                image = image_transform(config)(example())
                self.assertEqual(tuple(image.shape), (3, 224, 224))
                model.eval()
                with torch.inference_mode():
                    self.assertEqual(tuple(model(image.unsqueeze(0)).shape), (1, 4))
                if name == "mobilenet_v3_small":
                    configure_stage(model, frozen=True, mobile=True)
                    self.assertTrue(all(not parameter.requires_grad for parameter in model.features.parameters()))
                    self.assertTrue(all(parameter.requires_grad for parameter in model.classifier.parameters()))
                    configure_stage(model, frozen=False, mobile=True)
                    self.assertTrue(all(parameter.requires_grad for parameter in model.features.parameters()))

    def test_metrics_with_missing_class_and_fixed_order(self) -> None:
        metric = scores([0, 0, 1, 2], [0, 1, 1, 2], ["a", "b", "c", "d"])
        self.assertEqual(metric["accuracy"], 0.75)
        self.assertAlmostEqual(metric["macro_f1"], 7 / 12)
        self.assertEqual(metric["per_class"]["d"]["support"], 0)
        self.assertEqual(metric["confusion_matrix_normalized"][0], [0.5, 0.5, 0, 0])
        self.assertEqual(metric["confusion_matrix_normalized"][3], [0, 0, 0, 0])

    def test_training_reader_never_opens_nested_test_archive(self) -> None:
        sample = example()
        header = f"blob {len(sample.content)}\0".encode()
        reference = {sample.path: (sha1(header + sample.content, usedforsecurity=False).hexdigest(), len(sample.content))}
        inner = BytesIO()
        with ZipFile(inner, "w") as archive:
            archive.writestr(sample.path, sample.content)
        with tempfile.TemporaryDirectory() as temporary:
            outer = Path(temporary) / "dataset.zip"
            with ZipFile(outer, "w") as archive:
                archive.writestr("subset/train.zip", inner.getvalue())
                archive.writestr("subset/test.zip", b"must never be opened as a ZIP")
            original_open = ZipFile.open

            def track_open(archive, name, *args, **kwargs):
                self.assertNotIn("test.zip", name if isinstance(name, str) else name.filename)
                return original_open(archive, name, *args, **kwargs)

            with patch.object(ZipFile, "open", track_open):
                self.assertEqual(dict(iter_course_images(outer, "subset", reference)), {sample.path: sample.content})

    def test_final_evaluation_rejects_smoke_before_reading_any_data(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "run.json").write_text(json.dumps({"mode": "smoke"}))
            with (
                patch("scripts.run_experiment.inside_runs", return_value=root),
                patch("scripts.run_experiment.load_samples") as load,
            ):
                with self.assertRaisesRegex(ValueError, "正式训练"):
                    evaluate_command(argparse.Namespace(run_dir=root))
            load.assert_not_called()

    def test_resume_restores_epoch_optimizer_and_rng(self) -> None:
        config = {
            **read_config(CONFIG_DIR / "cnn.json"),
            "image_size": 16, "batch_size": 4, "epochs": 2,
        }
        image = example()
        samples = [Sample(image.path, label, image.content) for label in range(4)]
        names = ["a", "b", "c", "d"]
        original = neural.training_epoch

        def interrupt_second_epoch(*args, **kwargs):
            if (resumed / "last.pt").exists():
                raise RuntimeError("simulated interruption")
            return original(*args, **kwargs)

        with tempfile.TemporaryDirectory() as temporary, patch.object(neural, "plot_learning"):
            clean, resumed = (Path(temporary) / name for name in ("clean", "resumed"))
            clean.mkdir()
            resumed.mkdir()
            device = torch.device("cpu")
            torch.manual_seed(42)
            neural.train(config, samples, samples, names, clean, device, None)
            torch.manual_seed(42)
            with patch.object(neural, "training_epoch", side_effect=interrupt_second_epoch):
                with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                    neural.train(config, samples, samples, names, resumed, device, None)
            torch.manual_seed(99)
            neural.train(config, samples, samples, names, resumed, device, None)
            expected = torch.load(clean / "last.pt", weights_only=True)
            recovered = torch.load(resumed / "last.pt", weights_only=True)
            self.assertEqual(len(recovered["history"]), 2)
            self.assertEqual(expected["best_epoch"], recovered["best_epoch"])
            for key, weight in expected["model"].items():
                torch.testing.assert_close(weight, recovered["model"][key], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
