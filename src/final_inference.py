"""冻结模型的分段计时、确定性扰动和可解释性计算。"""

import hashlib
from collections.abc import Callable
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import torch
from torch.nn import functional as F

from src.data import Sample, decode_image, resize_pad
from src.models.hog_svm import describe, prepare_image
from src.models.neural import load_checkpoint, pil_transform


def perturb(image: Image.Image, name: str, level: float, seed: int, path: str) -> Image.Image:
    if name == "brightness":
        return ImageEnhance.Brightness(image).enhance(level)
    if name == "blur":
        return image.filter(ImageFilter.GaussianBlur(level))
    if name == "noise":
        # 同一图片各强度共用一份标准噪声，模型和遍历顺序不影响扰动。
        key = hashlib.sha256(f"{seed}\0{path}".encode()).digest()
        generator = np.random.default_rng(int.from_bytes(key[:8], "big"))
        pixels = np.asarray(image, dtype=np.float32)
        noise = generator.standard_normal(pixels.shape, dtype=np.float32)
        return Image.fromarray(np.clip(np.rint(pixels + level * noise), 0, 255).astype(np.uint8))
    raise ValueError(f"未知扰动：{name}")


class Predictor:
    def __init__(self, checkpoint: Path, config: dict, classes: int, device: str) -> None:
        self.config = config
        self.device = device
        self.is_hog = config["model"] == "hog_svm"
        if self.is_hog:
            if device != "cpu":
                raise ValueError("HOG + SVM 仅使用 CPU。")
            self.model = joblib.load(checkpoint)
        else:
            self.model = load_checkpoint(checkpoint, config, classes, torch.device(device))
            self.transform = pil_transform(config)

    def prepare(self, images: list[Image.Image]) -> list | torch.Tensor:
        if self.is_hog:
            return [prepare_image(image, self.config["image_size"]) for image in images]
        return torch.stack([self.transform(image) for image in images])

    def extract(self, prepared):
        return np.stack([describe(image) for image in prepared]) if self.is_hog else prepared

    @torch.inference_mode()
    def predict(self, inputs, scored: bool) -> tuple[list[int], list[float]]:
        if self.is_hog:
            predictions = self.model.predict(inputs).tolist()
            if not scored:
                return predictions, []
            ordered = np.sort(self.model.decision_function(inputs), axis=1)
            return predictions, (ordered[:, -1] - ordered[:, -2]).tolist()
        logits = self.model(inputs.to(self.device))
        if scored:
            probabilities, predicted = logits.softmax(dim=1).max(dim=1)
            return predicted.tolist(), probabilities.tolist()
        return logits.argmax(dim=1).tolist(), []

    def complexity(self) -> dict:
        if self.is_hog:
            svc = self.model.named_steps["svc"]
            return {"feature_dimension": svc.n_features_in_, "support_vectors": int(svc.n_support_.sum())}
        return {"parameters": sum(parameter.numel() for parameter in self.model.parameters())}


def infer(
    predictor: Predictor, samples: list[Sample], batch_size: int, *, warmup: int = 0,
    scored: bool = False, treatment: Callable | None = None,
) -> tuple[list[int], list[float], dict]:
    def run_batch(batch: list[Sample]) -> tuple[list[int], list[float], tuple[float, float, float]]:
        start = perf_counter()
        # 原始基线 HOG 直接以 L 解码；扰动采用统一 RGB 后再转换灰度。
        mode = "L" if predictor.is_hog and treatment is None else "RGB"
        images = [decode_image(sample.content, mode) for sample in batch]
        if treatment is not None:
            images = [treatment(image, sample.path) for image, sample in zip(images, batch, strict=True)]
        inputs = predictor.prepare(images)
        preprocessed = perf_counter()
        features = predictor.extract(inputs)
        featured = perf_counter()
        predictions, scores = predictor.predict(features, scored)
        if predictor.device == "cuda":
            torch.cuda.synchronize()
        finished = perf_counter()
        return predictions, scores, (preprocessed - start, featured - preprocessed, finished - featured)

    for _ in range(warmup):
        run_batch(samples[:batch_size])
    predictions, scores, elapsed = [], [], np.zeros(3)
    for start in range(0, len(samples), batch_size):
        predicted, confidence, timing = run_batch(samples[start:start + batch_size])
        predictions.extend(predicted)
        scores.extend(confidence)
        elapsed += timing
    # 神经特征提取发生在同一次前向预测中，独立阶段不适用。
    return predictions, scores, {
        "samples": len(samples), "batch_size": batch_size, "warmup_batches": warmup,
        "preprocess_ms_per_sample": float(elapsed[0] * 1000 / len(samples)),
        "feature_ms_per_sample": float(elapsed[1] * 1000 / len(samples)) if predictor.is_hog else None,
        "prediction_ms_per_sample": float(elapsed[2] * 1000 / len(samples)),
        "end_to_end_ms_per_sample": float(elapsed.sum() * 1000 / len(samples)),
        "images_per_second": float(len(samples) / elapsed.sum()),
    }


def grad_cam(predictor: Predictor, sample: Sample, target: int, layer: str) -> tuple[np.ndarray, np.ndarray]:
    image = decode_image(sample.content, "RGB")
    model_input = predictor.transform(image).unsqueeze(0).to(predictor.device)
    activations = []
    handle = predictor.model.get_submodule(layer).register_forward_hook(
        lambda module, args, output: activations.append(output)
    )
    try:
        logits = predictor.model(model_input)
        activation = activations[0]
        gradient, = torch.autograd.grad(logits[0, target], activation)
        heatmap = (gradient.mean(dim=(2, 3), keepdim=True) * activation).sum(1, keepdim=True).relu()
        heatmap = F.interpolate(heatmap, size=model_input.shape[-2:], mode="bilinear", align_corners=False)
        heatmap = heatmap[0, 0].detach().cpu().numpy()
        maximum = float(heatmap.max())
        if maximum > 0:
            heatmap /= maximum
        return resize_pad(image, predictor.config["image_size"]), heatmap
    finally:
        handle.remove()
