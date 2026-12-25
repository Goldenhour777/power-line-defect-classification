"""自建 CNN、MobileNetV3 和共用的深度训练循环。"""

from collections.abc import Callable
import hashlib
from math import isfinite
from pathlib import Path
import shutil
from time import perf_counter
from urllib.parse import urlsplit

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from src.data import Sample, decode_image, resize_pad
from src.reporting import plot_learning, scores, write_json


MOBILE_WEIGHTS = MobileNet_V3_Small_Weights.IMAGENET1K_V1


class DefectCNN(nn.Sequential):
    """三段卷积提取特征，全局平均池化后输出四类 logits。"""

    def __init__(self, classes: int) -> None:
        super().__init__(
            nn.Conv2d(3, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16),
            nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32),
            nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64),
            nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(64, classes),
        )


def cached_weights() -> Path:
    filename = Path(urlsplit(MOBILE_WEIGHTS.url).path).name
    return Path(torch.hub.get_dir()) / "checkpoints" / filename


def model_and_initialization(
    config: dict, classes: int, weights_file: Path | None = None,
) -> tuple[nn.Module, dict]:
    initialization = {"type": "random"}
    if config["model"] == "cnn":
        return DefectCNN(classes), initialization
    model = mobilenet_v3_small(weights=None)
    if weights_file is not None:
        path = weights_file
        if not path.is_file():
            raise ValueError(
                f"缺少官方本地权重：{path}。可用 --weights-file 指定已下载的文件。官方地址：{MOBILE_WEIGHTS.url}。"
            )
        expected = cached_weights().stem.rsplit("-", 1)[-1]
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if not actual.startswith(expected):
            raise ValueError(f"权重 SHA-256 与 torchvision 的校验前缀不匹配：{path}")
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        initialization = {
            "type": "official", "weights": MOBILE_WEIGHTS.name, "url": MOBILE_WEIGHTS.url,
            "file": str(path.resolve()), "sha256": actual,
        }
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, classes)
    return model, initialization


def image_transform(config: dict, training: bool = False) -> Callable[[Sample], torch.Tensor]:
    convert_image = pil_transform(config, training)

    def convert(sample: Sample) -> torch.Tensor:
        return convert_image(decode_image(sample.content, "RGB"))

    return convert


def pil_transform(config: dict, training: bool = False) -> Callable:
    augment = transforms.ColorJitter(brightness=0.2, contrast=0.2) if training and config["augmentation"] else None
    mobile = MOBILE_WEIGHTS.transforms() if config["model"] == "mobilenet_v3_small" else None
    official_crop = mobile is not None and config.get("geometry", "official_crop") == "official_crop"

    def convert(image) -> torch.Tensor:
        if augment is not None:
            image = augment(image)
        if official_crop:
            return mobile(image)
        rgb = resize_pad(image, config["image_size"])
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255)
        return transforms.functional.normalize(tensor, mobile.mean, mobile.std) if mobile is not None else tensor

    return convert


class ImageDataset(Dataset):
    def __init__(self, samples: list[Sample], transform: Callable) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        sample = self.samples[index]
        return self.transform(sample), sample.label


def configure_stage(model: nn.Module, frozen: bool, mobile: bool) -> None:
    if mobile:
        model.features.requires_grad_(not frozen)


def training_epoch(
    model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer,
    device: torch.device, freeze_features: bool, class_names: list[str],
) -> tuple[float, dict]:
    model.train()
    if freeze_features:
        # 冻结特征时也保持其 BatchNorm 运行统计值固定。
        model.features.eval()
    running, actual, predicted = 0.0, [], []
    for batch, (images, labels) in enumerate(loader, start=1):
        optimizer.zero_grad(set_to_none=True)
        logits = model(images.to(device))
        loss = nn.functional.cross_entropy(logits, labels.to(device))
        if not torch.isfinite(loss).item():
            raise RuntimeError("训练损失出现非有限值。")
        loss.backward()
        optimizer.step()
        running += float(loss.detach()) * len(labels)
        actual.extend(labels.tolist())
        predicted.extend(logits.detach().argmax(dim=1).tolist())
        if batch % 100 == 0:
            print(f"训练批次 {batch}/{len(loader)}，当前损失 {float(loss.detach()):.4f}", flush=True)
    return running / len(loader.dataset), scores(actual, predicted, class_names)


@torch.inference_mode()
def validation_epoch(
    model: nn.Module, loader: DataLoader, device: torch.device, labels: list[str],
) -> tuple[float, dict, list[int]]:
    model.eval()
    running, actual, predicted = 0.0, [], []
    for images, targets in loader:
        logits = model(images.to(device))
        running += float(nn.functional.cross_entropy(logits, targets.to(device))) * len(targets)
        actual.extend(targets.tolist())
        predicted.extend(logits.argmax(dim=1).tolist())
    if not isfinite(running):
        raise RuntimeError("验证损失出现非有限值。")
    return running / len(loader.dataset), scores(actual, predicted, labels), predicted


def load_checkpoint(path: Path, config: dict, classes: int, device: torch.device) -> nn.Module:
    model, _ = model_and_initialization(config, classes)
    model.to(device)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    return model


def train(
    config: dict, train_samples: list[Sample], val_samples: list[Sample],
    labels: list[str], output: Path, device: torch.device, weights_file: Path | None,
) -> tuple[Path, dict]:
    recovery = output / "last.pt"
    saved = torch.load(recovery, map_location="cpu", weights_only=True) if recovery.is_file() else None
    model, initialization = model_and_initialization(config, len(labels), None if saved else weights_file)
    model.to(device)
    train_loader = DataLoader(
        ImageDataset(train_samples, image_transform(config, training=True)),
        batch_size=config["batch_size"], shuffle=True, num_workers=0,
        generator=torch.Generator().manual_seed(config["seed"]),
    )
    val_loader = DataLoader(
        ImageDataset(val_samples, image_transform(config)), batch_size=config["batch_size"], num_workers=0,
    )
    mobile = config["model"] == "mobilenet_v3_small"
    head_epochs = config["head_epochs"] if mobile else 0
    checkpoint = output / "model.pt"
    history = saved["history"] if saved else []
    best_predictions = saved["best_predictions"] if saved else []
    best_epoch = saved["best_epoch"] if saved else 0
    best_score = history[best_epoch - 1]["val_macro_f1"] if best_epoch else -1.0
    stale = history[-1]["early_stop_stale"] if history else 0
    stopped = history[-1]["early_stopped"] if history else False
    first_epoch = len(history) + 1
    if saved:
        initialization = saved["initialization"]
        model.load_state_dict(saved["model"])
        torch.set_rng_state(saved["cpu_rng"])
        train_loader.generator.set_state(saved["loader_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"], device)
    parameter_count = sum(p.numel() for p in model.parameters())
    (output / "model_structure.txt").write_text(
        f"{model}\n\nparameters: {parameter_count:,}\n", encoding="utf-8",
    )
    optimizer_type = torch.optim.AdamW if config["optimizer"] == "adamw" else torch.optim.SGD
    for epoch in range(first_epoch, config["epochs"] + 1):
        if stopped:
            break
        frozen = epoch <= head_epochs
        if epoch == first_epoch or epoch == head_epochs + 1:
            configure_stage(model, frozen, mobile)
            lr = config["finetune_lr"] if mobile and not frozen else config["lr"]
            options = {"momentum": 0.9} if config["optimizer"] == "sgd" else {}
            optimizer = optimizer_type(
                (p for p in model.parameters() if p.requires_grad), lr=lr,
                weight_decay=config["weight_decay"], **options,
            )
            if epoch == first_epoch and saved and epoch != head_epochs + 1:
                optimizer.load_state_dict(saved["optimizer"])
            else:
                stale = 0
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        epoch_start = perf_counter()
        print(f"开始第 {epoch}/{config['epochs']} 轮，阶段 {'head' if frozen else 'full'}", flush=True)
        train_loss, train_metrics = training_epoch(model, train_loader, optimizer, device, frozen, labels)
        fit_seconds = perf_counter() - epoch_start
        validation_start = perf_counter()
        val_loss, metrics, predicted = validation_epoch(model, val_loader, device, labels)
        row = {
            "epoch": epoch, "stage": "head" if frozen else "full",
            "lr": lr, "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "train_loss": train_loss, "val_loss": val_loss, "training_seconds": fit_seconds,
            "validation_seconds": perf_counter() - validation_start,
            "train_accuracy": train_metrics["accuracy"], "train_macro_f1": train_metrics["macro_f1"],
            "val_accuracy": metrics["accuracy"], "val_macro_f1": metrics["macro_f1"],
        }
        if device.type == "cuda":
            row.update(
                peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(device),
                peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(device),
            )
        if row["val_macro_f1"] > best_score:
            best_score, best_predictions, best_epoch = row["val_macro_f1"], predicted, epoch
            best_path = output / f"best-epoch-{epoch:02d}.pt"
            temporary = best_path.with_suffix(".tmp")
            torch.save(model.state_dict(), temporary)
            temporary.replace(best_path)
            stale = 0
        else:
            stale += 1
        # 计划中的分类头训练完整执行，进入最后一个阶段后才检查早停。
        stopped = epoch > head_epochs and stale >= config["patience"]
        row.update(early_stop_stale=stale, early_stopped=stopped, best_epoch=best_epoch)
        history.append(row)
        temporary = recovery.with_suffix(".tmp")
        torch.save({
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "history": history,
            "best_predictions": best_predictions, "best_epoch": best_epoch, "initialization": initialization,
            "cpu_rng": torch.get_rng_state(), "loader_rng": train_loader.generator.get_state(),
            "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        }, temporary)
        temporary.replace(recovery)
        write_json(output / "history.json", history)
        print(
            f"第 {epoch} 轮：训练/验证 {fit_seconds:.2f}/{row['validation_seconds']:.2f}s，"
            f"损失 {train_loss:.4f}/{val_loss:.4f}，验证准确率 {metrics['accuracy']:.4f}，"
            f"宏 F1 {metrics['macro_f1']:.4f}，最佳第 {best_epoch} 轮，早停计数 {stale}，"
            f"峰值显存分配 {row.get('peak_gpu_allocated_bytes', 0) / 2**20:.1f} MiB",
            flush=True,
        )
    shutil.copyfile(output / f"best-epoch-{best_epoch:02d}.pt", checkpoint)
    reloaded = load_checkpoint(checkpoint, config, len(labels), device)
    _, _, predicted = validation_epoch(reloaded, val_loader, device, labels)
    if predicted != best_predictions:
        raise RuntimeError("深度模型保存前后的验证预测不一致。")
    plot_learning(output, history)
    return checkpoint, {
        "history": history, "best_epoch": best_epoch, "parameter_count": parameter_count,
        "initialization": initialization,
        "training_seconds": sum(row["training_seconds"] for row in history),
        "fit_and_validation_seconds": sum(row["training_seconds"] + row["validation_seconds"] for row in history),
        "early_stopped": stopped, "best_stage": history[best_epoch - 1]["stage"],
        "checkpoint_reload_matches": True,
    }
