"""统一训练及验证入口，冻结模型的测试评价由独立命令执行。"""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata as metadata
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
from time import perf_counter
from zipfile import BadZipFile

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.dataset_reference import COURSE_SPEC, DEFAULT_MANIFEST, AuditError, read_json
from src.config import read_config, smoke_config, validate_config
from src.data import DEFAULT_SPLITS, SPLITS_SHA256, Sample, load_samples
from src.reporting import save_evaluation, time_prediction, write_json


RUNS = Path("runs").resolve()


def inside_runs(path: Path) -> Path:
    resolved = path.resolve()
    if resolved == RUNS or not resolved.is_relative_to(RUNS):
        raise ValueError("实验目录必须位于项目的 runs/ 之下。")
    return resolved


def resolve_device(config: dict, requested: str | None) -> str:
    requested = requested or config["device"]
    if config["model"] == "hog_svm":
        if requested == "cuda":
            raise ValueError("HOG + SVM 仅支持 CPU。")
        return "cpu"
    import torch

    torch.set_num_threads(config["cpu_threads"])
    torch.set_num_interop_threads(1)
    torch.manual_seed(config["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    cuda = torch.cuda.is_available()
    if requested == "cuda" and not cuda:
        raise ValueError("请求使用 CUDA，但当前 PyTorch 无法使用 GPU。")
    return "cuda" if requested == "cuda" or (requested == "auto" and cuda) else "cpu"


def environment_info(model: str, device: str) -> dict:
    versions = ["numpy", "Pillow", "scikit-learn", "scikit-image", "matplotlib"]
    info = {
        "python": platform.python_version(), "system": platform.platform(),
        "python_executable": sys.executable, "device": device,
    }
    if model != "hog_svm":
        import torch

        versions += ["torch", "torchvision"]
        if device == "cuda":
            info.update(gpu=torch.cuda.get_device_name(0), cuda_build=torch.version.cuda)
    info["packages"] = {package: metadata.version(package) for package in versions}
    try:
        result = subprocess.run(
            ["git", "--no-optional-locks", "status", "--porcelain=v2", "--branch"],
            capture_output=True, text=True, check=True, encoding="utf-8", errors="replace",
        )
        lines = result.stdout.splitlines()
        info["git_head"] = next((line.split()[-1] for line in lines if line.startswith("# branch.oid ")), None)
        info["git_working_tree_dirty"] = any(not line.startswith("#") for line in lines)
    except (OSError, subprocess.CalledProcessError):
        info.update(git_head=None, git_working_tree_dirty=None)
    return info


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def evaluate_checkpoint(
    checkpoint: Path, config: dict, device: str, samples: list[Sample], labels: list[str], batch_size: int,
) -> tuple[list[int], dict]:
    if config["model"] == "hog_svm":
        import joblib
        from src.models.hog_svm import features

        model = joblib.load(checkpoint)

        def prepare(batch: list[Sample]) -> np.ndarray:
            return features(batch, config["image_size"])

        return time_prediction(samples, batch_size, prepare, model.predict)

    import torch
    from src.models.neural import image_transform, load_checkpoint

    model = load_checkpoint(checkpoint, config, len(labels), torch.device(device))
    transform = image_transform(config)

    def prepare(batch: list[Sample]) -> torch.Tensor:
        return torch.stack([transform(sample) for sample in batch])

    @torch.inference_mode()
    def predict(images: torch.Tensor) -> list[int]:
        return model(images.to(device)).argmax(dim=1).tolist()

    result, timing = time_prediction(
        samples, batch_size, prepare, predict, torch.cuda.synchronize if device == "cuda" else None,
    )
    return result, timing


def train_command(args: argparse.Namespace) -> None:
    configured = read_config(args.config)
    config = smoke_config(configured) if args.smoke else configured
    if args.weights_file and (configured["model"] != "mobilenet_v3_small" or args.smoke or not config["weights"]):
        raise ValueError("--weights-file 仅用于启用官方初始化的 MobileNetV3 正式运行。")
    output = inside_runs(args.run_dir)
    if output.exists() and not args.resume:
        raise ValueError(f"实验目录已存在：{output}")
    if args.resume and (not (output / "run.json").is_file() or (output / "val").exists()):
        raise ValueError("只能恢复已有运行记录且尚未完成验证的实验。")
    weights_file = args.weights_file
    if config["model"] == "mobilenet_v3_small" and config["weights"]:
        from src.models.neural import MOBILE_WEIGHTS, cached_weights

        weights_file = weights_file or cached_weights()
        if not (args.resume and (output / "last.pt").is_file()) and not weights_file.is_file():
            raise ValueError(f"缺少本地官方权重：{weights_file}。官方地址：{MOBILE_WEIGHTS.url}")
    cache = inside_runs(Path("runs/hog_cache")) if config["model"] == "hog_svm" and config["cache_features"] else None
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    device = resolve_device(config, args.device)
    # 训练入口固定为 train/val，读取器只打开原始训练分区。
    load_start = perf_counter()
    labels, samples = load_samples(
        args.data, args.splits, args.course_manifest, ("train", "val"), per_class=2 if args.smoke else None,
    )
    load_seconds = perf_counter() - load_start
    course = read_json(COURSE_SPEC)
    run = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "smoke" if args.smoke else "formal",
        "config": config,
        "environment": environment_info(config["model"], device),
        "input": {
            "dataset": str(args.data.resolve()), "course_commit": course["commit"],
            "course_manifest_sha256": course["manifest_sha256"], "splits_sha256": SPLITS_SHA256,
            "partitions": list(samples), "counts": {k: len(v) for k, v in samples.items()},
            "label_order": labels, "archive_load_seconds": load_seconds,
        },
    }
    if args.resume:
        previous = read_json(output / "run.json")
        if (
            previous["config"] != config or previous["mode"] != run["mode"]
            or previous["environment"]["device"] != device
            or previous["environment"]["packages"] != run["environment"]["packages"]
            or any(previous["input"][key] != run["input"][key]
                   for key in ("splits_sha256", "course_manifest_sha256", "counts", "label_order"))
        ):
            raise ValueError("恢复运行的配置、设备、依赖或数据划分与原记录不一致。")
        run = previous
    else:
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "run.json", run)
    if config["model"] == "hog_svm":
        from src.models.hog_svm import train

        trainer_args = (cache,)
    else:
        import torch
        from src.models.neural import train

        trainer_args = (torch.device(device), weights_file)
    with threadpool_limits(limits=config["cpu_threads"]):
        checkpoint, details = train(config, samples["train"], samples["val"], labels, output, *trainer_args)
        predicted, timing = evaluate_checkpoint(checkpoint, config, device, samples["val"], labels, config["batch_size"])
    details.update(model_size_bytes=checkpoint.stat().st_size, checkpoint_sha256=file_sha256(checkpoint))
    write_json(output / "training.json", details)
    save_evaluation(output / "val", samples["val"], labels, predicted, {
        "split": "val", "mode": run["mode"], "device": device, "timing": timing,
        "training_seconds": details["training_seconds"], "model_size_bytes": details["model_size_bytes"],
    })
    print(f"{run['mode']} 验证完成，{device}，产物：{output}", flush=True)


def evaluate_command(args: argparse.Namespace) -> None:
    output = inside_runs(args.run_dir)
    run = read_json(output / "run.json")
    if run["mode"] != "formal":
        raise ValueError("原始测试集只接受正式训练生成的冻结模型。")
    details = read_json(output / "training.json")
    config = validate_config(run["config"])
    config = {**config, "cpu_threads": args.cpu_threads}
    name = "model.joblib" if config["model"] == "hog_svm" else "model.pt"
    checkpoint = output / name
    if file_sha256(checkpoint) != details["checkpoint_sha256"]:
        raise ValueError("模型文件与训练记录的 SHA-256 不一致。")
    evaluation = inside_runs(args.output)
    if evaluation.exists():
        raise ValueError(f"评价输出已存在：{evaluation}")
    device = resolve_device(config, args.device)
    load_start = perf_counter()
    labels, groups = load_samples(args.data, args.splits, args.course_manifest, ("test",))
    load_seconds = perf_counter() - load_start
    if labels != run["input"]["label_order"]:
        raise ValueError("检查点标签顺序与当前课程标签映射不一致。")
    with threadpool_limits(limits=config["cpu_threads"]):
        predicted, timing = evaluate_checkpoint(
            checkpoint, config, device, groups["test"], labels, args.batch_size,
        )
    evaluation.parent.mkdir(parents=True, exist_ok=True)
    save_evaluation(evaluation, groups["test"], labels, predicted, {
        "split": "test", "mode": "formal", "device": device, "timing": timing,
        "environment": environment_info(config["model"], device), "cpu_threads": args.cpu_threads,
        "source_run": str(output),
        "input": {
            **run["input"], "dataset": str(args.data.resolve()), "partitions": ["test"],
            "counts": {"test": len(groups["test"])}, "archive_load_seconds": load_seconds,
        },
        "checkpoint_sha256": details["checkpoint_sha256"],
        "training_seconds": details["training_seconds"], "model_size_bytes": checkpoint.stat().st_size,
    })


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("train", "evaluate"):
        child = commands.add_parser(command)
        child.add_argument("--data", type=Path, required=True)
        child.add_argument("--run-dir", type=Path, required=True)
        child.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
        child.add_argument("--course-manifest", type=Path, default=DEFAULT_MANIFEST)
        child.add_argument("--device", choices=("auto", "cpu", "cuda"))
    trainer = commands.choices["train"]
    trainer.add_argument("--config", type=Path, required=True)
    trainer.add_argument("--smoke", action="store_true", help="每个集合每类 2 张，至多一轮深度训练，MobileNet 随机初始化")
    trainer.add_argument("--weights-file", type=Path)
    trainer.add_argument("--resume", action="store_true", help="从该运行目录最近一次完整保存的进度恢复")
    final = commands.choices["evaluate"]
    final.add_argument("--confirm-test", action="store_true", required=True)
    final.add_argument("--output", type=Path, required=True)
    final.add_argument("--batch-size", type=int, default=1)
    final.add_argument("--cpu-threads", type=int, default=1)
    args = parser.parse_args()
    if args.command == "evaluate" and min(args.batch_size, args.cpu_threads) < 1:
        parser.error("--batch-size 与 --cpu-threads 必须为正数")
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MPLCONFIGDIR", str(RUNS / "matplotlib-config"))
    try:
        if args.command == "train":
            train_command(args)
        else:
            evaluate_command(args)
    except (AuditError, BadZipFile, OSError, RuntimeError, ValueError) as exc:
        print(f"实验失败：{exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
