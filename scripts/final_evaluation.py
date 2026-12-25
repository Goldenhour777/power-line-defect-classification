"""按冻结协议执行 A/B 对照、最终测试、效率、鲁棒性和样例解释。"""

import argparse
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
import sys

import matplotlib
import torch
from threadpoolctl import threadpool_limits

from scripts.dataset_reference import DEFAULT_MANIFEST, read_json
from scripts.run_experiment import environment_info, file_sha256, inside_runs
from src.config import validate_config
from src.data import DEFAULT_SPLITS, SPLITS_SHA256, load_samples
from src.final_figures import (
    METRICS, NAMES, PERTURBATIONS, csv_rows, explain, grouped_bars,
    plot_efficiency, plot_perturbation_examples, plot_robustness, plot_training_ab,
)
from src.final_inference import Predictor, infer, perturb
from src.reporting import save_evaluation, scores, write_json


PROTOCOL = Path("configs/final_protocol.json")
CODE = (
    "scripts/final_evaluation.py", "src/final_inference.py", "src/final_figures.py",
    "src/models/hog_svm.py", "src/models/neural.py", "src/data.py", "src/reporting.py",
    "scripts/dataset_inputs.py", "scripts/course_images.py", "scripts/dataset_reference.py",
    "scripts/analyze_dataset.py", "src/config.py", "requirements-lock.txt",
)


def model_record(directory: Path) -> dict:
    run = read_json(directory / "run.json")
    training = read_json(directory / "training.json")
    metrics = read_json(directory / "val" / "metrics.json")
    config = validate_config(run["config"])
    checkpoint = directory / ("model.joblib" if config["model"] == "hog_svm" else "model.pt")
    digest = file_sha256(checkpoint)
    if digest != training["checkpoint_sha256"]:
        raise ValueError(f"检查点校验失败：{checkpoint}")
    if (
        run["mode"] != "formal" or run["input"]["counts"] != {"train": 6108, "val": 1527}
        or run["input"]["splits_sha256"] != SPLITS_SHA256
        or metrics["split"] != "val" or metrics["timing"]["samples"] != 1527
    ):
        raise ValueError(f"运行记录与课程正式验证协议不一致：{directory}")
    return {
        "run_dir": directory.as_posix(), "checkpoint": checkpoint.as_posix(), "sha256": digest,
        "bytes": checkpoint.stat().st_size, "config": config, "validation_macro_f1": metrics["macro_f1"],
        "training": training, "input": run["input"], "training_environment": run["environment"],
    }


def draft(output: Path, val_data: Path) -> None:
    policy = read_json(PROTOCOL)
    labels, groups = load_samples(val_data, DEFAULT_SPLITS, DEFAULT_MANIFEST, ("val",), per_class=1)
    if labels != policy["label_order"]:
        raise ValueError("验证样例标签映射与协议不一致。")
    preview = output / "protocol_preview"
    preview.mkdir(exist_ok=False)
    plot_perturbation_examples(preview / "validation_examples", groups["val"], policy["robustness"], labels)
    write_json(preview / "validation_examples.json", {
        "split": "val", "sample_paths": [s.path for s in groups["val"]], "robustness": policy["robustness"],
    })


def freeze(output: Path, baseline: Path) -> None:
    policy = read_json(PROTOCOL)
    preview = read_json(output / "protocol_preview" / "validation_examples.json")
    if preview["split"] != "val" or preview["robustness"] != policy["robustness"]:
        raise ValueError("需要先用相同扰动在验证样例上预览。")
    folders = {"hog_svm": baseline / "hog_svm", "cnn": baseline / "cnn",
               "mobile_a": baseline / "mobilenet_v3_small", "mobile_b": output / "mobile_b"}
    models = {name: model_record(folder) for name, folder in folders.items()}
    a, b = models["mobile_a"], models["mobile_b"]
    if (
        {**a["config"], "augmentation": True} != b["config"] or a["config"]["augmentation"]
        or a["training"]["initialization"] != b["training"]["initialization"]
        or any(a["training_environment"][key] != b["training_environment"][key]
               for key in ("device", "gpu", "cuda_build", "packages"))
        or a["input"]["course_manifest_sha256"] != b["input"]["course_manifest_sha256"]
    ):
        raise ValueError("A/B 的正式配置、权重来源、运行环境或数据版本不匹配。")
    validation = {name: read_json(folders[name] / "val" / "metrics.json") for name in ("mobile_a", "mobile_b")}
    for model in models.values():
        if model["input"]["label_order"] != policy["label_order"] or model["config"]["seed"] != policy["seed"]:
            raise ValueError("模型标签顺序或训练种子与协议不一致。")
    directory = output / "ab"
    directory.mkdir(exist_ok=False)
    csv_rows(directory / "validation_ab.csv", [
        {"model": name, "best_epoch": models[name]["training"]["best_epoch"],
         **{key: val[key] for key in METRICS}} for name, val in validation.items()
    ])
    csv_rows(directory / "validation_ab_per_class.csv", class_rows(validation))
    plot_training_ab(directory / "learning_curves", {
        name: models[name]["training"]["history"] for name in validation
    })
    grouped_bars(directory / "class_f1", "MobileNet A/B 逐类验证 F1",
                 ["裂纹", "破损", "闪络", "导线绝缘皮破损"],
                 {name: [item["f1"] for item in result["per_class"].values()] for name, result in validation.items()})
    selected = "mobile_b" if b["validation_macro_f1"] > a["validation_macro_f1"] else "mobile_a"
    frozen = output / "frozen_protocol.json"
    if frozen.exists():
        raise ValueError("冻结协议已经存在。")
    write_json(frozen, {
        "utc": datetime.now(timezone.utc).isoformat(), "policy": policy,
        "splits_sha256": SPLITS_SHA256, "selected_mobile_by_validation": selected,
        "augmentation_b": {"brightness_factor": [0.8, 1.2], "contrast_factor": [0.8, 1.2]},
        "metrics": {"averaging": "unweighted_macro_fixed_four_classes", "zero_division": 0,
                    "confusion_normalization": "by_true_class"},
        "perturbation_notes": "单因素，RGB 解码后在缩放前施加；Pillow GaussianBlur；噪声逐路径固定并截断。",
        "models": models, "source_sha256": {path: file_sha256(Path(path)) for path in CODE},
        "preview_sha256": file_sha256(output / "protocol_preview" / "validation_examples.json"),
    })
    (output / "frozen_protocol.sha256").write_text(file_sha256(frozen) + "\n", encoding="ascii")
    print(f"已冻结正式测试方案；验证宏 F1 选中 {selected}，两组均进入测试。", flush=True)


def frozen_protocol(output: Path) -> dict:
    path = output / "frozen_protocol.json"
    if file_sha256(path) != (output / "frozen_protocol.sha256").read_text(encoding="ascii").strip():
        raise ValueError("冻结协议校验失败。")
    frozen = read_json(path)
    for name, digest in frozen["source_sha256"].items():
        if file_sha256(Path(name)) != digest:
            raise ValueError(f"冻结后代码或环境锁定文件发生变化：{name}")
    for model in frozen["models"].values():
        if file_sha256(Path(model["checkpoint"])) != model["sha256"]:
            raise ValueError(f"冻结后检查点发生变化：{model['checkpoint']}")
    return frozen


def class_rows(results: dict) -> list[dict]:
    return [
        {"model": name, "label": label, **metrics}
        for name, row in results.items() for label, metrics in row["per_class"].items()
    ]


def test_samples(data: Path, policy: dict) -> tuple:
    labels, groups = load_samples(data, DEFAULT_SPLITS, DEFAULT_MANIFEST, ("test",))
    samples = groups["test"]
    if labels != policy["label_order"] or len(samples) != policy["test_count"]:
        raise ValueError("测试样本数或标签映射与协议不一致。")
    return labels, samples


def run_test(output: Path, frozen: dict, data: Path) -> None:
    directory = output / "test"
    directory.mkdir(exist_ok=True)
    policy = frozen["policy"]
    labels, samples = test_samples(data, policy)
    efficiency = policy["efficiency"]
    batch, warmup = efficiency["batch_size"], efficiency["warmup_batches"]
    clean, timings = {}, []

    for name, record in frozen["models"].items():
        checkpoint = Path(record["checkpoint"])
        config = record["config"]
        metrics_file = directory / name / "metrics.json"
        progress = directory / f"{name}.progress.json"
        if progress.is_file():
            previous = read_json(progress)
            clean[name] = read_json(metrics_file)
            timings.extend(previous["timings"])
            print(f"{NAMES[name]} 已完成，复用冻结记录。", flush=True)
            continue
        print(f"开始 {NAMES[name]} 正式测试与统一设备计时", flush=True)
        cpu = Predictor(checkpoint, config, len(labels), "cpu")
        y_cpu, _, cpu_timing = infer(cpu, samples, batch, warmup=warmup)
        complexity = cpu.complexity()
        own_timings = [{"model": name, "device": "cpu", "model_bytes": record["bytes"],
                        **complexity, **cpu_timing, "cpu_threads": efficiency["cpu_threads"]}]
        if name == "hog_svm":
            predictor = cpu
            predicted = y_cpu
        else:
            del cpu
            predictor = Predictor(checkpoint, config, len(labels), "cuda")
            y_gpu, _, gpu_timing = infer(predictor, samples, batch, warmup=warmup)
            predicted = y_gpu
            own_timings.append({"model": name, "device": "cuda", "model_bytes": record["bytes"],
                                **complexity, **gpu_timing, "cpu_threads": efficiency["cpu_threads"],
                                "diff_predictions_vs_cpu": sum(a != b for a, b in zip(y_cpu, y_gpu, strict=True))})
        if not metrics_file.is_file():
            save_evaluation(directory / name, samples, labels, predicted, {
                "split": "test", "mode": "formal", "device": predictor.device,
                "checkpoint_sha256": record["sha256"], "splits_sha256": frozen["splits_sha256"],
                "samples": len(samples), "score_kind": policy["cases"]["svm_score"] if predictor.is_hog else policy["cases"]["torch_score"],
            })
        clean[name] = clean_metrics = read_json(metrics_file)
        timings.extend(own_timings)
        print(f"{NAMES[name]} 原始测试：Accuracy {clean_metrics['accuracy']:.4f}，宏 F1 {clean_metrics['macro_f1']:.4f}", flush=True)
        write_json(progress, {"timings": own_timings})
        del predictor
        if name == "hog_svm":
            del cpu
        torch.cuda.empty_cache()

    destination = output / "summary"
    destination.mkdir(exist_ok=True)
    write_json(destination / "test_results.json", {"split": "test", "samples": len(samples), "models": clean})
    csv_rows(destination / "test_per_class.csv", class_rows(clean))
    for title, keys in (("baselines", ("hog_svm", "cnn", "mobile_a")), ("ab", ("mobile_a", "mobile_b"))):
        csv_rows(destination / f"test_{title}.csv", [{"model": name, **{key: clean[name][key] for key in METRICS}} for name in keys])
        grouped_bars(destination / f"test_{title}", "原始测试集 · " + ("三个基线模型" if title == "baselines" else "MobileNet A/B"),
                     list(METRICS.values()), {name: [clean[name][key] for key in METRICS] for name in keys})
    csv_rows(destination / "inference_efficiency.csv", timings)
    write_json(destination / "efficiency_protocol.json", {
        "environment": environment_info("cnn", "cuda"), **efficiency, "samples": len(samples),
        "measurement": "one pass per device after warmup; archive IO and confidence excluded; CUDA transfer included in prediction",
    })
    plot_efficiency(destination / "inference_efficiency", timings)


def evaluate_robustness(output: Path, frozen: dict, data: Path) -> None:
    destination = output / "summary"
    clean = read_json(destination / "test_results.json")["models"]
    policy = frozen["policy"]
    labels, samples = test_samples(data, policy)
    targets = [sample.label for sample in samples]
    batch = policy["efficiency"]["batch_size"]
    perturbation = policy["robustness"]
    directory = output / "robustness"
    directory.mkdir(exist_ok=True)
    robust = []
    for name, record in frozen["models"].items():
        progress = directory / f"{name}.json"
        clean_metrics = clean[name]
        own = read_json(progress)["rows"] if progress.is_file() else [{
            "model": name, "condition": "clean", "level": None,
            "accuracy": clean_metrics["accuracy"], "macro_f1": clean_metrics["macro_f1"],
            "accuracy_drop": 0.0, "macro_f1_drop": 0.0, "samples": len(samples),
        }]
        completed = {(row["condition"], row["level"]) for row in own}
        predictor = Predictor(Path(record["checkpoint"]), record["config"], len(labels), clean_metrics["device"])
        for kind in PERTURBATIONS:
            for value in perturbation[kind]:
                if (kind, value) in completed:
                    continue
                change = partial(perturb, name=kind, level=value, seed=perturbation["seed"])
                predictions, _, _ = infer(predictor, samples, batch, treatment=lambda image, key: change(image, path=key))
                observed = scores(targets, predictions, labels)
                row = {
                    "model": name, "condition": kind, "level": value,
                    **{key: observed[key] for key in ("accuracy", "macro_f1")},
                    "accuracy_drop": clean_metrics["accuracy"] - observed["accuracy"],
                    "macro_f1_drop": clean_metrics["macro_f1"] - observed["macro_f1"],
                    "samples": len(samples),
                }
                own.append(row)
                write_json(progress, {"rows": own})
                print(f"{NAMES[name]} {kind}={value:g}：宏 F1 {row['macro_f1']:.4f}", flush=True)
        robust.extend(own)
        del predictor
        torch.cuda.empty_cache()
    csv_rows(destination / "robustness.csv", robust)
    plot_robustness(destination / "robustness", robust)


def evaluate_cases(output: Path, frozen: dict, data: Path) -> None:
    clean = read_json(output / "summary" / "test_results.json")["models"]
    policy = frozen["policy"]
    labels, samples = test_samples(data, policy)
    directory = output / "interpretability"
    directory.mkdir(exist_ok=True)
    for name, record in frozen["models"].items():
        case_dir = directory / name
        case_dir.mkdir(exist_ok=True)
        if (case_dir / "cases.json").is_file():
            continue
        predictor = Predictor(Path(record["checkpoint"]), record["config"], len(labels), clean[name]["device"])
        predicted, confidence, _ = infer(predictor, samples, policy["efficiency"]["batch_size"], scored=True)
        observed = scores([sample.label for sample in samples], predicted, labels)
        if observed["confusion_matrix"] != clean[name]["confusion_matrix"]:
            raise RuntimeError(f"案例推理和正式测试结果不一致：{name}")
        explain(case_dir, name, predictor, samples, labels, predicted, confidence, policy["cases"])
        print(f"{NAMES[name]} 案例已完成", flush=True)
        del predictor
        torch.cuda.empty_cache()


def main() -> None:
    matplotlib.use("Agg")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preview", "freeze", "test", "robustness", "cases"))
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/final-seed42"))
    parser.add_argument("--baseline", type=Path, default=Path("runs/formal-seed42"))
    args = parser.parse_args()
    output = inside_runs(args.output)
    if args.stage == "freeze":
        freeze(output, inside_runs(args.baseline).relative_to(Path.cwd()))
        return
    if args.data is None:
        parser.error("该阶段必须指定数据路径。")
    if args.stage == "preview":
        draft(output, args.data)
        return
    frozen = frozen_protocol(output)
    threads = frozen["policy"]["efficiency"]["cpu_threads"]
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if not torch.cuda.is_available():
        raise RuntimeError("最终协议要求可用的 CUDA。")
    with threadpool_limits(limits=threads):
        stage = {"test": run_test, "robustness": evaluate_robustness, "cases": evaluate_cases}
        stage[args.stage](output, frozen, args.data)


if __name__ == "__main__":
    main()
