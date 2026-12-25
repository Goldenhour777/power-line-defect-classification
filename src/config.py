"""读取实验配置并限制模型各自支持的选项。"""

import json
from pathlib import Path


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
MODELS = ("hog_svm", "cnn", "mobilenet_v3_small")


def validate_config(config: dict) -> dict:
    model = config.get("model")
    if model not in MODELS:
        raise ValueError(f"未知模型：{model}")
    defaults = json.loads((CONFIG_DIR / f"{model}.json").read_text(encoding="utf-8"))
    if model == "mobilenet_v3_small" and "geometry" not in config:
        # 第四轮检查点使用官方中心裁剪，保留原有推理方式。
        config = {**config, "geometry": "official_crop"}
    if set(config) != set(defaults):
        raise ValueError(f"配置字段必须与 configs/{model}.json 一致。")
    if config["seed"] != 42 or config["device"] not in {"auto", "cpu", "cuda"}:
        raise ValueError("种子必须是 42，设备必须是 auto、cpu 或 cuda。")
    positive_ints = ["cpu_threads", "batch_size", "image_size"]
    if model != "hog_svm":
        positive_ints += ["epochs", "patience"]
    if any(type(config[name]) is not int or config[name] < 1 for name in positive_ints):
        raise ValueError("线程、批大小、输入尺寸、轮数与早停耐心必须是正整数。")
    if model == "hog_svm":
        if config["device"] != "cpu" or config["image_size"] < 16 or config["image_size"] % 8:
            raise ValueError("HOG 使用 CPU，输入尺寸必须为至少 16 的 8 的倍数。")
        if (
            not config["c_values"] or any(not isinstance(c, (int, float)) or c <= 0 for c in config["c_values"])
            or not config["gamma_values"]
            or any(g != "scale" and (not isinstance(g, (int, float)) or g <= 0) for g in config["gamma_values"])
            or type(config["cache_features"]) is not bool
            or not isinstance(config["svc_cache_mb"], (int, float)) or config["svc_cache_mb"] <= 0
        ):
            raise ValueError("HOG 的 C、gamma、缓存配置无效。")
    else:
        if (
            config["optimizer"] not in {"adamw", "sgd"}
            or not isinstance(config["lr"], (float, int)) or config["lr"] <= 0
            or not isinstance(config["weight_decay"], (float, int)) or config["weight_decay"] < 0
            or type(config["augmentation"]) is not bool
        ):
            raise ValueError("深度模型的优化器、学习率、权重衰减或增强配置无效。")
        if model == "cnn" and config["image_size"] < 8:
            raise ValueError("自建 CNN 输入尺寸必须至少为 8。")
        if model == "mobilenet_v3_small" and (
            config["image_size"] != 224 or config["weights"] not in {"IMAGENET1K_V1", None}
            or config["geometry"] not in {"edge_pad", "official_crop"}
            or type(config["head_epochs"]) is not int or not 0 <= config["head_epochs"] <= config["epochs"]
            or not isinstance(config["finetune_lr"], (float, int)) or config["finetune_lr"] <= 0
        ):
            raise ValueError("MobileNetV3 使用 224 输入，检查权重、冻结轮数与微调学习率。")
    return config


def read_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("实验配置顶层必须是 JSON 对象。")
    return validate_config(config)


def smoke_config(config: dict) -> dict:
    small = {**config, "cpu_threads": 1, "batch_size": 4}
    if config["model"] == "hog_svm":
        small.update(c_values=config["c_values"][:1], gamma_values=config["gamma_values"][:1])
    else:
        small.update(epochs=1)
        if config["model"] == "mobilenet_v3_small":
            small.update(head_epochs=min(1, config["head_epochs"]), weights=None)
    return small
