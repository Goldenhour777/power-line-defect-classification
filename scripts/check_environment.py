"""在当前解释器下核验主要依赖和 RTX 5060 所需的 CUDA 运算。"""

import importlib.metadata as metadata
import json
import platform
import struct
import sys

import matplotlib
import numpy
import PIL
import scipy
import skimage
import sklearn
import torch
import torchvision
from torch import nn


def check_gpu() -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("当前 PyTorch 无法使用 CUDA。")

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    architecture = f"sm_{props.major}{props.minor}"
    compiled_architectures = torch.cuda.get_arch_list()
    if architecture not in compiled_architectures:
        raise RuntimeError(f"构建没有为当前 GPU 架构 {architecture} 编译内核。")

    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats(device)
    vector = torch.arange(4, device=device)
    square_sum = vector.square().sum().item()
    if square_sum != 14:
        raise RuntimeError(f"CUDA 张量运算结果异常：{square_sum}")

    # 运行合成数据的单次前向与反向传播，验证卷积和分类损失的 CUDA 路径。
    model = nn.Sequential(
        nn.Conv2d(3, 8, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(8, 4),
    ).to(device)
    inputs = torch.randn(4, 3, 32, 32, device=device)
    labels = torch.arange(4, device=device)
    logits = model(inputs)
    loss = nn.functional.cross_entropy(logits, labels)
    loss.backward()
    if tuple(logits.shape) != (4, 4) or not torch.isfinite(loss).item():
        raise RuntimeError("CNN 输出形状或损失异常。")
    if any(
        parameter.grad is None or not torch.isfinite(parameter.grad).all().item()
        for parameter in model.parameters()
    ):
        raise RuntimeError("CNN 反向传播未得到有限梯度。")

    boxes = torch.tensor([[0, 0, 4, 4], [0, 0, 3, 3]], dtype=torch.float32, device=device)
    scores = torch.tensor([0.9, 0.8], device=device)
    indices = torchvision.ops.nms(boxes, scores, 0.5)
    if indices.tolist() != [0]:
        raise RuntimeError("torchvision CUDA 原生算子结果异常。")
    torch.cuda.synchronize(device)
    free, total = torch.cuda.mem_get_info(device)
    return {
        "available": True,
        "device": props.name,
        "compute_capability": [props.major, props.minor],
        "cuda_build": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "compiled_architectures": compiled_architectures,
        "free_memory_bytes": free,
        "total_memory_bytes": total,
        "smoke_test_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "cuda_vector_square_sum": square_sum,
        "cnn_output_shape": list(logits.shape),
        "cnn_cross_entropy_loss": loss.item(),
        "cnn_finite_gradients": True,
        "torchvision_cuda_nms_indices": indices.tolist(),
    }


def main() -> int:
    if sys.prefix == sys.base_prefix:
        raise RuntimeError("请通过项目虚拟环境运行此检查。")
    libs = (PIL, numpy, scipy, sklearn, skimage, matplotlib, torch, torchvision)
    report = {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "architecture": platform.machine(),
        "bits": struct.calcsize("P") * 8,
        "pip": metadata.version("pip"),
        "libraries": {library.__name__: library.__version__ for library in libs},
        "gpu": check_gpu(),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
