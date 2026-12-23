# Windows x64 环境复现

正式项目使用仓库根目录内的 `.venv`。已验证 Python 3.12.10 AMD64、pip 25.0.1、RTX 5060 Laptop GPU（计算能力 12.0）、PyTorch 2.11.0+cu128、torchvision 0.26.0+cu128 和 CUDA 12.8。GPU 测试检查了 `sm_120`、张量计算、合成数据 CNN 前向及反向传播、torchvision CUDA 算子和可用显存。依赖版本以 `requirements-lock.txt` 为准。

## 已有 wheel 目录

提供一个包含锁定文件全部 wheel 的目录。在仓库根目录运行。替换下列目录占位值。

```powershell
$wheelhouse = "路径\PythonPackages"
.\.venv\Scripts\python.exe -m pip install --no-index --only-binary=:all: --find-links $wheelhouse -r requirements-lock.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -B -m scripts.check_environment
```

## 从官方来源重建 wheel 目录

在有网络时先下载锁定版本，再执行上面的离线安装。普通依赖来自 PyPI。GPU wheel 来自 PyTorch 官方 CUDA 12.8 索引，避免从同一索引解析普通依赖。

```powershell
$wheelhouse = "路径\PythonPackages"
$baseLock = New-TemporaryFile
try {
    Get-Content requirements-lock.txt |
        Where-Object { $_ -notmatch '^(torch|torchvision)==' } |
        Set-Content -LiteralPath $baseLock.FullName -Encoding utf8
    .\.venv\Scripts\python.exe -m pip download --index-url https://pypi.org/simple --only-binary=:all: --dest $wheelhouse -r $baseLock.FullName
    if ($LASTEXITCODE) { throw "普通依赖下载失败" }
    .\.venv\Scripts\python.exe -m pip download --index-url https://download.pytorch.org/whl/cu128 --only-binary=:all: --no-deps --dest $wheelhouse "torch==2.11.0+cu128" "torchvision==0.26.0+cu128"
    if ($LASTEXITCODE) { throw "CUDA wheel 下载失败" }
} finally {
    Remove-Item -LiteralPath $baseLock.FullName
}
```

| 已核实的官方 Windows CPython 3.12 wheel | SHA-256 |
|---|---|
| `torch-2.11.0+cu128-cp312-cp312-win_amd64.whl` | `7c78215c3af4f62e63f2b2e360f1722fc719b0853c7ac22666483d9810613a4c` |
| `torchvision-0.26.0+cu128-cp312-cp312-win_amd64.whl` | `8c0d1c4fbb2c9a4d5d41d0aaa87da20e525bcb2a154ce405725b0be59456804b` |

[PyTorch 官方 wheel 索引](https://download.pytorch.org/whl/cu128/torch/) · [torchvision 官方 wheel 索引](https://download.pytorch.org/whl/cu128/torchvision/)

## 实际安装记录

本机把历史 pip HTTP 缓存中的完整响应逐个与官方发布的 SHA-256 比对，再按官方 wheel 文件名复制到本地 wheel 目录。项目用 `--no-index --find-links` 分批安装。旧环境和旧缓存保持原状，pip 缓存配置未永久改动。

- **复用历史下载的 21 个 wheel**。包括 torch、torchvision、NumPy、Pillow、Matplotlib、contourpy、cycler、filelock、fonttools、fsspec、Jinja2、kiwisolver、MarkupSafe、mpmath、networkx、packaging、pyparsing、python-dateutil、SymPy、typing-extensions、tzdata。
- **从 PyPI 新下载的 11 个 wheel**。包括 scikit-image、scikit-learn、SciPy、imageio、tifffile、lazy-loader、joblib、narwhals、threadpoolctl、cloudpickle、setuptools。

本地 `runs/environment/` 保存缓存复用清单、下载和安装日志、两批 pip 安装报告及 GPU 验证 JSON。CUDA 测试用合成数据，未下载预训练权重。
