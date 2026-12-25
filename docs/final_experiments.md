# 最终评价与报告素材

课程数据版本、seed 42 划分和三种基线检查点来自前序阶段。A 是原始 MobileNetV3-Small，B 从同一份官方 ImageNet 权重重新起训，只开启训练期亮度与对比度扰动。两个乘数各在 0.8–1.2 内采样，验证与测试使用相同的确定性预处理。A/B 按验证宏 F1 选择，同分保留 A。两组都保留供测试对照。原始测试只用于冻结后的评价。

## 按顺序复现

在仓库根目录运行，数据路径为占位示例。为保留原始结果，使用全新的运行目录。这里的 B 配置直接复制 A 组实际运行配置，只改变增强开关。

```powershell
$python = ".\.venv\Scripts\python.exe"
$source = "..\资料\transmission line classification"
$train = Join-Path $source "train.zip"
$test = Join-Path $source "test.zip"
$weights = "runs/round5-weights/mobilenet_v3_small-047dcff4.pth"
$baseline = "runs/formal-seed42"
$output = "runs/final-reproduction"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MPLCONFIGDIR = Join-Path (Get-Location) "runs/matplotlib-config"
New-Item -ItemType Directory -Path $output -ErrorAction Stop
$config = (Get-Content "$baseline/mobilenet_v3_small/run.json" -Raw | ConvertFrom-Json).config
$config.augmentation = $true
$config | ConvertTo-Json | Set-Content "$output/mobile_b.json" -Encoding utf8NoBOM
& $python -u -B -m scripts.run_experiment train --data $train --config "$output/mobile_b.json" --run-dir "$output/mobile_b" --device cuda --weights-file $weights
if ($LASTEXITCODE) { throw "增强组训练失败" }
& $python -B -m scripts.final_evaluation preview --data $train --output $output
if ($LASTEXITCODE) { throw "验证扰动预览失败" }
& $python -B -m scripts.final_evaluation freeze --output $output --baseline $baseline
if ($LASTEXITCODE) { throw "协议冻结失败" }
foreach ($stage in "test","robustness","cases") {
    & $python -u -B -m scripts.final_evaluation $stage --data $test --output $output
    if ($LASTEXITCODE) { throw "$stage 失败" }
}
& $python -B -m scripts.index_experiments --output $output
```

冻结文件保存来源、模型哈希、代码指纹、配置、选出的 MobileNet 版本和测试规则。测试阶段使用同一份已验证的 2,002 张原始测试名单。测试、鲁棒性和案例阶段可复用已保存的模型或扰动结果，源代码及检查点校验必须与冻结记录相符。

## 计时、扰动和解释口径

- 四种配置在同一 CPU、单线程、批大小 16、相同图像顺序和两个预热批次下计时。三个深度检查点另在 RTX 5060 上按同批次规则计时。报告解码与预处理、独立 HOG 提取、分类预测及端到端时间。神经特征提取计入网络前向，CUDA 预测阶段包含设备传输。端到端计时排除磁盘读取、预热与置信分数计算。
- 按冻结配置进行单因素扰动。在 RGB 解码后、模型缩放前，分别施加亮度倍率 0.65／1.35、Pillow 高斯模糊半径 1.5／3.0 像素、高斯噪声标准差 10／25 像素值。噪声由种子 42 与相对路径确定，同图同强度跨模型一致。性能下降等于原始指标减扰动指标，负值表示扰动后该次观测较高。
- 对每个真实类各取模型分数最高的一张正确图和一张错误图，同分按路径排序。深度模型用最大 Softmax 分数，HOG + SVM 用前两名 OVR 决策分数间隔。这两个量不适合跨模型比较，也未做概率校准。Grad-CAM 针对预测类别，热图可用于查找模型关注线索。HOG 可见局部梯度方向，不能直接对应 SVM 的分类贡献。

正式运行位于 `runs/final-seed42/`。优先查看其中 `summary/index.md`、`summary/experiment_scores.csv`、`summary/experiment_results.json` 和 `summary/figure_index.csv`。逐图预测、带原图的案例和正式检查点留在本地。
