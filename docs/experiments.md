# 三模型实验运行说明

所有命令从项目根目录运行，使用锁定的现有 `.venv`。数据沿用 seed42 清单，训练 6,108 张、验证 1,527 张、测试 2,002 张，四类编号依次为 `czjyz_lw`、`czjyz_ps`、`czjyz_sl`、`dx_jypps`。训练入口只读取原始训练分区，包含训练和验证两个子集。原始测试集由单独的 `evaluate` 命令打开。

## 模型与配置

| 配置 | 算法和预处理 | 训练参数 |
|---|---|---|
| `configs/hog_svm.json` | 灰度，长边等比缩放至 128，复制边缘填充，像素缩放至 [0,1]。HOG 用 9 个方向、8×8 cell、2×2 block 与 L2-Hys，产生 8,100 维特征。StandardScaler 和 RBF SVM 在同一 Pipeline 中拟合。 | CPU 1 线程，C 为 1、4，gamma 为 scale、0.00001，共四组。SVC 缓存上限 256 MiB。 |
| `configs/cnn.json` | RGB 等比缩放加边缘填充至 224×224，像素缩放至 [0,1]。三段卷积、BatchNorm、ReLU 和池化依次将通道数变为 16、32、64，全局平均池化和线性分类头输出四类。 | AdamW，学习率 0.001，batch 16，最多 15 epoch，早停耐心 4。 |
| `configs/mobilenet_v3_small.json` | 替换 torchvision MobileNetV3-Small 的末级线性层为四分类头。长边等比缩放至 224，复制边缘填充，保留 IMAGENET1K_V1 的 RGB 归一化。 | AdamW，batch 16，先冻结特征训练分类头 3 epoch（学习率 0.001），再解冻整个网络（学习率 0.0001），共最多 12 epoch，微调阶段早停耐心 4。 |

两个深度模型使用交叉熵和验证宏 F1 保存最佳检查点。DataLoader 使用 0 个额外进程。CNN 可配置 AdamW 或带动量的 SGD。MobileNet 冻结时同时固定特征层的 BatchNorm 统计量。设 `head_epochs` 等于 `epochs` 可只训练分类头，设为 0 可直接全网络微调。设 `augmentation: true` 启用训练侧的亮度和对比度扰动，验证和测试继续使用固定变换。

MobileNet 的默认训练配置要求本地官方权重。将相应文件放入 Torch Hub 缓存或通过 `--weights-file` 指定。程序按 torchvision 官方文件名 SHA-256 前缀核验，只从本地读取，运行记录保存完整 SHA-256。训练侧四类共八张样例中，官方变换裁剪后保留约 39%–72% 的画面面积。本项目用等比例填充保留画面边缘，`geometry: official_crop` 可复现官方几何变换。[IMAGENET1K_V1 官方变换](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html)

标准化后的 HOG 特征使 `scale` 接近 8100 的倒数，具体值受常量列影响。第二档取 0.00001，扩大四组有限搜索覆盖的空间。`search_progress.json` 记录各组实际生效 gamma、拟合时间和验证结果。

## 命令

每次指定一个新的 `runs/` 子目录。添加 `--smoke` 后训练和验证各按类取 2 张，HOG 只拟合第一组参数，深度模型只运行一个 epoch，MobileNet 随机初始化。冒烟结果只用于核对运行流程。

获得正式训练授权后，可逐条运行以下命令。替换数据路径和 MobileNet 权重路径。

```powershell
$dataPath = "..\资料\人工智能大作业数据集.zip"
$localWeights = "路径\mobilenet_v3_small-047dcff4.pth"
.\.venv\Scripts\python.exe -B -m scripts.run_experiment train --data $dataPath --config configs/hog_svm.json --run-dir runs/formal/hog_svm --device cpu
.\.venv\Scripts\python.exe -B -m scripts.run_experiment train --data $dataPath --config configs/cnn.json --run-dir runs/formal/cnn --device cuda
.\.venv\Scripts\python.exe -B -m scripts.run_experiment train --data $dataPath --config configs/mobilenet_v3_small.json --run-dir runs/formal/mobilenet_v3_small --device cuda --weights-file $localWeights
```

运行中断后，可对同一目录和同一命令添加 `--resume`。HOG 复用特征缓存，从下一组参数继续。深度模型从最近完成的轮次恢复模型、优化器、随机状态及早停状态，尚未完成的轮次重新运行。已完成验证的目录不可续训。深度模型在分类头和微调两个阶段共用全局验证宏 F1 最佳检查点。

建议先跑 HOG + SVM，取完整特征提取和首组拟合的 CPU 实测，再运行自建 CNN 的首轮确认显存和耗时，最后做 MobileNet 分类头与全网络微调。HOG 训练与验证的 float32 特征矩阵约 236 MiB，另需容纳缩放、SVM 内部副本、核缓存和原始压缩字节。CNN 和 MobileNet 的 batch 16 对应每轮 382 个训练批次。正式显存峰值和运行时长待实测，冒烟测试的耗时不作为正式训练预算。

冻结配置和检查点之后才使用下列评价入口。比较 CPU 推理时，对三个模型使用同一设备、线程数和批大小。CUDA 性能可另行记录。计时预热两个批次，分别记录解码与预处理、模型阶段和两者合计。模型阶段包含 SVM 流水线预测，或深度模型的设备传输和前向预测。档案读取时间单独记录。

```powershell
.\.venv\Scripts\python.exe -B -m scripts.run_experiment evaluate --data $dataPath --run-dir runs/formal/cnn --confirm-test --device cpu --cpu-threads 1 --batch-size 1 --output runs/evaluation/cnn_cpu
```

## 本地实验产物

- `run.json` 保存配置、设备、依赖版本、Git 状态、数据和划分指纹以及读取数量。
- `training.json` 保存验证选择、训练时间、检查点哈希、模型大小及初始化信息。HOG 分开记录特征提取、网格搜索和选中模型的拟合时间。深度训练按轮保存损失与验证指标。
- `history.json` 和 `last.pt` 分别保存深度模型逐轮记录和最近恢复状态。逐轮记录包含训练与验证指标、显存峰值及早停计数，改善时保留对应轮次的最佳权重文件。
- 检查点为 `model.joblib` 或 `model.pt`。深度模型另有结构、参数总数和学习曲线。只加载本项目生成或来源已核实的检查点。
- `val/` 和单独的测试输出采用相同的评价格式，包含 Accuracy、宏 Precision／Recall／F1、逐类指标和 Support、混淆矩阵及按真实类别归一化矩阵、效率和逐样本预测。训练侧和验证侧的 HOG 缓存在 `runs/hog_cache/`。

三个正式运行分别存入同一目录下的 `hog_svm/`、`cnn/` 和 `mobilenet_v3_small/` 后，可生成中文验证对比图和 CSV。

```powershell
.\.venv\Scripts\python.exe -B -m scripts.summarize_validation --runs runs/formal
```
