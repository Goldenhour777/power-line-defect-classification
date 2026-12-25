# power-line-defect-classification

基于人工智能的输电线路典型缺陷识别与模型性能综合评价

## 研究目标与课程交付

输电线路巡检需要识别绝缘子裂纹、破损、闪络和导线绝缘皮破损。项目对裁剪后的缺陷图像做四分类，在同一数据划分上比较传统特征、从头训练的卷积网络和轻量迁移学习模型，分析识别性能、推理成本和适用场景。

课程要求覆盖数据分析与预处理（15 分）、模型原理与实现（25 分）、统一评价与对比（20 分）、优化对照（15 分）、鲁棒性与可解释性（10 分）、电力工程应用（5 分）、报告与汇报（10 分）。最终交付综合实验报告、可复现代码、真实训练结果与图表、课程汇报 PPT。截止日期、报告模板和汇报时长待确认。

## 数据集

使用 Power Equipment Image Dataset 的 Transmission Line Classification 子集。课程数据固定为上游 GitHub 提交 `db2e6a0aacae04c4f5b8d98efaa65e1ef13e0819` 的分类子树 `e88c91eb2af0fdb918e78ce6fb7ab5900cb79e66`。[课程版上游目录](https://github.com/xiongsiheng/Power-equipment-image-dataset/tree/db2e6a0aacae04c4f5b8d98efaa65e1ef13e0819/transmission%20line%20classification) · [原作者数据发布页](https://huggingface.co/datasets/sxiong/Power-equipment-image-dataset/tree/main)

| 标签目录 | 缺陷 | 课程版训练 | 本地训练包 | 课程版及本地测试 |
|---|---|---:|---:|---:|
| `czjyz_lw` | 瓷柱绝缘子裂纹 | 1,589 | 1,589 | 397 |
| `czjyz_ps` | 瓷柱绝缘子破损 | 4,007 | 4,007 | 1,001 |
| `czjyz_sl` | 瓷柱绝缘子闪络 | 1,254 | 1,254 | 313 |
| `dx_jypps` | 导线绝缘皮破损 | 785 | 1,164 | 291 |
| **合计** | | **7,635** | **8,014** | **2,002** |

本地包含课程版全部样本，额外 379 张全部属于训练包的 `dx_jypps`。原始数据及额外样本保存在项目外，通过路径参数读取。按表中顺序固定标签映射，训练与评价使用同一映射。

配置保存固定提交、根树、分类子树和清单 SHA-256。首次获取清单只请求 GitHub 文件树元数据。清单指纹对按路径排序的紧凑 UTF-8 JSON（路径映射到 Git blob ID 和字节数）计算。本地图片用路径、字节数和 Git blob ID 逐项比较，再用图片字节的 SHA-256 检查重复。清单与逐图报告只有本地副本。

## 模型与实验设计

| 模型 | 选择理由 |
|---|---|
| HOG + SVM | 用梯度方向描述裂纹边缘和局部纹理，结合 SVM 作为 CPU 传统机器学习基线。 |
| 自建 CNN | 从训练数据学习卷积特征，考察模型容量、训练过程和过拟合。 |
| MobileNetV3-Small 迁移学习 | 用轻量网络与预训练特征考察有限样本下的迁移收益和部署成本。 |

- 从课程版全部 7,635 张原始训练图中按类别做 80:20 分层随机划分，种子为 42。字节完全相同的训练图分入同一集合。训练、验证样本数分别为 6,108 和 1,527，原始测试集仍为 2,002。
- 保留已有的同源候选审计。当前实验范围不追加疑似同源或大规模近重复核查，也不据此排除样本。该协议仍有未核实的泄漏风险。测试集只用于数据完整性和描述性检查，以及冻结模型后的最终评价。测试数据不得用于拟合、调参、选模型或选检查点。
- 用相同测试名单和类别顺序报告 Accuracy、宏平均与逐类 Precision、Recall、F1-score 及混淆矩阵。记录训练时长与设备、模型大小、固定设备和计时口径的推理延迟及吞吐。
- 在 MobileNetV3-Small 上计划比较是否使用训练增强，控制其他变量。冻结模型与扰动参数后，比较光照、模糊和噪声对性能的影响。选取正确与错误案例，用 Grad-CAM 辅助分析。结合漏判和运行开销讨论巡检分流、人工复核和现场泛化局限。

## 环境与依赖

审计和划分使用 Python 3.12 标准库。数据分析使用 Pillow 和 Matplotlib，HOG + SVM 使用 CPU。项目已在 Windows x64、Python 3.12.10、16 GB 内存和 RTX 5060 Laptop GPU（约 8 GB 显存）上验证 `torch 2.11.0+cu128`、`torchvision 0.26.0+cu128` 与 CUDA 12.8。实际训练参数和耗时待实验。

`requirements.txt` 说明直接依赖，`requirements-lock.txt` 来自项目环境的实际安装。详见[安装来源、离线复现和 GPU 检查](docs/environment.md)。

## 运行数据审计

在仓库根目录使用项目解释器。以下为 PowerShell 示例，替换数据路径即可。

```powershell
# 首次获取固定版本的清单，仅请求文件树元数据。
.\.venv\Scripts\python.exe -B -m scripts.check_dataset --data "..\资料\人工智能大作业数据集.zip" --fetch-course-manifest --report "runs/dataset_audit/outer.json"

# 后续从本地清单离线检查，可传包含 train.zip 和 test.zip 的目录。
.\.venv\Scripts\python.exe -B -m scripts.check_dataset --data "..\资料\transmission line classification" --report "runs/dataset_audit/inner.json"
```

`--data` 也接受包含 `train/` 和 `test/` 的解压目录，或直接指定单个内层 ZIP、`train/` 或 `test/`。单个集合只报告该集合的版本覆盖。省略 `--report` 时只显示汇总。详细 JSON 含原图路径、逐文件校验值、字节重复组和同源候选，不公开。报告使用新文件名运行，可防止覆盖已有结果。

审计读取整个 ZIP 图片条目以验证 CRC，检查 JPEG 文件签名，并用课程清单识别缺失、额外与内容不符样本。旧 ZIP 的非 UTF-8 路径优先用课程清单确认，额外图片的编码推定单列。程序退出码 `0` 表示参与检查的课程样本均匹配，`1` 表示存在缺失或内容不符，`2` 表示输入、结构、CRC 或读取错误。

同源报告保留来源命名空间和原图名称，再按裁剪编号之外的完整标识分组。跨集合匹配列为疑似，跨类别组和不同命名空间下的同名原图单独统计，无法提取来源标识的图片列为无法确认。确认同源需要原图记录或人工核验。字节相同组另行记录。

## 数据统计、划分与预处理

```powershell
$dataset = "..\资料\人工智能大作业数据集.zip"
.\.venv\Scripts\python.exe -B -m scripts.analyze_dataset --data $dataset --output runs/data_analysis
.\.venv\Scripts\python.exe -B -m scripts.prepare_splits --data $dataset --output data/splits/course-seed42
```

课程版清单先用审计命令缓存。分析脚本完整解码 7,635 张原始训练图和 2,002 张原始测试图，当前均为 RGB、三通道 JPEG，损坏 0 张。输出类别分布、宽高分布和训练样例的 300 DPI PNG 与 PDF。中文字体可用 `--font` 指定。样例图、带原图文件名的 JSON 和划分清单保存在本地忽略目录。再次运行时使用新的输出目录。

划分先计算每类的验证配额，把重复图片作为一个整体，再将这些组与单张图一起按固定种子打乱，按配额分配验证集。两张已知字节相同的训练图均落在训练集。生成的 CSV 包含相对路径、集合、标签和类别编号，可从同一清单与输入重建。

| 模型 | 预处理基线 |
|---|---|
| HOG + SVM | 校正 EXIF 方向后转灰度，长边缩放到 128 像素，短边保持比例后做边缘填充，映射至 `[0,1]` 后提取 HOG。HOG 采用局部块归一化，SVM 若使用特征标准化，仅用训练数据拟合。 |
| 自建 CNN | 保留 RGB，长边缩放至 224，等比例后做边缘填充并映射到 `[0,1]`。若追加通道标准化，其均值和标准差只从 6,108 张训练图估计。 |
| MobileNetV3-Small | 保留 RGB，长边等比例缩放至 224 后复制边缘填充，使用 IMAGENET1K_V1 的 RGB 均值和标准差归一化。 |

实际图像长边均为 256 像素，短边变化较大。等比例缩放可以保留缺陷形状，填充可保留靠边的细节。HOG 的 128 像素版本是 CPU 起点，后续仅用训练和验证检查细裂纹特征是否受损。随机亮度或对比度增强只在训练侧的对照组启用，验证和测试均使用预先固定的确定性处理。

## 目录与进度

```text
README.md                     项目说明、实验协议和运行方法
AGENTS.md                     开发协作与实验约定
configs/course_dataset.json   课程版固定引用与清单指纹
scripts/                      审计、数据读取、数据分析、划分和 GPU 检查
src/                          实验配置、预处理、模型和共享评价逻辑
tests/                        数据审计和划分回归测试
requirements.txt              直接依赖声明
requirements-lock.txt         实测项目依赖版本
docs/environment.md           安装来源与复现说明
hello.py                      现有环境检查
data/manifests/               本地课程版本缓存，由程序创建
data/splits/                  本地划分清单
runs/                         本地图表、环境日志和审计结果
```

已完成项目初始化、课程版数据审计、图像解码统计、固定划分、GPU 验证、官方预训练权重加载和三模型正式训练。三种最佳模型均已在固定验证集上评价，原始测试集评价待后续阶段。[三个模型的配置、运行方法和输出](docs/experiments.md)

## 实验结果

以下结果来自 seed42 的 1,527 张验证图，检查点按验证宏 F1 选择。详细逐类指标、混淆矩阵和计时保存于本地 `runs/formal-seed42/`。

| 模型 | Accuracy | 宏 Precision | 宏 Recall | 宏 F1 |
|---|---:|---:|---:|---:|
| HOG + SVM | 0.7780 | 0.8165 | 0.6849 | 0.7297 |
| 自建 CNN | 0.6621 | 0.6695 | 0.5449 | 0.5790 |
| MobileNetV3-Small | 0.9188 | 0.9115 | 0.9069 | 0.9089 |

已按冻结协议完成原始测试评价、MobileNet 亮度与对比度增强对照、同设备推理计时、鲁棒性与误判解释。运行方法见[最终评价与报告素材](docs/final_experiments.md)，本地正式结果和图表索引位于 `runs/final-seed42/summary/`。
