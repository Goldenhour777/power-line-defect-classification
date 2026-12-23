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

- 同源候选经核验后，再从原始训练集生成约 80:20 的分组分层划分，种子为 42。记录版本、规则、样本清单和实际比例。原始测试集保持独立，测试数据不得用于拟合、调参、选模型或选检查点。
- 用相同测试名单和类别顺序报告 Accuracy、宏平均与逐类 Precision、Recall、F1-score 及混淆矩阵。记录训练时长与设备、模型大小、固定设备和计时口径的推理延迟及吞吐。
- 在 MobileNetV3-Small 上计划比较是否使用训练增强，控制其他变量。冻结模型与扰动参数后，比较光照、模糊和噪声对性能的影响。选取正确与错误案例，用 Grad-CAM 辅助分析。结合漏判和运行开销讨论巡检分流、人工复核和现场泛化局限。

## 环境与依赖

审计使用 Python 3.12 标准库，可用现有 `.venv` 在 CPU 上运行。后续 HOG + SVM 使用 CPU，深度模型计划使用支持 CUDA 的 NVIDIA GPU。当前计划的验证环境为 Windows、Python 3.12.10、16 GB 内存和 RTX 5060 Laptop GPU（8 GB 显存）。实际训练配置和显存需求以冒烟测试为准。

普通训练与可视化依赖列在 `requirements.txt`。PyTorch 与 torchvision 单独安装，使用同一个 [PyTorch 官方构建源](https://pytorch.org/get-started/locally/)，并按[官方版本配对表](https://pytorch.org/get-started/previous-versions/)选择支持 Python 3.12 与目标 GPU 的组合。命令形式为 `python -m pip install torch==版本 torchvision==匹配版本 --index-url 官方构建地址`。具体版本及构建地址待环境验证。验证后记录实际安装源和版本，再生成锁定文件。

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

## 目录与进度

```text
README.md                     项目说明、实验协议和运行方法
AGENTS.md                     开发协作与实验约定
configs/course_dataset.json   课程版固定引用与清单指纹
scripts/                      审计入口、数据读取与版本校验
tests/                        路径编码、分组、版本与 CRC 的回归测试
requirements.txt              直接依赖声明
hello.py                      现有环境检查
data/manifests/               本地课程版本缓存，由程序创建
runs/dataset_audit/           本地审计输出，由程序按需创建
```

本阶段完成项目初始化、课程版本校验和标准库审计。图像完整解码、尺寸、通道、像素级重复、感知哈希与原图同源复核待后续完成。训练与验证清单待审计结果确认后生成。模型实现、依赖安装、GPU 运算和所有正式实验均待完成。

## 实验结果

| 模型 | Accuracy | 宏 Precision | 宏 Recall | 宏 F1 | 混淆矩阵 | 推理延迟 |
|---|---|---|---|---|---|---|
| HOG + SVM | 待实验 | 待实验 | 待实验 | 待实验 | 待实验 | 待实验 |
| 自建 CNN | 待实验 | 待实验 | 待实验 | 待实验 | 待实验 | 待实验 |
| MobileNetV3-Small | 待实验 | 待实验 | 待实验 | 待实验 | 待实验 | 待实验 |
