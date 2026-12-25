"""核对实测数据并建立课程报告所需的表格和图表索引。"""

import argparse
import csv
from pathlib import Path

from scripts.dataset_reference import read_json
from scripts.final_evaluation import frozen_protocol
from scripts.run_experiment import inside_runs
from src.final_figures import METRICS, NAMES, csv_rows
from src.reporting import write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/final-seed42"))
    args = parser.parse_args()
    root = inside_runs(args.output)
    protocol = frozen_protocol(root)
    summary = root / "summary"
    clean = read_json(summary / "test_results.json")["models"]
    dataset = read_json(Path("runs/data_analysis/summary.json"))
    splits = read_json(Path("data/splits/course-seed42/summary.json"))
    if splits["splits_csv_sha256"] != protocol["splits_sha256"]:
        raise ValueError("汇总的划分指纹不一致。")

    scores = []
    runs = {}
    for model_key, record in protocol["models"].items():
        run = Path(record["run_dir"])
        val = read_json(run / "val" / "metrics.json")
        for split, result in (("val", val), ("test", clean[model_key])):
            scores.append({"model": model_key, "split": split,
                           "samples": sum(item["support"] for item in result["per_class"].values()),
                           **{key: result[key] for key in METRICS}})
        cases = read_json(root / "interpretability" / model_key / "cases.json")
        runs[model_key] = {
            "model": NAMES[model_key], "run": record["run_dir"], "checkpoint_sha256": record["sha256"],
            "config": record["config"], "training": record["training"],
            "validation": val, "test": clean[model_key], "interpretability_case_count": len(cases["cases"]),
        }
    csv_rows(summary / "experiment_scores.csv", scores)
    with (summary / "robustness.csv").open(encoding="utf-8-sig", newline="") as stream:
        robustness = list(csv.DictReader(stream))
    with (summary / "inference_efficiency.csv").open(encoding="utf-8-sig", newline="") as stream:
        efficiency = list(csv.DictReader(stream))
    if len(robustness) != 28 or len(efficiency) != 7:
        raise ValueError("预期四种模型各七个鲁棒性条件、七种设备计时组合。")
    write_json(summary / "experiment_results.json", {
        "dataset": {key: dataset[key] for key in ("counts", "totals", "decoded", "channel_counts", "dimensions")},
        "splits": splits, "selected_mobile_by_validation": protocol["selected_mobile_by_validation"],
        "models": runs, "robustness_csv": (summary / "robustness.csv").as_posix(),
        "efficiency_csv": (summary / "inference_efficiency.csv").as_posix(),
    })

    index = [
        ("数据类别分布", Path("runs/data_analysis/class_distribution")),
        ("数据宽高分布", Path("runs/data_analysis/image_dimensions")),
        ("每类训练样例", Path("runs/data_analysis/training_examples")),
        ("HOG 四组搜索", Path(protocol["models"]["hog_svm"]["run_dir"]) / "parameter_search"),
        ("三基线验证比较", Path("runs/formal-seed42/summary/validation_comparison")),
        ("自建 CNN 训练曲线", Path(protocol["models"]["cnn"]["run_dir"]) / "learning_curves"),
        ("MobileNet A/B 学习曲线", root / "ab" / "learning_curves"),
        ("MobileNet A/B 验证逐类 F1", root / "ab" / "class_f1"),
        ("验证样例扰动预览", root / "protocol_preview" / "validation_examples"),
        ("三基线原始测试比较", summary / "test_baselines"),
        ("MobileNet A/B 原始测试比较", summary / "test_ab"),
        ("同设备推理效率", summary / "inference_efficiency"),
        ("最终鲁棒性对比", summary / "robustness"),
    ]
    for name in NAMES:
        index.append((f"{NAMES[name]} 验证混淆矩阵", Path(protocol["models"][name]["run_dir"]) / "val" / "confusion"))
        index.append((f"{NAMES[name]} 测试混淆矩阵", root / "test" / name / "confusion"))
        index.append((f"{NAMES[name]} 正确和误判案例", root / "interpretability" / name / "cases"))
    rows = []
    for title, stem in index:
        png, pdf = stem.with_suffix(".png"), stem.with_suffix(".pdf")
        if not png.is_file() or not pdf.is_file():
            raise FileNotFoundError(stem)
        rows.append({"title": title, "png": png.resolve().relative_to(Path.cwd()).as_posix(),
                     "pdf": pdf.resolve().relative_to(Path.cwd()).as_posix()})
    csv_rows(summary / "figure_index.csv", rows)
    lines = ["# 课程实验结果索引", "", "路径相对于项目根目录。逐图预测和检查点存于本地 runs。", "",
             "## 统计数据", "",
             "- experiment_scores.csv 保存正式验证和测试总体指标。",
             "- experiment_results.json 保存数据、划分、模型配置、完整训练记录及逐类结果。",
             "- test_per_class.csv、robustness.csv、inference_efficiency.csv 保存分项结果。",
             "- figure_index.csv 保存全部图表的 PNG 和 PDF 路径。",
             *(["- [case_analysis.md](case_analysis.md) 记录人工核对后的案例分析。"]
               if (summary / "case_analysis.md").is_file() else []), "",
             "## 图表", "", "| 图表 | PNG 路径 | PDF 路径 |", "|---|---|---|"]
    lines.extend(f"| {r['title']} | `{r['png']}` | `{r['pdf']}` |" for r in rows)
    (summary / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"已核对 {len(scores)} 项验证／测试总体结果、{len(robustness)} 项鲁棒性记录、{len(rows)} 组图表。")


if __name__ == "__main__":
    main()
