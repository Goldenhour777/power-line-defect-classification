"""读取固定的课程数据版本并校验本地清单。"""

import hashlib
import json
from collections import Counter
from pathlib import Path
from urllib.request import Request, urlopen


class AuditError(Exception):
    """可向命令行用户直接报告的审计错误。"""


COURSE_SPEC = Path(__file__).resolve().parents[1] / "configs" / "course_dataset.json"
DEFAULT_MANIFEST = COURSE_SPEC.parents[1] / "data" / "manifests" / "course-dataset.json"
SPLITS = ("train", "test")
JPEG_SUFFIXES = {".jpg", ".jpeg"}
type Manifest = dict[str, tuple[str, int]]


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        result = json.load(stream)
    if not isinstance(result, dict):
        raise AuditError(f"JSON 顶层必须是对象：{path}")
    return result


def tree_metadata(repository: str, resource: str) -> dict:
    url = f"https://api.github.com/repos/{repository}/git/{resource}"
    request = Request(url, headers={"User-Agent": "power-line-dataset-audit"})
    with urlopen(request, timeout=30) as response:
        return json.load(response)


def fetch_reference(spec: dict) -> Manifest:
    repository = spec["repository"]
    commit = tree_metadata(repository, f"commits/{spec['commit']}")
    if commit["sha"] != spec["commit"] or commit["tree"]["sha"] != spec["root_tree"]:
        raise AuditError("上游提交或根树与固定版本不一致。")
    root = tree_metadata(repository, f"trees/{spec['root_tree']}")
    subset = next((item for item in root["tree"] if item["path"] == spec["subset"]), {})
    if root.get("truncated") or subset.get("sha") != spec["subset_tree"]:
        raise AuditError("上游分类子树与固定版本不一致。")
    tree = tree_metadata(repository, f"trees/{spec['subset_tree']}?recursive=1")
    if tree["sha"] != spec["subset_tree"] or tree.get("truncated"):
        raise AuditError("上游分类子树标识不匹配或返回被截断。")
    return {
        item["path"]: (item["sha"], item["size"])
        for item in tree["tree"]
        if item["type"] == "blob"
    }


def validate_reference(files: Manifest, spec: dict) -> None:
    # 对按路径排序的规范 JSON 求指纹，本地缓存和 API 返回使用同一校验方式。
    canonical = json.dumps(files, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    if digest != spec["manifest_sha256"]:
        raise AuditError(f"课程版清单指纹不匹配：SHA-256 {digest}")
    counts = Counter(tuple(path.split("/")[:2]) for path in files)
    expected = Counter(
        {(split, label): count for split, classes in spec["counts"].items() for label, count in classes.items()}
    )
    if counts != expected:
        raise AuditError("课程版清单中的类别数量与项目配置不一致。")


def load_reference(path: Path, spec: dict, fetch: bool) -> Manifest:
    if path.is_file():
        files = read_json(path)
        validate_reference(files, spec)
        return {name: (oid, size) for name, (oid, size) in files.items()}
    if not fetch:
        raise AuditError(f"找不到课程版清单：{path}。首次运行请添加 --fetch-course-manifest。")
    files = fetch_reference(spec)
    validate_reference(files, spec)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(files, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write("\n")
    return files
