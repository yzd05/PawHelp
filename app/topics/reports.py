from datetime import datetime, timezone
import json
import math
from pathlib import Path

from app.topics.data import digest, redact
from app.topics.taxonomy import TAXONOMY_HASH, TOPIC_NAMES

REPORT_FILES = {
    "golden": "golden-predictions.report.json", "legacy": "reports/legacy-audit.json", "environment": "reports/environment-witness.json",
    "dataset": "dataset/manifest.json", "model": "model/threshold.json", "training": "model/training-history.json",
    "threshold": "model/threshold-scan.json", "evaluation": "reports/eval-report.json", "errors": "reports/error-samples.json",
}
ARTIFACT_GROUPS = {
    "corpus": ["pool-20261013.jsonl", "pool-prelabels.jsonl", "synthetic-v1.jsonl", "sample-review-approved.json", "corpus-approved-v1.jsonl", "corpus-grouped-v2.jsonl"],
    "dataset": ["dataset/train.jsonl", "dataset/val.jsonl", "dataset/test.jsonl", "dataset/manifest.json"],
    "model": ["model/config.json", "model/model.safetensors", "model/tokenizer.json", "model/tokenizer_config.json", "model/threshold.json", "model/training-history.json"],
    "reports": list(REPORT_FILES.values()),
}

def _number(value, *, probability=False) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and (not probability or 0 <= value <= 1)

def _count(value) -> bool:
    return type(value) is int and value >= 0

def _labels(value, *, empty=False) -> bool:
    return isinstance(value, list) and (empty or bool(value)) and len(value) == len(set(value)) and all(isinstance(x, str) and x in TOPIC_NAMES for x in value)

def _is_prf(obj) -> bool:
    return isinstance(obj, dict) and all(_number(obj.get(k), probability=True) for k in ("precision", "recall", "f1"))

def _valid_trial(row) -> bool:
    return isinstance(row, dict) and all(_number(row.get(k), probability=True) for k in ("threshold", "micro_f1", "macro_f1")) and _count(row.get("fp")) and _count(row.get("fn"))

def _valid(key: str, data) -> bool:
    if key == "errors":
        return isinstance(data, list) and all(
            isinstance(r, dict) and isinstance(r.get("text"), str) and isinstance(r.get("scores", {}), dict)
            and all(_labels(r.get(k), empty=k in ("missed", "extra")) for k in ("expected", "predicted", "missed", "extra"))
            and set(r["missed"]) == set(r["expected"]) - set(r["predicted"]) and set(r["extra"]) == set(r["predicted"]) - set(r["expected"])
            for r in data
        )
    if not isinstance(data, dict):
        return False
    if key == "model":
        return isinstance(data.get("model_version"), str) and bool(data["model_version"]) and _number(data.get("threshold"), probability=True) and 0 < data["threshold"] < 1 and data.get("labels") == list(TOPIC_NAMES) and isinstance(data.get("dataset_hashes"), dict)
    if key == "dataset":
        return all(isinstance(data.get(st), dict) and all(isinstance(data[st].get(sp), dict) and _count(data[st][sp].get("size")) for sp in ("train", "val", "test")) for st in ("before_augmentation", "after_augmentation")) and isinstance(data.get("overlaps", {}), dict) and all(isinstance(v, dict) for v in data.get("overlaps", {}).values())
    if key == "threshold":
        trials, chosen = data.get("trials"), data.get("chosen")
        return data.get("selection_split") == "validation_only" and isinstance(trials, list) and bool(trials) and all(_valid_trial(r) for r in trials) and _valid_trial(chosen) and chosen in trials and isinstance(data.get("validation_scores", []), list)
    if key == "training":
        return isinstance(data.get("history"), list) and all(isinstance(r, dict) for r in data["history"])
    if key == "golden":
        return _count(data.get("size")) and _number(data.get("exact_match"), probability=True) and type(data.get("gate_passed")) is bool
    if key == "evaluation":
        rows, errs = data.get("per_class"), data.get("errors")
        if not (_count(data.get("size")) and data["size"] > 0 and isinstance(rows, list) and len(rows) == len(TOPIC_NAMES) and all(_is_prf(r) and _count(r.get("support")) for r in rows) and [r.get("label") for r in rows] == list(TOPIC_NAMES) and isinstance(errs, dict) and isinstance(data.get("source_counts", {}), dict) and all(_count(errs.get(k)) for k in ("wrong_samples", "false_positive_labels", "false_negative_labels")) and _is_prf(data.get("micro")) and _is_prf(data.get("macro"))):
            return False
        if not all(isinstance(m := r.get("matrix"), list) and len(m) == 2 and all(isinstance(row, list) and len(row) == 2 and all(_count(n) for n in row) for row in m) and sum(sum(row) for row in m) == data["size"] and r["support"] == m[1][0] + m[1][1] for r in rows):
            return False
        return sum(r["matrix"][0][1] for r in rows) == errs["false_positive_labels"] and sum(r["matrix"][1][0] for r in rows) == errs["false_negative_labels"]
    return True

def _safe_path(root: Path, relative: str) -> Path:
    path = root / relative
    if not path.resolve().is_relative_to(root.resolve()):
        raise OSError("artifact outside report root")
    return path

def _iso_mtime(stat) -> str:
    return datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat()

def read_report(root: Path, relative: str) -> dict:
    try:
        path = _safe_path(root, relative)
        stat = path.stat()
        if stat.st_size > 8 * 1024 * 1024 or not isinstance(data := json.loads(path.read_text(encoding="utf-8-sig")), (dict, list)):
            raise ValueError("invalid report")
        return {"present": True, "path": relative, "data": data, "modified_at": _iso_mtime(stat)}
    except FileNotFoundError:
        return {"present": False, "path": relative}
    except (OSError, ValueError):
        return {"present": False, "path": relative, "error": "产物读取失败或格式无效"}

def _inventory_item(root: Path, relative: str) -> dict:
    item = {"path": relative, "present": False, "rows": None}
    try:
        path = _safe_path(root, relative)
        stat = path.stat()
        if not path.is_file():
            raise OSError("not a file")
        item.update(present=True, size_bytes=stat.st_size, modified_at=_iso_mtime(stat))
        if path.suffix == ".jsonl" and stat.st_size <= 16 * 1024 * 1024:
            with path.open(encoding="utf-8-sig") as stream:
                item["rows"] = sum(1 for line in stream if line.strip())
    except FileNotFoundError:
        pass
    except (OSError, UnicodeError):
        item["error"] = "文件无法读取"
    return item

def _inventory(root: Path) -> dict:
    return {group: [_inventory_item(root, rel) for rel in dict.fromkeys(paths)] for group, paths in ARTIFACT_GROUPS.items()}

def _latest_batch(root: Path) -> dict:
    try:
        paths = sorted(_safe_path(root, "reports/batches").glob("classify-*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not paths:
            return {"present": False}
        report = read_report(root, paths[0].relative_to(root).as_posix())
        if not report["present"] or not isinstance(report["data"], dict):
            return {"present": False, "error": "最近批次记录不可读"}
        data = report["data"]
        return {"present": True, "status": data.get("status"), "started_at": data.get("started_at"), "finished_at": data.get("finished_at"), "model_version": data.get("model_version"), "pending": data.get("pending"), "saved": sum(r.get("status") == "saved" for r in data.get("classified", [])), "failed": len(data.get("failed", [])), "path": report["path"]}
    except (OSError, ValueError, TypeError, AttributeError):
        return {"present": False, "error": "最近批次记录不可读"}

def acceptance_reports(project: Path) -> dict:
    root = project / "data" / "topic-classifier"
    result = {key: read_report(root, path) for key, path in REPORT_FILES.items()}
    for key, report in result.items():
        if report["present"] and not _valid(key, report["data"]):
            report.update(present=False, error="报告结构无效")
            report.pop("data", None)
    model, evaluation, dataset = (result[k].get("data", {}) for k in ("model", "evaluation", "dataset"))
    reasons = [
        msg for cond, msg in (
            (not model.get("model_version") or evaluation.get("model_version") != model.get("model_version"), "评测模型版本与当前模型不一致"),
            (evaluation.get("threshold") != model.get("threshold"), "评测阈值与当前模型不一致"),
            (evaluation.get("taxonomy_hash") != TAXONOMY_HASH or model.get("taxonomy_hash") != TAXONOMY_HASH, "评测或模型类目版本已变化"),
            (not dataset or model.get("manifest_hash") != digest(dataset), "当前数据集清单与训练记录不一致"),
            (evaluation.get("test_sha256") != model.get("dataset_hashes", {}).get("test"), "测试集摘要与训练记录不一致"),
        ) if cond
    ] if evaluation else []
    result["evaluation"].update(stale=bool(reasons), stale_reasons=reasons)
    if result["golden"]["present"]:
        result["golden"]["stale"] = result["golden"]["data"].get("taxonomy_hash") != TAXONOMY_HASH
    rows, eval_errs = result["errors"].get("data", []), evaluation.get("errors", {})
    compatible = bool(evaluation) and not reasons and len(rows) == eval_errs.get("wrong_samples") and sum(len(r.get("missed", [])) for r in rows) == eval_errs.get("false_negative_labels") and sum(len(r.get("extra", [])) for r in rows) == eval_errs.get("false_positive_labels")
    result["errors"].update(stale=not compatible, provenance="unverified_no_model_version")
    for row in rows:
        row["text"] = redact(str(row.get("text", "")))
    scan = result["threshold"].get("data", {})
    result["threshold"]["validation_size"] = len(scan.pop("validation_scores", []))
    scan.pop("validation_labels", None)
    scan["matches_model"] = bool(scan) and scan.get("chosen", {}).get("threshold") == model.get("threshold")
    policy = read_report(project / "config", "topic-acceptance.json")
    if policy["present"]:
        data, tiers = policy["data"], ("strict", "standard", "observe")
        valid = isinstance(data, dict) and all(isinstance(data.get(k), dict) and _labels(data[k].get("labels")) and (data[k].get("minimum_f1") is None or _number(data[k]["minimum_f1"], probability=True)) for k in tiers)
        if not (valid and len(labels := [lb for k in tiers for lb in data[k]["labels"]]) == len(TOPIC_NAMES) and set(labels) == set(TOPIC_NAMES)):
            policy = {"present": False, "path": "topic-acceptance.json", "error": "验收配置无效"}
    review = read_report(root, "sample-review-approved.json")
    approved = review.get("data", {})
    if not isinstance(approved, dict) or not isinstance(approved.get("items", []), list) or not isinstance(approved.get("corpus_report", {}), dict):
        approved, review["present"] = {}, False
    return {
        **result, "acceptance_policy": policy, "inventory": _inventory(root), "batch": _latest_batch(root),
        "review_summary": {"present": review["present"], "approved": approved.get("approved") is True, "samples": len(approved.get("items", [])), "approved_at": approved.get("approved_at"), "candidates": approved.get("corpus_report", {}).get("size")},
        "taxonomy_hash": TAXONOMY_HASH, "topics": list(TOPIC_NAMES), "generated_at": datetime.now(timezone.utc).isoformat(),
    }
