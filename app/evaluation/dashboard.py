from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

from app.knowledge.confidence import EvidenceGate

TREND_METRICS = ("recall_at_k", "mrr", "faithfulness", "refusal_accuracy")

def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)

def _quantile(values, fraction):
    ordered = sorted(values)
    if not ordered:
        return None
    index = (len(ordered) - 1) * fraction
    low, high = math.floor(index), math.ceil(index)
    return ordered[low] + (ordered[high] - ordered[low]) * (index - low)

def _label_snapshot(directory, digest, artifact):
    if not isinstance(digest, str) or len(digest) != 64:
        raise ValueError("校准文件未绑定标注快照 SHA256，不能重现扫描")
    allowed = {v for v in (artifact.get("scoring_fingerprint"), artifact.get("legacy_scoring_fingerprint")) if v is not None}
    for path in sorted(directory.glob("*.json")):
        if path.is_symlink() or path.stat().st_size > 10_000_000:
            continue
        raw = path.read_bytes()
        lf = raw.replace(b"\r\n", b"\n")
        if digest not in {hashlib.sha256(b).hexdigest() for b in (raw, lf, lf.replace(b"\n", b"\r\n"))}:
            continue
        data = json.loads(raw)
        if data.get("reranker_model") != artifact.get("reranker_model") or data.get("dataset_sha256") != artifact.get("dataset_sha256") or data.get("scoring_fingerprint") not in allowed:
            raise ValueError("标注快照的评分输入 / 数据集与校准记录不一致")
        rows = data["rows"]
        if not isinstance(rows, list) or not rows or any(type(r.get("sufficient")) is not bool for r in rows):
            raise ValueError("标注快照缺少独立布尔标签")
        if data.get("label_scope") != "relevance_prefilter":
            raise ValueError("标注不是相关性标签，不能混入相关性阈值扫描")
        return rows
    raise ValueError("找不到校准记录绑定的标注快照；不会用其他评估结果替代")

def _score_rows(rows):
    return [(0.6 * top1 + 0.25 * min(sum(scores) / 3.0, 1.0) + 0.15 * max(0.0, top1 - top2), row["sufficient"], bool(row["evidence"])) for row in rows for scores in (sorted((max(0.0, min(1.0, float(c.get("score", 0)))) for c in row["evidence"] if c.get("answer") and math.isfinite(float(c.get("score", 0)))), reverse=True),) for top1, top2 in ((scores[0] if scores else 0.0, scores[1] if len(scores) > 1 else 0.0),)]

def _rates(scored, threshold):
    pos = sum(label for _, label, _ in scored)
    neg = len(scored) - pos
    tp = sum(label and ret and s >= threshold for s, label, ret in scored)
    fp = sum(not label and ret and s >= threshold for s, label, ret in scored)
    return {"threshold": threshold, "relevant_pass_rate": tp / pos if pos else None, "irrelevant_pass_rate": fp / neg if neg else None, "unsafe_share": fp / (tp + fp) if tp + fp else None, "accepted": tp + fp, "unsafe_accepted": fp, "size": len(scored)}

def _recommend(training, validation):
    if len(training) < 30 or len(validation) < 10 or any(not any(lb == exp for _, lb, _ in part) for part in (training, validation) for exp in (True, False)):
        raise ValueError("训练至少30条、独立验证至少10条，且都需包含两类标签")
    eligible = [r for r in (_rates(training, t / 1000) for t in range(1001)) if r["accepted"] and r["unsafe_share"] <= 0.05]
    if not eligible:
        raise ValueError("训练集没有满足放行中不相关占比 ≤ 5% 的候选阈值")
    best = max((r["relevant_pass_rate"], -r["unsafe_share"]) for r in eligible)
    tied = [r["threshold"] for r in eligible if (r["relevant_pass_rate"], -r["unsafe_share"]) == best]
    threshold = round((min(tied) + max(tied)) / 2, 3)
    held = _rates(validation, threshold)
    return threshold, [min(tied), max(tied)], held["accepted"] > 0 and held["unsafe_share"] <= 0.05 and held["relevant_pass_rate"] >= 0.5

def calibration_report(settings, root):
    root = Path(root)
    report = {"available": False, "active": False, "active_threshold": None, "recommended_threshold": None, "generated_at": datetime.now(timezone.utc).isoformat(), "message": "尚无可用校准报告", "distributions": [], "scan": []}
    try:
        path = Path(getattr(settings, "evidence_calibration_path", "config/evidence-calibration.json"))
        path = root / path if not path.is_absolute() and (root / path).is_file() else path
        artifact = json.loads(path.read_text(encoding="utf-8"))
        decision = EvidenceGate(settings, root / "knowledge").check([], legacy_confident=False)
        report.update(active=decision.calibrated, active_threshold=decision.threshold, published_threshold=artifact.get("threshold"), active_reason=decision.reason)
        if artifact.get("formula_version") != 2 or artifact.get("purpose") != "relevance_prefilter":
            raise ValueError("该历史校准不是当前相关性预筛公式，不能混合分析")
        directory = root / "reports" / "confidence-calibration"
        training, validation = _label_snapshot(directory, artifact.get("training_labels_sha256"), artifact), _label_snapshot(directory, artifact.get("validation_labels_sha256"), artifact)
        ids = [{r["case_id"] for r in part} for part in (training, validation)]
        if ids[0] & ids[1] or any(len(u) != len(p) for u, p in zip(ids, (training, validation))):
            raise ValueError("训练与独立验证必须使用不重叠且无重复的题目")
        train_scores, held_scores = _score_rows(training), _score_rows(validation)
        threshold, optimal_range, passed = _recommend(train_scores, held_scores)
        active = decision.threshold
        thresholds = sorted({i / 100 for i in range(101)} | {threshold} | ({active} if active is not None else set()))
        distributions = [
            {"group": f"{name} · {title}", "count": len(vals), **{k: _quantile(vals, q) for k, q in (("min", 0), ("p25", 0.25), ("median", 0.5), ("p75", 0.75), ("max", 1))}}
            for name, scored in (("训练", train_scores), ("独立验证", held_scores)) for label, title in ((True, "相关证据"), (False, "不相关证据")) for vals in ([s for s, rel, _ in scored if rel == label],)
        ]
        report.update(
            available=True, recommended_threshold=threshold, optimal_range=optimal_range, distributions=distributions, scan=[_rates(train_scores, t) for t in thresholds],
            training_at_recommended=_rates(train_scores, threshold), validation_at_recommended=_rates(held_scores, threshold),
            training_at_active=_rates(train_scores, active) if active is not None else None, validation_at_active=_rates(held_scores, active) if active is not None else None,
            training_size=len(training), validation_size=len(validation), reviewer=artifact.get("reviewer"), scope_limit=artifact.get("scope_limit"), validation_passed=passed,
            formula="0.60 × Top1 + 0.25 × min(证据得分总和 / 3, 1) + 0.15 × (Top1 − Top2)",
            message="离线扫描完成；推荐仅由训练集选取，独立验证集只验证。未调用模型，也未发布阈值。" if passed else "离线扫描完成，但独立验证未通过；此建议不可发布。未修改当前阈值。",
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        report["message"] = f"校准分析不可用：{error}"
    return report

def trend_report(runs):
    groups = {}
    for run in sorted(runs, key=lambda r: r["id"]):
        metrics = run.get("metrics") or {}
        key = metrics.get("comparison_key")
        group = groups.setdefault(key or "unclassified", {"key": key or "unclassified", "rows": [], "complete_count": 0})
        previous = next((r for r in reversed(group["rows"]) if r["comparable"]), None)
        raw = {**{n: metrics.get(n) for n in TREND_METRICS}, "refusal_accuracy": metrics.get("strategies", {}).get("hybrid_rerank", {}).get("refusal_accuracy")}
        values = {n: v if _finite(v) and 0 <= v <= 1 else None for n, v in raw.items()}
        comparable = bool(key) and metrics.get("complete") is True
        deltas = {n: values[n] - previous["values"][n] if comparable and previous and values[n] is not None and previous["values"][n] is not None else None for n in TREND_METRICS}
        group["rows"].append({**run, "values": values, "deltas": deltas, "comparable": comparable, "previous_id": previous["id"] if comparable and previous else None})
        group["complete_count"] += comparable
    for group in groups.values():
        complete = [r for r in group["rows"] if r["comparable"]]
        latest = complete[-1] if complete else None
        group.update(latest=latest, declining=[k for k, d in latest["deltas"].items() if d is not None and d < -1e-9] if latest else [])
        group["rows"].reverse()
    return {"total_runs": len(runs), "groups": sorted(groups.values(), key=lambda g: g["rows"][0]["id"], reverse=True)}
