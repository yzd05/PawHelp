import math

from app.topics.taxonomy import TOPIC_NAMES

def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x)) if x >= 0 else math.exp(x) / (1 + math.exp(x))

def labels_from_scores(scores: list[float], threshold: float) -> list[str]:
    if len(scores) != len(TOPIC_NAMES) or not 0 < threshold < 1 or any(not math.isfinite(s) or not 0 <= s <= 1 for s in scores):
        raise ValueError("invalid probability vector or threshold")
    return [label for label, score in zip(TOPIC_NAMES, scores) if score >= threshold and label != "其他"] or ["其他"]

def _prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    return {"precision": tp / (tp + fp) if tp + fp else 0, "recall": tp / (tp + fn) if tp + fn else 0, "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0}

def evaluate(expected: list[list[str]], predicted: list[list[str]]) -> dict:
    if not expected or len(expected) != len(predicted):
        raise ValueError("equal, nonempty expected and prediction arrays required")
    per_class, total_tp, total_fp, total_fn = [], 0, 0, 0
    for label in TOPIC_NAMES:
        tp = sum(label in e and label in p for e, p in zip(expected, predicted))
        fp = sum(label not in e and label in p for e, p in zip(expected, predicted))
        fn = sum(label in e and label not in p for e, p in zip(expected, predicted))
        per_class.append({"label": label, **_prf(tp, fp, fn), "support": tp + fn, "matrix": [[len(expected) - tp - fp - fn, fp], [fn, tp]]})
        total_tp, total_fp, total_fn = total_tp + tp, total_fp + fp, total_fn + fn
    wrong = sum(set(e) != set(p) for e, p in zip(expected, predicted))
    return {
        "size": len(expected), "per_class": per_class, "micro": _prf(total_tp, total_fp, total_fn),
        "macro": {k: sum(c[k] for c in per_class) / len(per_class) for k in ("precision", "recall", "f1")},
        "exact_match": (len(expected) - wrong) / len(expected),
        "errors": {"false_positive_labels": total_fp, "false_negative_labels": total_fn, "wrong_samples": wrong},
    }

def evaluate_sources(expected, predicted, sources):
    if len(sources) != len(expected) or len(predicted) != len(expected):
        raise ValueError("source/prediction/label arrays must align")
    return {s: evaluate([e for e, src in zip(expected, sources) if src == s], [p for p, src in zip(predicted, sources) if src == s]) for s in sorted(set(sources))}

def scan_threshold(expected: list[list[str]], scores: list[list[float]]) -> dict:
    trials = [
        {"threshold": t, "micro_f1": rep["micro"]["f1"], "macro_f1": rep["macro"]["f1"], "fp": rep["errors"]["false_positive_labels"], "fn": rep["errors"]["false_negative_labels"]}
        for n in range(30, 71, 5) for t in (n / 100,) for rep in (evaluate(expected, [labels_from_scores(row, t) for row in scores]),)
    ]
    chosen = max(trials, key=lambda row: (row["micro_f1"], -row["fp"], row["threshold"]))
    return {"selection_split": "validation_only", "tie_rule": "micro_f1, fewer_fp, higher_threshold", "chosen": chosen, "trials": trials}
