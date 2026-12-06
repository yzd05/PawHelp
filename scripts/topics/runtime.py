from collections import Counter
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
from app.topics.data import digest, exclusive_run, read_jsonl, write_json
from app.topics.metrics import evaluate, evaluate_sources, labels_from_scores, scan_threshold, sigmoid
from app.topics.taxonomy import ID2LABEL, LABEL2ID, TAXONOMY_HASH, TOPIC_NAMES
from scripts._common import ROOT, cli, read_json, require

BASE_MODEL, _PACKAGES = "hfl/chinese-roberta-wwm-ext", ("torch", "transformers", "accelerate")
def repo_relative_path(path: Path, root: Path = ROOT) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix() if not path.is_absolute() else resolved.name
def _pkg_versions() -> dict[str, str]:
    return {name: importlib.metadata.version(name) for name in _PACKAGES}
def _load_multilabel_model(source: str, **kwargs):
    from transformers import AutoModelForSequenceClassification
    return AutoModelForSequenceClassification.from_pretrained(source, num_labels=len(TOPIC_NAMES), problem_type="multi_label_classification", id2label=ID2LABEL, label2id=LABEL2ID, **kwargs)

def stage_base(output: Path) -> None:
    import torch
    from transformers import AutoTokenizer
    require(not (output.exists() and any(output.iterdir())), "base staging directory already populated; inspect rather than overwrite", FileExistsError)
    cache = str(ROOT / "data/topic-classifier/hf-cache")
    tokenizer, model = AutoTokenizer.from_pretrained(BASE_MODEL, cache_dir=cache), _load_multilabel_model(BASE_MODEL, cache_dir=cache)
    require(torch.cuda.is_available(), "authorized CUDA unavailable", RuntimeError)
    result = model.to("cuda")(**tokenizer(["买大了想退"], return_tensors="pt", truncation=True, max_length=128).to("cuda"), labels=torch.zeros((1, len(TOPIC_NAMES)), device="cuda", dtype=torch.float32))
    result.loss.backward()
    require(torch.isfinite(result.loss), "actual BERT multilabel loss nonfinite", RuntimeError)
    revision, witness = getattr(model.config, "_commit_hash", None), "OFFICIAL_BASE_MULTILABEL_FORWARD_BACKWARD_PASS"
    model.to("cpu").save_pretrained(str(output))
    tokenizer.save_pretrained(str(output))
    write_json(output / "base-source.json", {"source": BASE_MODEL, "revision": revision, "taxonomy_hash": TAXONOMY_HASH, "witness": witness, "shape": list(result.logits.shape), "loss": result.loss.item(), "fine_tuned": False})
    print(json.dumps({"base": BASE_MODEL, "revision": revision, "witness": witness, "fine_tuned": False}))

def preflight(output: Path) -> None:
    import torch
    spec, versions = read_json(ROOT / "config/topic-training.json"), _pkg_versions()
    require({k: v.split("+", 1)[0] for k, v in versions.items()} == {k: v.split("+", 1)[0] for k, v in spec["packages"].items()}, "compute spec differs from actual versions; review environment before training", RuntimeError)
    require(torch.cuda.is_available(), "authorized local CUDA GPU unavailable; do not silently switch training device", RuntimeError)
    torch.manual_seed(42)
    x = torch.randn(32, 32, device="cuda", requires_grad=True)
    loss = (x @ x).square().mean()
    loss.backward()
    require(torch.isfinite(loss) and torch.isfinite(x.grad).all(), "CUDA forward/backward witness failed", RuntimeError)
    report = {"witness": "CUDA_FORWARD_BACKWARD_PASS", "device": torch.cuda.get_device_name(), "loss": loss.item(), "versions": versions, "spec_hash": digest(spec)[:8], "timestamp": datetime.now(timezone.utc).isoformat()}
    write_json(output, report)
    print(json.dumps(report, ensure_ascii=False))

def train(dataset: Path, output: Path, *, epochs: int, batch: int) -> None:
    import torch
    from transformers import AutoTokenizer, EarlyStoppingCallback, Trainer, TrainingArguments
    require(torch.cuda.is_available(), "CUDA required for the authorized local training", RuntimeError)
    require(1 <= epochs <= 8 and 1 <= batch <= 8, "epochs 1..8 and microbatch 1..8 only")
    manifest, rows = read_json(dataset / "manifest.json"), {s: read_jsonl(dataset / f"{s}.jsonl") for s in ("train", "val")}
    require(manifest["taxonomy_hash"] == TAXONOMY_HASH and not any(x["texts"] or x["groups"] for x in manifest["overlaps"].values()), "dataset taxonomy/leakage gate failed")
    require(all(digest(rows[s]) == manifest["after_augmentation"][s]["sha256"] for s in rows), "frozen dataset changed after manifest generation")
    require(not (output.exists() and any(output.iterdir())), "never overwrite trained models; use a new output directory", FileExistsError)
    torch.manual_seed(42)
    base = ROOT / "data/topic-classifier/base"
    source = read_json(base / "base-source.json")
    require(source["source"] == BASE_MODEL and source["taxonomy_hash"] == TAXONOMY_HASH, "staged base does not match fixed technology/taxonomy")
    tokenizer, model = AutoTokenizer.from_pretrained(str(base), local_files_only=True), _load_multilabel_model(str(base), local_files_only=True)
    require(all(p.requires_grad for p in model.parameters()), "full parameter training requires every parameter trainable")
    encoded = {s: [{**tokenizer(r["text"], truncation=True, max_length=128, padding="max_length"), "labels": [float(lbl in r["labels"]) for lbl in TOPIC_NAMES]} for r in items] for s, items in rows.items()}
    def collate(items):
        return {k: torch.tensor([r[k] for r in items], dtype=torch.float32 if k == "labels" else torch.long) for k in items[0]}
    def metrics(pred):
        rep = evaluate([[lbl for lbl, bit in zip(TOPIC_NAMES, row) if bit] for row in pred.label_ids.tolist()], [labels_from_scores([sigmoid(v) for v in row], 0.5) for row in pred.predictions.tolist()])
        return {"micro_f1": rep["micro"]["f1"], "macro_f1": rep["macro"]["f1"]}
    with exclusive_run(output.with_suffix(".lock")):
        targs = TrainingArguments(output_dir=str(output / "checkpoints"), num_train_epochs=epochs, per_device_train_batch_size=batch, per_device_eval_batch_size=batch, gradient_accumulation_steps=8, gradient_checkpointing=True, fp16=True,
                                  learning_rate=2e-5, weight_decay=0.01, warmup_steps=20, max_grad_norm=1.0, eval_strategy="epoch", save_strategy="epoch", save_total_limit=2, load_best_model_at_end=True, metric_for_best_model="micro_f1", greater_is_better=True, logging_steps=20, dataloader_num_workers=0, report_to="none", seed=42)
        trainer = Trainer(model=model, args=targs, train_dataset=encoded["train"], eval_dataset=encoded["val"], processing_class=tokenizer, data_collator=collate, compute_metrics=metrics, callbacks=[EarlyStoppingCallback(early_stopping_patience=2)])
        trainer.train()
        scores, val_labels = [[sigmoid(v) for v in row] for row in trainer.predict(encoded["val"]).predictions.tolist()], [r["labels"] for r in rows["val"]]
        scan = scan_threshold(val_labels, scores)
        trainer.save_model(str(output))
        tokenizer.save_pretrained(str(output))
        meta = {"base_model": BASE_MODEL, "base_revision": source["revision"], "taxonomy_hash": TAXONOMY_HASH, "model_version": digest({"dataset": manifest, "best": trainer.state.best_model_checkpoint, "run": datetime.now(timezone.utc).isoformat()})[:20],
                "labels": list(TOPIC_NAMES), "threshold": scan["chosen"]["threshold"], "max_length": 128, "selection": "best validation micro-F1 checkpoint; validation-only threshold scan", "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                "dataset": repo_relative_path(dataset), "manifest_hash": digest(manifest), "dataset_hashes": {s: item["sha256"] for s, item in manifest["after_augmentation"].items()}, "policy": "specific labels over threshold, exclusive other fallback; no argmax invented topic", "versions": _pkg_versions()}
        for name, data in (("threshold.json", meta), ("threshold-scan.json", {**scan, "validation_scores": scores, "validation_labels": val_labels}), ("training-history.json", {"history": trainer.state.log_history, "best_checkpoint": trainer.state.best_model_checkpoint, "best_metric": trainer.state.best_metric})):
            write_json(output / name, data)
        print(json.dumps({"model_version": meta["model_version"], "threshold": meta["threshold"]}, ensure_ascii=False))

def evaluate_model(model_dir: Path, dataset: Path, output: Path) -> None:
    from app.topics.model import TopicModel
    model = TopicModel(model_dir)
    meta, manifest, rows = model.metadata, read_json(dataset / "manifest.json"), read_jsonl(dataset / "test.jsonl")
    require(digest(manifest) == meta["manifest_hash"] and digest(rows) == meta["dataset_hashes"]["test"], "held-out test data no longer matches trained model lineage")
    predicted = [it for i in range(0, len(rows), 16) for it in model.classify([r["text"] for r in rows[i:i + 16]])]
    expected_all, pred_all = [r["labels"] for r in rows], [r["labels"] for r in predicted]
    report = evaluate(expected_all, pred_all)
    errors = [{"id": r["id"], "text": r["text"], "expected": r["labels"], "predicted": res["labels"], "missed": sorted(set(r["labels"]) - set(res["labels"])), "extra": sorted(set(res["labels"]) - set(r["labels"])), "scores": res["scores"], "review_status": "pending", "source": r["source"]} for r, res in zip(rows, predicted) if set(r["labels"]) != set(res["labels"])]
    report.update(model_version=meta["model_version"], threshold=meta["threshold"], taxonomy_hash=TAXONOMY_HASH, test_sha256=digest(rows), source_counts=dict(Counter(r["source"] for r in rows)), by_source=evaluate_sources(expected_all, pred_all, [r["source"] for r in rows]), interpretation="fixed held-out dataset scores; synthetic scores are not production-real accuracy")
    lines = ["# 多标签主题分类测试报告", f"模型：{meta['model_version']}；测试：{len(rows)}条；阈值：{meta['threshold']}", "", "| 类目 | P | R | F1 | support | TN/FP/FN/TP |", "|---|---:|---:|---:|---:|---|",
             *(f"|{it['label']}|{it['precision']:.4f}|{it['recall']:.4f}|{it['f1']:.4f}|{it['support']}|{it['matrix'][0][0]}/{it['matrix'][0][1]}/{it['matrix'][1][0]}/{it['matrix'][1][1]}|" for it in report["per_class"]),
             "", f"micro-F1={report['micro']['f1']:.4f}，macro-F1={report['macro']['f1']:.4f}", "", "| 来源 | 条数 | micro-F1 | macro-F1 |", "|---|---:|---:|---:|",
             *(f"|{src}|{it['size']}|{it['micro']['f1']:.4f}|{it['macro']['f1']:.4f}|" for src, it in report["by_source"].items()),
             "小样本成绩不代表生产准确率；缺失类目的macro-F1记0，不据极小真实子集宣称真实泛化。错例待复核。"]
    with exclusive_run(output.with_suffix(".lock")):
        output.mkdir(parents=True, exist_ok=True)
        for name, data in (("eval-report.json", report), ("error-samples.json", errors)):
            write_json(output / name, data)
        (output / "eval-report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"micro": report["micro"], "macro": report["macro"], "errors": len(errors)}, ensure_ascii=False))

def main() -> None:
    p, a = cli(("action", {"choices": ["preflight", "stage-base", "train", "evaluate"]}), ("--dataset", {"type": Path}), ("--model", {"type": Path}), ("--output", {"type": Path, "required": True}), ("--epochs", {"type": int, "default": 8}), ("--batch", {"type": int, "default": 2}))
    for bad, msg in ((a.action == "train" and not a.dataset, "--dataset required"), (a.action == "evaluate" and (not a.dataset or not a.model), "--dataset and --model required")):
        if bad:
            p.error(msg)
    {"preflight": lambda: preflight(a.output), "stage-base": lambda: stage_base(a.output), "train": lambda: train(a.dataset, a.output, epochs=a.epochs, batch=a.batch), "evaluate": lambda: evaluate_model(a.model, a.dataset, a.output)}[a.action]()
if __name__ == "__main__":
    main()
