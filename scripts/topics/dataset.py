from collections import Counter
from pathlib import Path
import random
from app.topics.data import corpus_report, digest, exclusive_run, read_jsonl, redact, text_key, write_json, write_jsonl
from app.topics.taxonomy import TAXONOMY_HASH, TOPIC_NAMES, validate_labels
from scripts._common import cli, require
from scripts.topics.near_groups import UnionFind

def split_groups(rows: list[dict], seed: int = 42) -> dict[str, list[dict]]:
    require(rows, "empty corpus")
    uf, labels_by_text, cleaned = UnionFind(len(rows)), {}, []
    for i, row in enumerate(rows):
        require(row.get("group_id") and row.get("id") and row.get("source"), "every sample needs id, source and a known group_id")
        labels, text = validate_labels(row.get("labels")), redact(row["text"])
        require(key := text_key(text), "blank text")
        require(key not in labels_by_text or labels_by_text[key] == labels, "conflicting labels for the same cleaned text; review before splitting")
        labels_by_text[key] = labels
        for tag, val in (("g", row["group_id"]), ("t", key), ("n", row.get("near_duplicate_group_id"))):
            if val:
                uf.link((tag, val), i)
        cleaned.append({**row, "text": text, "labels": labels})
    require(len({r["id"] for r in cleaned}) == len(cleaned), "duplicate sample ids")
    groups = [[cleaned[i] for i in members] for members in uf.components()]
    for group in groups:
        comp = "group-" + digest(sorted(r["id"] for r in group))[:20]
        for row in group:
            row["split_group_id"] = comp
    freq = Counter(lbl for g in groups for lbl in {x for r in g for x in r["labels"]})
    require(all(freq[lbl] >= 10 for lbl in TOPIC_NAMES), "each topic needs at least 10 independent groups before 80/10/10 splitting")
    random.Random(seed).shuffle(groups)
    groups.sort(key=lambda g: min(freq[lbl] for r in g for lbl in r["labels"]))
    ratios = {"train": 0.8, "val": 0.1, "test": 0.1}
    result, counts, total = {s: [] for s in ratios}, {s: Counter() for s in ratios}, Counter(lbl for r in cleaned for lbl in r["labels"])
    for group in groups:
        labels = Counter(lbl for r in group for lbl in r["labels"])
        split = max(ratios, key=lambda s: sum((total[lbl] * ratios[s] - counts[s][lbl]) / total[lbl] for lbl in labels) / len(labels) + 0.2 * (len(cleaned) * ratios[s] - len(result[s])) / len(cleaned))
        result[split].extend(group)
        counts[split].update(labels)
    require(all(counts[s][lbl] for s in ratios for lbl in TOPIC_NAMES), "whole-group balancing could not cover all topics in all splits; add independent data")
    return result

def augment_train(rows: list[dict], forbidden: set[str]) -> list[dict]:
    output, seen = list(rows), forbidden | {text_key(r["text"]) for r in rows}
    for row in rows:
        t = row["text"]
        cands = [t.replace(a, b) for a, b in (("如何", "怎么"), ("什么时候", "啥时候"), ("可以吗", "行不行")) if a in t] + ["请问一下，" + t, "我想咨询一下：" + t]
        if cand := next((c for c in cands if text_key(c) not in seen), None):
            seen.add(text_key(cand))
            output.append({**row, "id": row["id"] + "-aug", "parent_id": row["id"], "text": cand, "augmentation": "local_wording_v1"})
    return output

def build(input_path: Path, output: Path, *, seed: int = 42) -> None:
    rows = read_jsonl(input_path)
    for r in rows:
        require(r.get("source") != "legacy_unknown", "unknown legacy parentage cannot certify grouped holdouts; resolve provenance first")
        require(r.get("label_status") in {"human_reviewed", "assisted_review_user_approved", "reviewed_sample_batch"}, "review gate pending: record reviewer and sample-batch approval before training")
        require(r.get("reviewer"), "missing reviewer provenance")
    splits = split_groups(rows, seed)
    final = {**splits, "train": augment_train(splits["train"], {text_key(r["text"]) for s in ("val", "test") for r in splits[s]})}
    overlaps = {f"{a}-{b}": {"texts": len({text_key(r["text"]) for r in final[a]} & {text_key(r["text"]) for r in final[b]}), "groups": len({r["split_group_id"] for r in final[a]} & {r["split_group_id"] for r in final[b]})} for a, b in (("train", "val"), ("train", "test"), ("val", "test"))}
    require(not any(v["texts"] or v["groups"] for v in overlaps.values()), "cross-split leakage")
    report = {"input_sha256": digest(rows), "taxonomy_hash": TAXONOMY_HASH, "seed": seed, "target_ratios": [80, 10, 10], "before_augmentation": {k: corpus_report(v) for k, v in splits.items()}, "after_augmentation": {k: corpus_report(v) for k, v in final.items()}, "augmentation": "one local wording variant per training parent only", "overlaps": overlaps, "near_grouping": {"covered_samples": sum(bool(r.get("near_duplicate_group_id")) for r in rows), "note": "conservative lexical near-groups included in split components, not exhaustive semantic deduplication"}}
    with exclusive_run(output.with_suffix(".lock")):
        require(not (output.exists() and any(output.iterdir())), "datasets are frozen; use a new output directory", FileExistsError)
        for split, values in final.items():
            write_jsonl(output / f"{split}.jsonl", values)
        write_json(output / "manifest.json", report)
    print({"sizes": {k: len(v) for k, v in final.items()}, "manifest": str(output / "manifest.json")})

def main() -> None:
    _, a = cli(("--input", {"type": Path, "required": True}), ("--output", {"type": Path, "required": True}), ("--seed", {"type": int, "default": 42}))
    build(a.input, a.output, seed=a.seed)
if __name__ == "__main__":
    main()
