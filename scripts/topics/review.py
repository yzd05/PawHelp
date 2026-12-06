from datetime import UTC, datetime
from pathlib import Path
import random
from app.topics.data import corpus_report, digest, read_jsonl, write_json, write_jsonl
from app.topics.taxonomy import TAXONOMY_HASH, TOPIC_NAMES, validate_labels
from scripts._common import cli, read_json, require

def _load_pack_corpus(pack_path: Path, *, approved: bool) -> tuple[dict, list[dict]]:
    pack = read_json(pack_path)
    require((pack["approved"] is True and isinstance(pack["reviewer"], str) and pack["reviewer"].strip()) if approved else not pack["approved"], "human review pending; do not train" if approved else "expected pending review of current taxonomy")
    require(pack["taxonomy_hash"] == TAXONOMY_HASH, "taxonomy changed after review" if approved else "expected pending review of current taxonomy")
    rows = read_jsonl(Path(pack["real_path"])) + read_jsonl(Path(pack["synthetic_path"]))
    require(digest(rows) == pack["input_hash"], "candidate corpus changed after sample review")
    require(len({it["id"] for it in pack["items"]}) == len(pack["items"]), "duplicate review IDs")
    return pack, rows

def prepare(real: Path, synthetic: Path, output: Path) -> None:
    rows = read_jsonl(real) + read_jsonl(synthetic)
    require(len({r["id"] for r in rows}) == len(rows), "duplicate sample IDs")
    manifest, generated = read_json(synthetic.with_suffix(".manifest.json")), [r for r in rows if r["source"] == "synthetic"]
    require(len(generated) == manifest["per_topic"] * len(TOPIC_NAMES), "generation is not complete; cannot freeze a partial corpus for review")
    require(all(validate_labels(r["labels"]) == r["labels"] for r in rows), "labels must be valid and canonical before review")
    rng, selected = random.Random(42), {r["id"]: r for r in rows if r["source"] == "real_pool"}
    for lbl in TOPIC_NAMES:
        cands = [r for r in generated if lbl in r["labels"]]
        selected.update({r["id"]: r for r in rng.sample(cands, min(5, len(cands)))})
    pack = {"approved": False, "reviewer": None, "taxonomy_hash": TAXONOMY_HASH, "input_hash": digest(rows), "real_path": str(real), "synthetic_path": str(synthetic), "corpus_report": corpus_report(rows),
            "policy": "all real records + at least five generated positives per topic; no automatic human approval", "items": [{"id": r["id"], "source": r["source"], "text": r["text"], "proposed_labels": r["labels"], "accepted_labels": None, "note": ""} for r in selected.values()]}
    require(not output.exists(), "review packs are versioned; never overwrite annotations", FileExistsError)
    write_json(output, pack)
    output.with_suffix(".md").write_text("\n".join([
        "# 分类器预标抽审", "", f"候选 {len(rows)} 条；真实 {len(rows) - len(generated)}，模拟 {len(generated)}；抽审 {len(selected)} 条。",
        "其他整句兜底；只标明确诉求；修归保修维修，普通退换归退换货；商品回收归商品信息。", "这是预标候选，尚未获人工批准。错误请按样本ID指出；JSON中的accepted_labels填写审定标签。", "",
        "| ID | 来源 | 问题 | 预标标签 |", "|---|---|---|---|", *(f"|{r['id']}|{r['source']}|{r['text'].replace('|', '／')}|{'、'.join(r['proposed_labels'])}|" for r in pack["items"]),
    ]), encoding="utf-8")
    print({"review_samples": len(selected), "candidate_samples": len(rows), "review_pack": str(output)})

def confirm(pack_path: Path, corrections_path: Path, output: Path, *, reviewer: str, approval: str) -> None:
    require(reviewer.strip() and approval.strip(), "explicit reviewer and user approval quotation required")
    pack, rows = _load_pack_corpus(pack_path, approved=False)
    by_id, selected = {r["id"]: r for r in rows}, {it["id"]: it for it in pack["items"]}
    for it in selected.values():
        orig = by_id[it["id"]]
        require(it["text"] == orig["text"] and it["proposed_labels"] == orig["labels"], "review sample no longer matches original")
        it["accepted_labels"] = validate_labels(it["proposed_labels"])
    corrections, seen = read_json(corrections_path), set()
    for corr in corrections:
        sid = corr["id"]
        require(sid in by_id and sid not in seen, "unknown or duplicate correction ID")
        seen.add(sid)
        orig = by_id[sid]
        it = selected.setdefault(sid, {"id": sid, "source": orig["source"], "text": orig["text"], "proposed_labels": orig["labels"]})
        require(("add_labels" in corr) ^ ("labels" in corr), "correction must specify either labels or add_labels")
        it["accepted_labels"] = validate_labels([lbl for lbl in TOPIC_NAMES if lbl in (set(orig["labels"]) | set(validate_labels(corr["add_labels"])))]) if "add_labels" in corr else validate_labels(corr["labels"])
        it["note"] = corr["note"]
    pack.update(approved=True, reviewer=reviewer, review_method="codex_assisted_user_approved", approval_quote=approval, approved_at=datetime.now(UTC).isoformat(), original_pack_hash=digest(read_json(pack_path)), corrections_hash=digest(corrections), items=list(selected.values()))
    require(not output.exists(), "approved review packs are immutable", FileExistsError)
    write_json(output, pack)
    print({"approved_samples": len(selected), "corrections": len(seen), "pack": str(output)})

def apply(pack_path: Path, output: Path) -> None:
    pack, rows = _load_pack_corpus(pack_path, approved=True)
    decisions = {r["id"]: validate_labels(r["accepted_labels"]) for r in pack["items"]}
    require(set(decisions) <= {r["id"] for r in rows}, "unknown review ID")
    method, pack_hash = pack.get("review_method", "human_review"), digest(pack)
    reviewed_status = "assisted_review_user_approved" if method == "codex_assisted_user_approved" else "human_reviewed"
    for r in rows:
        r.update(labels=decisions.get(r["id"], r["labels"]), label_status=reviewed_status if r["id"] in decisions else "reviewed_sample_batch", reviewer=pack["reviewer"], review_pack_hash=pack_hash, review_method=method, approval_quote=pack.get("approval_quote"))
    require(not output.exists(), "approved corpora are frozen; use a new output", FileExistsError)
    write_jsonl(output, rows)
    print({"approved": len(rows), "reviewed_samples": len(decisions), "output": str(output)})

def main() -> None:
    p, a = cli(("action", {"choices": ["prepare", "confirm", "apply"]}), ("--real", {"type": Path, "default": Path("data/topic-classifier/pool-prelabels.jsonl")}), ("--synthetic", {"type": Path, "default": Path("data/topic-classifier/synthetic-v1.jsonl")}), ("--pack", {"type": Path, "default": Path("data/topic-classifier/sample-review.json")}), ("--output", {"type": Path}), ("--corrections", {"type": Path}), ("--reviewer",), ("--approval",))
    for bad, msg in ((a.action == "confirm" and not all((a.output, a.corrections, a.reviewer, a.approval)), "--output, --corrections, --reviewer and --approval required"), (a.action == "apply" and not a.output, "--output required")):
        if bad:
            p.error(msg)
    {"prepare": lambda: prepare(a.real, a.synthetic, a.pack), "confirm": lambda: confirm(a.pack, a.corrections, a.output, reviewer=a.reviewer, approval=a.approval), "apply": lambda: apply(a.pack, a.output)}[a.action]()
if __name__ == "__main__":
    main()
