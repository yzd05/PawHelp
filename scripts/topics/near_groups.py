from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from app.topics.data import digest, read_jsonl, text_key, write_json, write_jsonl
from scripts._common import cli, require

class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent, self._keys = list(range(n)), {}
    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i
    def union(self, a: int, b: int) -> None:
        self.parent[self.find(b)] = self.find(a)
    def link(self, key, i: int) -> None:
        self.union(self._keys.setdefault(key, i), i)
    def components(self) -> list[list[int]]:
        g: dict[int, list[int]] = defaultdict(list)
        for i in range(len(self.parent)):
            g[self.find(i)].append(i)
        return list(g.values())

def near_key(text: str) -> str:
    return text_key(text).replace("优惠卷", "优惠券").replace("优会券", "优惠券")

def group_near_duplicates(rows: list[dict], threshold: float = 0.85):
    require(0.8 <= threshold <= 1, "near-duplicate threshold must be .8..1")
    uf, keys, index, pairs = UnionFind(len(rows)), [near_key(r["text"]) for r in rows], defaultdict(list), set()
    for i, key in enumerate(keys):
        grams = {key[j:j + 3] for j in range(max(0, len(key) - 2))}
        for prev in {p for g in grams for p in index[g]}:
            a, b = keys[prev], key
            if min(len(a), len(b)) >= 6 and 2 * min(len(a), len(b)) / (len(a) + len(b)) >= threshold:
                m = SequenceMatcher(None, a, b, autojunk=False)
                if m.quick_ratio() >= threshold and (score := m.ratio()) >= threshold:
                    uf.union(prev, i)
                    pairs.add((prev, i, score))
        for g in grams:
            index[g].append(i)
    for i, row in enumerate(rows):
        uf.link(("source", row["group_id"]), i)
        uf.link(("exact", text_key(row["text"])), i)
    components, output = uf.components(), [dict(row) for row in rows]
    for members in components:
        group = "near-" + digest(sorted(rows[i]["id"] for i in members))[:20]
        for i in members:
            output[i]["near_duplicate_group_id"] = group
    return output, {"policy": "shared character trigram, min length 6, SequenceMatcher >= threshold; group only, no label merge", "threshold": threshold,
                    "input_sha256": digest(rows), "output_sha256": digest(output), "groups": len(components),
                    "linked_pairs": [{"a": rows[a]["id"], "b": rows[b]["id"], "similarity": round(s, 4)} for a, b, s in sorted(pairs)],
                    "limitations": "lexical grouping is conservative; unrecognised semantic paraphrases may remain"}

def main() -> None:
    _, a = cli(("--input", {"type": Path, "required": True}), ("--output", {"type": Path, "required": True}))
    require(not a.output.exists() and not a.output.with_suffix(".groups.json").exists(), "grouped corpora are versioned; never overwrite", FileExistsError)
    output, report = group_near_duplicates(read_jsonl(a.input))
    write_jsonl(a.output, output)
    write_json(a.output.with_suffix(".groups.json"), report)
    print({"samples": len(output), "groups": report["groups"], "near_pairs": len(report["linked_pairs"])})
if __name__ == "__main__":
    main()
