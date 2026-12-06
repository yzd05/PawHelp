from contextlib import contextmanager
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import time
import unicodedata

from app.topics.taxonomy import TAXONOMY_HASH, TOPIC_NAMES, validate_labels

_STALE_CORRUPT_LOCK_SECONDS = 5.0
_REDACT_RULES = (
    (re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}"), "<邮箱>"), (re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)"), "<证件>"),
    (re.compile(r"(?<!\d)(?:\+?86[- ]?)?1[3-9]\d{9}(?!\d)"), "<电话>"), (re.compile(r"(?:微信|微信号|QQ|qq)\s*[:：]?\s*[A-Za-z0-9_-]{5,}"), "<联系方式>"),
    (re.compile(r"((?:订单(?:号)?|单号|运单号|快递单号)\s*[:：#]?\s*)[A-Za-z0-9-]{4,}"), r"\1<编号>"), (re.compile(r"(?<!\d)\d{4,20}\s*(?:号)?订单"), "<编号>订单"),
    (re.compile(r"(?<!\d)\d{12,}(?!\d)"), "<长编号>"), (re.compile(r"(?:收件人|收货人|联系人|姓名)\s*[:：]\s*[^\s，,。；;]{1,30}"), "<姓名>"),
    (re.compile(r"(?:收货地址|收件地址|地址)\s*[:：]\s*[^\n。；;]{1,150}"), "<地址>"), (re.compile(r"\s+"), " "),
)

def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]

def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text, encoding="utf-8")
    os.replace(temp, path)

def write_json(path: Path, value: object) -> None:
    _atomic_write(path, json.dumps(value, ensure_ascii=False, indent=2))

def write_jsonl(path: Path, rows: list[dict]) -> None:
    _atomic_write(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))

def pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        if not (handle := k32.OpenProcess(0x1000, False, int(pid))):
            return ctypes.get_last_error() == 5
        try:
            code = ctypes.c_ulong()
            return bool(k32.GetExitCodeProcess(handle, ctypes.byref(code)) and code.value == 259)
        finally:
            k32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True

def _lock_is_stale(path: Path) -> bool:
    try:
        stat, raw = path.stat(), path.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return True
    except OSError:
        return False
    try:
        return not pid_is_alive(int(raw))
    except ValueError:
        return (time.time() - stat.st_mtime) >= _STALE_CORRUPT_LOCK_SECONDS

@contextmanager
def exclusive_run(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    try:
        fd = os.open(path, flags)
    except FileExistsError:
        if not _lock_is_stale(path):
            raise
        path.unlink(missing_ok=True)
        fd = os.open(path, flags)
    try:
        os.write(fd, str(os.getpid()).encode())
        yield
    finally:
        os.close(fd)
        path.unlink(missing_ok=True)

def redact(text: str) -> str:
    cleaned = unicodedata.normalize("NFKC", text).strip()
    for pattern, repl in _REDACT_RULES:
        cleaned = pattern.sub(repl, cleaned)
    return cleaned

def text_key(text: str) -> str:
    return "".join(c for c in redact(text).lower() if not c.isspace() and not unicodedata.category(c).startswith("P"))

class PaidBudget:
    def __init__(self, path: Path, limit: int = 100):
        if not 1 <= limit <= 100:
            raise ValueError("first-round authorized budget is at most 100 requests")
        self.path, self.limit = path, limit

    def reserve(self, purpose: str, payload: object) -> str:
        with exclusive_run(self.path.with_suffix(".lock")):
            state = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {"limit": self.limit, "calls": []}
            if state["limit"] != self.limit:
                raise ValueError("cannot reset/raise an existing authorized budget")
            if len(state["calls"]) >= self.limit:
                raise RuntimeError("paid request budget exhausted; ask user before continuing")
            call_id = str(len(state["calls"]) + 1)
            state["calls"].append({"id": call_id, "purpose": purpose, "input_hash": digest(payload), "started_at": datetime.now(timezone.utc).isoformat(), "status": "reserved"})
            write_json(self.path, state)
            return call_id

    def finish(self, call_id: str, *, status: str, usage: dict | None) -> None:
        with exclusive_run(self.path.with_suffix(".lock")):
            state = json.loads(self.path.read_text(encoding="utf-8"))
            next(r for r in state["calls"] if r["id"] == call_id).update(status=status, usage=usage, finished_at=datetime.now(timezone.utc).isoformat())
            write_json(self.path, state)

def corpus_report(rows: list[dict]) -> dict:
    counts, invalid = {label: 0 for label in TOPIC_NAMES}, []
    for i, row in enumerate(rows):
        try:
            for label in validate_labels(row.get("labels")):
                counts[label] += 1
        except ValueError as exc:
            invalid.append({"index": i, "reason": str(exc)})
    return {"size": len(rows), "label_counts": counts, "invalid": invalid, "taxonomy_hash": TAXONOMY_HASH, "sha256": digest(rows)}
