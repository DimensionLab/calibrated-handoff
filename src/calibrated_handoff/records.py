"""Run records (WP11, the part every later package needs from day one).

Every number in the paper has to trace to a run record, a commit and a
protocol hash. A record is a small JSON; fields and checkpoints go to
``out/`` and are referenced by SHA256. Failed runs keep their record
with ``status: failed``.

Records are written under ``out/icwm2027/``. The caller chooses whether
to collect them in a manifest and passes its path to ``append_manifest``.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import subprocess
import uuid
from pathlib import Path
from typing import Any

from .protocol import package_root, protocol_sha256

STATUSES = ("ok", "failed", "superseded")


def repo_root() -> Path:
    return package_root().parents[1]


def git_commit() -> str:
    """HEAD, with '+dirty' if the package has uncommitted changes: a
    record made from an unrecorded tree must say so."""
    root = package_root()
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
        return head + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def sha256_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_record(exp_id: str, reality: str, model: str | None, seed: int, config: dict, device: str) -> dict:
    return {
        "run_id": f"{exp_id}-{uuid.uuid4().hex[:12]}",
        "exp_id": exp_id,
        "commit": git_commit(),
        "protocol_sha256": protocol_sha256(),
        "config_sha256": sha256_json(config),
        "reality": reality,
        "model": model,
        "seed": int(seed),
        "device": device,
        "started_utc": utc_now(),
        "ended_utc": None,
        "gpu_hours": 0.0,
        "solver_steps": 0,
        "metrics": {},
        "artifacts": [],
        "status": "failed",  # until finish() says otherwise
    }


def finish(record: dict, status: str = "ok") -> dict:
    if status not in STATUSES:
        raise ValueError(f"status must be one of {STATUSES}")
    record["ended_utc"] = utc_now()
    record["status"] = status
    return record


def write_record(record: dict, out_dir: Path | None = None) -> Path:
    out_dir = out_dir or (repo_root() / "out" / "icwm2027" / record["exp_id"])
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{record['run_id']}.json"
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return path


def append_manifest(record: dict, manifest: Path) -> None:
    """Append-only: old lines are never edited; a superseded run gets a
    new line with status 'superseded'."""
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest, "a") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")
