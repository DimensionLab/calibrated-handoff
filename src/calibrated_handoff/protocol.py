"""The frozen protocol and its hash (WP0).

The frozen protocol fixes splits, alpha, epsilon, H,
seeds, metrics, baselines and the stop rules. Its SHA256 goes into every
run record, so a number can be traced to the protocol it was measured
under.

    python -m calibrated_handoff.protocol --hash

The hash is taken over the file's bytes with CRLF folded to LF: the
checkout's line ending setting must not change the protocol's identity.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
from pathlib import Path

import yaml

PROTOCOL_RELPATH = Path("docs/research/icwm2027/PROTOCOL.md")
_BLOCK = re.compile(r"```yaml protocol-constants\n(.*?)\n```", re.S)


def package_root() -> Path:
    """The project directory containing the package source and configs."""
    return Path(__file__).resolve().parents[2]


def protocol_path() -> Path:
    """The protocol file: $CALIBRATED_HANDOFF_PROTOCOL, or the source checkout's copy,
    or a copy beside the package."""
    env = os.environ.get("CALIBRATED_HANDOFF_PROTOCOL")
    if env:
        return Path(env)
    for base in (package_root(), package_root().parents[1]):
        for rel in (PROTOCOL_RELPATH, Path("PROTOCOL.md")):
            if (base / rel).is_file():
                return base / rel
    raise FileNotFoundError(f"{PROTOCOL_RELPATH} not found; set CALIBRATED_HANDOFF_PROTOCOL")


def sha256_text_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def protocol_sha256() -> str:
    return sha256_text_file(protocol_path())


def constants() -> dict:
    """The machine-readable block of the protocol."""
    text = protocol_path().read_text(encoding="utf-8").replace("\r\n", "\n")
    m = _BLOCK.search(text)
    if not m:
        raise ValueError("PROTOCOL.md has no ```yaml protocol-constants block")
    return yaml.safe_load(m.group(1))


def config_mismatches() -> list[str]:
    """Where configs/ disagrees with the protocol. Empty means the YAML
    files the code reads are the constants the protocol states."""
    c = constants()
    cfg = package_root() / "configs"
    out = []
    for name, want in c["realities"].items():
        got = yaml.safe_load((cfg / "realities" / f"{name}.yaml").read_text())
        if got != want:
            keys = sorted(k for k in set(got) | set(want) if got.get(k) != want.get(k))
            out.append(f"configs/realities/{name}.yaml differs from the protocol in {keys}")
    got = yaml.safe_load((cfg / "crc.yaml").read_text())
    if got != c["crc"]:
        keys = sorted(k for k in set(got) | set(c["crc"]) if got.get(k) != c["crc"].get(k))
        out.append(f"configs/crc.yaml differs from the protocol in {keys}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--hash", action="store_true", help="print the protocol SHA256")
    ap.add_argument("--status", action="store_true", help="print the protocol status line")
    ap.add_argument("--check", action="store_true", help="fail if configs/ disagrees with the protocol")
    a = ap.parse_args(argv)
    if a.check:
        bad = config_mismatches()
        for b in bad:
            print(b)
        if bad:
            return 1
    if a.status:
        print(constants()["status"])
    if a.hash or not (a.check or a.status):
        print(protocol_sha256())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
