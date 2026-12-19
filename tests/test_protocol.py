"""WP0 acceptance: the protocol has a stable hash and the configs the
code reads are the constants the protocol states."""

import hashlib
import re
import subprocess
import sys

from calibrated_handoff import protocol


def test_hash_is_printed_and_stable():
    """`python -m calibrated_handoff.protocol --hash` prints the SHA256 of
    PROTOCOL.md with CRLF folded to LF (expected: exact equality with an
    independent hashlib computation)."""
    out = subprocess.run([sys.executable, "-m", "calibrated_handoff.protocol", "--hash"], capture_output=True, text=True, check=True).stdout.strip()
    assert re.fullmatch(r"[0-9a-f]{64}", out)
    raw = protocol.protocol_path().read_bytes().replace(b"\r\n", b"\n")
    assert out == hashlib.sha256(raw).hexdigest() == protocol.protocol_sha256()


def test_hash_ignores_line_endings(tmp_path):
    """Exact: CRLF and LF copies of the protocol hash equal (contract)."""
    lf, crlf = tmp_path / "lf.md", tmp_path / "crlf.md"
    lf.write_bytes(b"a\nb\n")
    crlf.write_bytes(b"a\r\nb\r\n")
    assert protocol.sha256_text_file(lf) == protocol.sha256_text_file(crlf)


def test_configs_match_protocol():
    """Exact: configs/ equals the protocol constants block (contract)."""
    assert protocol.config_mismatches() == []


def test_decided_constants():
    """alpha = 0.1, 4 rounds, 3 seeds and 4 ensemble members are the
    plan's decided values (WP2, WP4, WP5; paper appendix B). The seed
    namespaces must be far enough apart that splits cannot overlap."""
    c = protocol.constants()
    assert c["crc"]["alpha"] == 0.1
    assert c["loop"]["rounds"] == 4 and len(c["loop"]["seeds"]) == 3
    assert c["loop"]["ensemble_members"] == 4
    bases = sorted(c["seed_namespaces"].values())
    assert all(b - a >= 100_000_000 for a, b in zip(bases, bases[1:]))
