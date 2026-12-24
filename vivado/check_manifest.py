"""Confirm that a build's MANIFEST.sha256 matches the source files in this checkout.

usage: python vivado/check_manifest.py [vivado/out_po16_gov/MANIFEST.sha256 ...]

Git may change line endings on checkout, so each text file is also checked with LF and CRLF endings.
"""
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def variants(data):
    yield data
    lf = data.replace(b"\r\n", b"\n")
    yield lf
    yield lf.replace(b"\n", b"\r\n")


def check(manifest):
    bad = 0
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        name = name.lstrip("*")
        if name.startswith("/"):  # older builds recorded absolute paths: keep the part inside the repository
            name = next((name[name.index(f"/{d}/") + 1:] for d in ("build", "rtl", "constraints") if f"/{d}/" in name), name)
        path = ROOT / name
        ok = path.is_file() and any(hashlib.sha256(v).hexdigest() == digest for v in variants(path.read_bytes()))
        bad += not ok
        print(f"{'OK  ' if ok else 'DIFF'} {name}")
    return bad


def main():
    paths = [Path(p) for p in sys.argv[1:]] or [ROOT / "vivado" / "out_po16_gov" / "MANIFEST.sha256"]
    bad = 0
    for p in paths:
        print(f"== {p.as_posix()}")
        bad += check(p)
    print("PASS: sources match the build" if not bad else f"FAIL: {bad} files differ from the build")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
