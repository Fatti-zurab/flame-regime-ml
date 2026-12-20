"""
Package the whole experiment into a single distributable zip.

Includes everything a reader needs to understand and reproduce the work, and
excludes what they should not carry around: the virtualenv, caches, and git
internals.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "flame-regime-ml.zip"

EXCLUDE_DIRS = {".venv", "__pycache__", ".git", ".pytest_cache",
                ".ipynb_checkpoints", "node_modules"}
EXCLUDE_SUFFIX = {".pyc", ".pyo", ".zip"}


def keep(p: Path) -> bool:
    if any(part in EXCLUDE_DIRS for part in p.parts):
        return False
    if p.suffix in EXCLUDE_SUFFIX:
        return False
    return p.is_file()


def main():
    files = sorted(p for p in ROOT.rglob("*") if keep(p))
    if OUT.exists():
        OUT.unlink()
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in files:
            z.write(f, Path("flame-regime-ml") / f.relative_to(ROOT))
    mb = OUT.stat().st_size / 1e6
    print(f"wrote {OUT}  ({len(files)} files, {mb:.2f} MB)")
    by = {}
    for f in files:
        top = f.relative_to(ROOT).parts[0] if len(f.relative_to(ROOT).parts) > 1 else "(root)"
        by[top] = by.get(top, 0) + 1
    for k, v in sorted(by.items(), key=lambda kv: -kv[1]):
        print(f"  {k:<12s} {v:>3d} files")


if __name__ == "__main__":
    main()
