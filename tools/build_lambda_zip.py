"""Package the Python reader Lambda ZIP (`dist/sutra-reader-lambda.zip`) for AWS Lambda x86_64."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNTIME_DEPS = ("duckdb==2.0.1", "numpy==2.5.5")
INCLUDED_DIRS = (
    (ROOT / "api", "api"),
    (ROOT / "src" / "sutra", "sutra"),
)
INCLUDED_FILES = (
    (ROOT / "docs" / "corpus" / "traditions.dataset.json", "docs/corpus/traditions.dataset.json"),
)


def build_zip(out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "pkg"
        stage.mkdir()
        subprocess.run(
            [
                "uv",
                "pip",
                "install",
                "--python-platform",
                "x86_64-manylinux_2_28",
                "--python-version",
                "3.12",
                "--only-binary",
                ":all:",
                "--target",
                str(stage),
                *RUNTIME_DEPS,
            ],
            check=True,
        )
        for src_dir, rel_dst in INCLUDED_DIRS:
            shutil.copytree(
                src_dir,
                stage / rel_dst,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "test_*.py"),
            )
        for src_file, rel_dst in INCLUDED_FILES:
            if src_file.is_file():
                dst = stage / rel_dst
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_file, dst)

        with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for path in sorted(stage.rglob("*")):
                if path.is_file():
                    zf.write(path, path.relative_to(stage).as_posix())
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "dist" / "sutra-reader-lambda.zip")
    args = parser.parse_args()
    out = build_zip(args.out)
    print(f"Built {out} ({out.stat().st_size / (1024 * 1024):.1f} MB)")


if __name__ == "__main__":
    main()
