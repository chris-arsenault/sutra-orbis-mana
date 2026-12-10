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


def verify_zip(zip_path: Path) -> None:
    """Verify the Lambda ZIP imports and answers /api/health and /api/discoveries in isolated Python."""
    import sys

    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(tmp)
        code = (
            f"import json, sys; sys.path.insert(0, {tmp!r}); "
            "from api.handler import lambda_handler; "
            "r1 = lambda_handler({'httpMethod': 'GET', 'path': '/api/health'}); "
            "assert r1['statusCode'] == 200, r1; "
            "r2 = lambda_handler({'httpMethod': 'GET', 'path': '/api/discoveries'}); "
            "assert r2['statusCode'] == 200 and json.loads(r2['body'])['counts']['dossiers'] > 0, r2; "
            "r3 = lambda_handler({'httpMethod': 'GET', 'path': '/api/archetypes'}); "
            "assert r3['statusCode'] == 200 and len(json.loads(r3['body'])['items']) > 0, r3; "
            "r4 = lambda_handler({'httpMethod': 'GET', 'path': '/api/traditions-map'}); "
            "assert r4['statusCode'] == 200 and len(json.loads(r4['body'])['traditions']) >= 10, r4"
        )
        subprocess.run([sys.executable, "-I", "-c", code], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "dist" / "sutra-reader-lambda.zip")
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args()
    out = build_zip(args.out)
    if not args.no_verify:
        verify_zip(out)
    print(f"Built and verified {out} ({out.stat().st_size / (1024 * 1024):.1f} MB)")


if __name__ == "__main__":
    main()
