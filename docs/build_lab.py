#!/usr/bin/env python3
"""Rebuild and check the two local inputs for the offline math lessons."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT / "docs" / "lab"
ENGINE = LAB / "engine.wasm"
CHECKPOINT = LAB / "digits.llmk"
MANIFEST = LAB / "sha256.json"


def fingerprint() -> dict[str, str]:
    return {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (ROOT / "llm.k", ROOT / "lab.k", ENGINE, CHECKPOINT)
    }


def verify() -> None:
    if json.loads(MANIFEST.read_text()) != fingerprint():
        raise ValueError("Stale lab artifacts. Run python3 docs/build_lab.py and check native parity.")
    data = CHECKPOINT.read_bytes()
    if struct.unpack("<4sI6q", data[:56]) != (b"LLMK", 1, 10, 14, 2, 4, 32, 26240):
        raise ValueError("Unexpected four-digit model configuration")
    if len(data) != 56 + 4 * 26240:
        raise ValueError("Invalid four-digit checkpoint length")


def build(retrain: bool) -> None:
    sdk = Path(os.environ["WASI_SDK_PATH"])
    compiler = os.getenv("K", "k")
    LAB.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        temp = Path(folder)
        raw = temp / "engine.wasm"
        subprocess.run([compiler, "build", "--target", "wasm32-wasip1", "-O3", "lab.k", "-o", raw],
                       cwd=ROOT, check=True)
        subprocess.run([sdk / "bin/llvm-strip", "-o", ENGINE, raw], check=True)
        ENGINE.chmod(0o644)
        if retrain:
            cli = temp / "llmk"
            subprocess.run([compiler, "build", "-O3", "--lto", "--cpu=native", "-o", cli, "main.k"],
                           cwd=ROOT, check=True)
            subprocess.run([cli, "demo-digits", "--digits", "4", "--steps", "400",
                            "--channels", "32", "--batch", "16", "--lr", "0.008",
                            "--save", temp / "digits.bin"], cwd=ROOT, check=True)
            shutil.copyfile(temp / "digits.bin", CHECKPOINT)
    MANIFEST.write_text(json.dumps(fingerprint(), indent=2) + "\n")
    verify()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrain", action="store_true", help="Also regenerate the 400-step example")
    build(parser.parse_args().retrain)
