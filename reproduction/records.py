"""Expand the private SciHelix evidence under this checkout and check every member."""

import gzip
import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import zstandard

BASE = Path(__file__).resolve().parents[1]
LOCAL = BASE / "local"


def unpack(dest, selective=False):
    if dest.exists():
        raise FileExistsError(dest)
    dest.mkdir(mode=0o700)
    allow = set()
    if selective:
        with gzip.open(LOCAL / "inputs.txt.gz", "rt") as src:
            allow = set(src.read().splitlines())
    count = size = kept = 0
    with (
        gzip.open(LOCAL / "records.sha256.gz", "rt") as manifest,
        (LOCAL / "records.tar.zst").open("rb") as raw,
    ):
        with zstandard.ZstdDecompressor().stream_reader(raw) as stream:
            with tarfile.open(
                mode="r|", fileobj=stream, bufsize=1 << 20, stream=True
            ) as table:
                for obj in table:
                    digest, key = manifest.readline().rstrip("\n").split("  ", 1)
                    if (
                        not obj.isfile()
                        or key != obj.name
                        or Path(key).is_absolute()
                        or ".." in Path(key).parts
                        or "\\" in key
                        or not key
                    ):
                        raise ValueError(obj.name)
                    take = (
                        not selective
                        or key in allow
                        or key.startswith(
                            (
                                "reports/routing-followup-20261215/main-tasks.csv",
                                "output/paper/scihelix_experiment_audits/",
                                "reports/route-evidence-",
                                "reports/figure4-audit-",
                                "reports/p1-compatibility-training-",
                                "reports/scihelix-final-",
                                "reports/scihelix-table10-",
                                "reports/paper_unified_20261122/development/scihelix_three_ablation_",
                                "reports/paper_unified_20261122/PAPER_LIVE_RESULTS",
                                "home/Desktop/dataset/MedCalc-Bench-Verified/",
                            )
                        )
                    )
                    body = table.extractfile(obj)
                    sha = hashlib.sha256()
                    if take:
                        target = dest / key
                        target.parent.mkdir(parents=True, exist_ok=True)
                        output = target.open("xb")
                    try:
                        for buf in iter(lambda: body.read(1 << 20), b""):
                            sha.update(buf)
                            if take:
                                output.write(buf)
                    finally:
                        if take:
                            output.close()
                    if sha.hexdigest() != digest:
                        raise ValueError(key)
                    count += 1
                    size += obj.size
                    kept += take
                    if count % 100000 == 0:
                        print("Verified", count, flush=True)
            while stream.read(1 << 20):
                pass
        if manifest.readline():
            raise ValueError("incomplete archive")
    print(
        f"Verified {count:,} original files ({size:,} bytes), restored {kept:,}.",
        flush=True,
    )
    shutil.copytree(LOCAL / "source", dest, dirs_exist_ok=True)
    if not selective:
        # The project already stores a byte-identical BGE snapshot. Reuse those
        # weights inside this restore without consulting the user's model cache.
        bge = dest / "reports/role-routing-controlled-20261215/pinned/bge"
        snapshot = (
            dest
            / "home/.cache/huggingface/hub/models--BAAI--bge-small-en-v1.5/snapshots/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
        )
        for item in bge.iterdir():
            if item.is_file():
                os.link(item, snapshot / item.name)
        print(
            f"Full experiment tree ready under {dest}. Use this directory as the working directory and its home/ directory as HOME."
        )


def run(work):
    env = os.environ.copy()
    temp = work / "tmp"
    temp.mkdir(exist_ok=True)
    env.update(
        HOME=str(work / "home"),
        TMPDIR=str(temp),
        XDG_CACHE_HOME=str(temp / "cache"),
        PYTHONPATH=str(LOCAL / "python"),
        MPLCONFIGDIR=str(temp / "matplotlib"),
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HOME=str(work / "home/.cache/huggingface"),
    )
    for item in ["main", "scale", "control", "tables", "models", "evidence"]:
        subprocess.run(
            [sys.executable, "-B", str(BASE / "reproduction/native.py"), item],
            cwd=work,
            check=True,
            env=env,
        )


if __name__ == "__main__":
    if sys.version_info < (3, 13):
        raise SystemExit("Use Python 3.13+ for the streaming tar reader.")
    if not __debug__:
        raise SystemExit("Assertions are required.")
    os.umask(0o077)
    if sys.argv[1:] == ["restore"]:
        unpack(LOCAL / "restored")
    elif sys.argv[1:] == ["native"]:
        with tempfile.TemporaryDirectory(dir=LOCAL, prefix="verify-") as d:
            working = Path(d) / "fresh"
            unpack(working, True)
            run(working)
    else:
        raise SystemExit("Use native or restore")
