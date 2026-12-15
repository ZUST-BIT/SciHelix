"""Offline entry point. No experiment command here calls a hosted model."""

import argparse
import hashlib
import re
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PUBLIC_ASSETS = {
    "paper/scihelix-paper.pdf",
    "paper/scihelix-method.pdf",
    "paper/scihelix-method.png",
    "paper/accuracy-gains.png",
}
REPRO = ROOT / "reproduction"
DATA = ROOT / "evidence"
MANIFEST = REPRO / "SHA256SUMS"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def listed_files():
    for line in MANIFEST.read_text().splitlines():
        digest, name = line.split("  ", 1)
        path = ROOT / name
        if (
            not path.is_file()
            or path.resolve() != path
            or not path.is_relative_to(ROOT)
        ):
            raise ValueError(f"Missing file or invalid path {name}")
        if sha(path) != digest:
            raise ValueError(f"Changed since the reference release: {name}")
        yield path


def check():
    files = list(listed_files())
    data = subprocess.check_output(
        [sys.executable, "-IB", str(DATA / "recompute.py")], cwd=DATA
    )
    if (
        data.decode().splitlines()
        != (DATA / "expected-output.txt").read_text().splitlines()
    ):
        raise ValueError("Recomputed counts disagree with the release")
    print(
        f"Verified {len(files)} files. Recomputed paired results agree with the release."
    )
    print(data.decode().strip())


def model():
    import numpy as np
    import torch

    sys.path.insert(0, str(ROOT))
    import scihelix

    torch.set_num_threads(1)
    encoder = scihelix.load_encoder()
    with torch.inference_mode():
        roles = scihelix.vect([set(), {"scalar"}])
        vectors = encoder.embeddings(torch.zeros(2, 384), roles, roles.flip(0))
        assert [tuple(v.shape) for v in vectors] == [(2, 384), (2, 96), (2, 96)]
        assert all(v.isfinite().all() for v in vectors)
    plans = np.zeros((3, 38), dtype=np.float32)
    plans[:, 1] = [1, 2, 2]
    plans[1:, 17] = 1
    for name in ("append", "standalone", "joint"):
        adapter = scihelix.Router(ROOT / "scihelix" / "weights" / (name + ".json"))
        for status in ("unknown", "missing", "supplied"):
            decision = scihelix.route(adapter, plans, observed=status)
            assert decision.index in range(3)
            if status == "supplied":
                assert decision.index == 0
    print("Encoder and three frozen router checkpoints passed on synthetic inputs.")


def export():
    # Export a fresh source tree from the exact file list, independent of Git history.
    files = list(listed_files()) + [MANIFEST]
    dest = ROOT / ".build" / "SciHelix-public.zip"
    dest.parent.mkdir(exist_ok=True)
    secret = re.compile(
        rb"/U[s]ers/|[A-Z]:\\Users\\|-----BEGI[N] .{0,20}PRIVATE KEY|\bsk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{30,}"
    )
    for path in files:
        if path.relative_to(ROOT).parts[0] not in {
            "reproduce.py",
            "README.md",
            ".gitignore",
            "evidence",
            "reproduction",
            "scihelix",
        } and path.relative_to(ROOT).as_posix() not in PUBLIC_ASSETS:
            raise ValueError(path)
        if path.suffix.lower() in {".tex", ".sty", ".cls", ".bib", ".bbl", ".bst"}:
            raise ValueError(f"Manuscript source excluded from the release: {path.name}")
        if secret.search(path.read_bytes()):
            raise ValueError(f"Review local reference in {path.name}")
    with zipfile.ZipFile(
        dest, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as pack:
        for f in files:
            pack.write(f, f.relative_to(ROOT).as_posix())
    print(dest)


def main():
    if not __debug__:
        raise SystemExit("Checks require assertions. Run without -O.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action",
        nargs="?",
        default="check",
        choices=("check", "model", "native", "restore", "export"),
    )
    act = p.parse_args().action
    if act in {"check", "model", "export"}:
        return {"check": check, "model": model, "export": export}[act]()
    if (
        act in {"native", "restore"}
        and not (ROOT / "local/records.tar.zst").is_file()
    ):
        raise SystemExit(
            "This command requires the local research data. The public release supports check, model and export."
        )
    subprocess.run(
        [sys.executable, "-B", str(REPRO / "records.py"), act], cwd=ROOT, check=True
    )


if __name__ == "__main__":
    main()
