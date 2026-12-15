"""Build only the active LaTeX dependency tree, then check the published rendering."""

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
PAPER = BASE / "paper"
LOCAL = BASE / "local"
BUILD = BASE / ".build"
JOB = "scihelix-paper"


def inputs():
    files = {
        "references.bib",
        "algorithm.sty",
        "algorithmic.sty",
        "fancyhdr.sty",
        "icml2027.bst",
        "icml2027.sty",
    }

    def read(x):
        if x in files:
            return
        files.add(x)
        text = (PAPER / x).read_text()
        for v in re.findall(r"\\input\{([\w.-]+)\}", text):
            read(v + ".tex")
        for v in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", text):
            files.add(Path(v).name)

    read(JOB + ".tex")
    assert len(files) == 24 and sum(x.endswith(".pdf") for x in files) == 9
    return sorted(files)


def environment(d):
    env = os.environ.copy()
    rt = LOCAL / "texlive"
    tex = (
        rt
        / "basictex-expanded/BasicTeX-2026-Start.pkg/Payload/usr/local/texlive/2026basic"
    )
    env.update(
        TMPDIR=str(d),
        MPLCONFIGDIR=str(d / "mpl"),
        TEXMFVAR=str(d / "texmf-var"),
        TEXMFCONFIG=str(d / "texmf-config"),
        PYTHONDONTWRITEBYTECODE="1",
    )
    if (tex / "bin/universal-darwin/pdflatex").is_file() and sys.platform == "darwin":
        env.update(
            TEXMFHOME=str(rt / "texmf-home"),
            TEXMFSYSVAR=str(tex / "texmf-var"),
            TEXMFSYSCONFIG=str(tex / "texmf-config"),
            PATH=str(tex / "bin/universal-darwin") + os.pathsep + env["PATH"],
        )
    return env


def compare(a, b):
    import pymupdf as pdf

    with pdf.open(a) as expected, pdf.open(b) as actual:
        assert len(expected) == len(actual)
        assert len(actual) in (1, 19)
        links = lambda p: [
            (x.get("nameddest"), x.get("page"), x.get("uri")) for x in p.get_links()
        ]
        for i, (p, q) in enumerate(zip(expected, actual), 1):
            assert p.get_pixmap(dpi=144).samples == q.get_pixmap(dpi=144).samples, (
                b,
                i,
            )
            assert links(p) == links(q), (b, i, "links")
            assert all(
                f[2] == "Type1" and actual.extract_font(f[0])[3] for f in q.get_fonts()
            ), (b, i, "fonts")


def build():
    BUILD.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=BUILD) as work:
        d = Path(work)
        env = environment(d)
        # Keep the date in the preprint footer fixed across rebuilds.
        env.update(SOURCE_DATE_EPOCH="1797336000", FORCE_SOURCE_DATE="1", TZ="UTC")
        for f in inputs():
            shutil.copyfile(PAPER / f, d / f)
        for j in range(5):
            cmd = (
                ["bibtex", JOB]
                if j == 1
                else [
                    "pdflatex",
                    "-interaction=nonstopmode",
                    "-halt-on-error",
                    JOB + ".tex",
                ]
            )
            a = subprocess.run(
                cmd, cwd=d, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
            )
            if a.returncode:
                raise RuntimeError(a.stdout.decode(errors="ignore")[-1500:])
        assert not re.search(
            rb"undefined|Overfull|Rerun|Missing character|Warning|multiply defined",
            a.stdout,
        ), a.stdout[-2000:]
        assert (d / (JOB + ".bbl")).read_text().count(r"\bibitem") == 33
        compare(PAPER / (JOB + ".pdf"), d / (JOB + ".pdf"))
        shutil.copy2(d / (JOB + ".pdf"), BUILD / (JOB + ".pdf"))
        print(
            "24 inputs, 33 bibliography entries, 19 identical pages and link targets at 144 dpi. All fonts embedded Type 1."
        )


def figures():
    BUILD.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=BUILD) as work:
        d = Path(work)
        env = environment(d)
        env.update(
            SCIHELIX_FONT_ROOT=str(LOCAL / "texlive/texmf-home/fonts"),
            PYTHONPATH=str(LOCAL / "python"),
        )
        shutil.copytree(LOCAL / "figures", d, dirs_exist_ok=True)
        (d / "assets").mkdir()
        (d / "qa").mkdir()
        for script in ["black_labels.py", "component/plot.py"]:
            subprocess.run([sys.executable, "-B", script], cwd=d, env=env, check=True)
        shutil.copyfile(
            d / "component/figure4.pdf",
            d / "assets/scihelix-component-contributions.pdf",
        )
        for f in inputs():
            if f.endswith(".pdf"):
                compare(PAPER / f, d / "assets" / f)
        shutil.copytree(d / "assets", BUILD / "figures", dirs_exist_ok=True)
        print("All nine vector figures match the manuscript at 144 dpi.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions are required.")
    if sys.platform == "darwin":
        sys.path.insert(0, str(LOCAL / "python"))
    {"paper": build, "figures": figures}[sys.argv[1]]()
