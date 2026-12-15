from pathlib import Path

base = Path(__file__).resolve().parents[1]
import json
import re

import pandas as pd
import pymupdf as pdf

R = Path.cwd() / "reports"
T = base / "paper"
Q = R / "figure4-audit-20261215"
A = R.parent / "output/paper/scihelix_experiment_audits"
V = R / "paper_unified_20261122/development/scihelix_three_ablation_20261202"
Z = R / "p1-compatibility-training-20261215"
get = lambda p: json.loads(p.read_text())
tex = lambda n: (T / ("scihelix-" + n + ".tex")).read_text()
numbers = lambda s: re.findall(r"\d+\.\d+", s.replace(",", ""))
names = ["SciBench", "DS-1000", "MedCalc", "GeoMMBench", "SciAgentGym"]
record = {}
main = pd.read_csv(Q / "raw-main.csv")
tab = tex("registered-main")
selectors = [
    "bm25",
    "dense",
    "rrf",
    "hyde",
    "rankgpt",
    "setr_prompt",
    "hipporag2",
    "react",
    "reftool",
    "provence_rerank",
]
rows = [q.split("\\\\")[0] for q in tab.split(r"\tablelabelsize\tableref")[1:]] + [
    tab.split("Pooled Results")[1].split("\\\\")[0]
]
assert len(rows) == 11
for key, row in zip(selectors + ["total"], rows):
    v = []
    for bench in names:
        g = main.loc[main.bench == bench]
        if key != "total":
            g = g[g.selector == key]
        v += [
            "%.2f" % x
            for x in (
                g.before.mean() * 100,
                g.after.mean() * 100,
                100 * (g.after > g.before).sum() / (g.before == 0).sum(),
            )
        ]
    assert v == numbers(row), (key, v, numbers(row))
assert (main.after - main.before).sum() == 392
record["t1_cells_including_pooled"] = 55
q = pd.read_csv(Q / "task-pairs.csv")
arms = [
    "No Explicit Semantic Scores",
    "No I/O Features",
    "-Sufficiency",
    "-Necessity",
    "BGE instead of Compatibility",
    "Without Verified Handoff",
    "Without Verified Answer Delivery",
    "-Review",
]
score = pdf.open(T / "scihelix-component-contributions.pdf")
fig = " ".join(score[0].get_text().replace("−", "-").split())
s = []
for k in arms:
    a = q[q.arm == k]
    assert len(a) == 728
    v = a.full - a.correct
    x = 100 * (a.full_tokens.sum() / a.tokens.sum() - 1)
    d = 2 if abs(x) < 1 else 1
    lab = f"{abs(x):.{d}f}% " + ("More" if x > 0 else "Less")
    assert lab in fig and ("%+d" % v.sum()) in fig, (lab, fig)
    s.append(
        [
            k,
            int((v == 1).sum()),
            int((v == -1).sum()),
            int(((v == 1) & (a.original == 1)).sum()),
            int(((v == -1) & (a.original == 1)).sum()),
            lab,
        ]
    )
assert [z[1:3] for z in s] == [
    [14, 4],
    [12, 6],
    [3, 4],
    [4, 3],
    [10, 8],
    [9, 0],
    [7, 0],
    [11, 6],
]
assert [z[3:5] for z in s[4:]] == [[3, 3], [0, 0], [0, 0], [11, 0]]
record["f4_full_only_without_only_protected_by_full_protected_by_ablation_tokens"] = s
scale = get(A / "backbone-scale-20261214-complete.json")["benchmarks"]
cross = get(A / "table3-bge-review-replay-20261214.json")
ap = tex("appendix").split(r"\label{tab:gemma-transfer}")[1].split(r"\end{table}")[0]
for b in names + ["Pooled"]:
    r = []
    s = []
    t = []
    for dim in ["4B", "9B", "27B"]:
        src = [scale[u][dim] for u in (names if b == "Pooled" else [b])]
        n, orig, after, fix, reg = [
            sum(l[k] for l in src)
            for k in (
                "paired",
                "original_correct",
                "augmented_correct",
                "repairs",
                "regressions",
            )
        ]
        assert after - orig == fix - reg
        r.append("%.2f" % (100 * (after - orig) / n))
        t += ["%.2f" % (100 * after / n), "%.2f" % (100 * fix / (n - orig))]
        if dim == "9B":
            y = main if b == "Pooled" else main.loc[main.bench == b]
            assert (len(y), y.before.sum(), y.after.sum()) == (n, orig, after)
        if b != "Pooled" and dim != "9B":
            fields = [
                w.strip()
                for w in next(
                    l
                    for l in tex("backbone-scale").splitlines()
                    if l.startswith(b + " &")
                )
                .split(chr(92))[0]
                .split("&")[1:]
            ]
            assert (fields[:4] if dim == "4B" else fields[4:]) == [
                f"{n - orig:,}",
                f"{fix}/{reg}",
                *t[-2:],
            ]
    src = (
        cross["pooled"]
        if b == "Pooled"
        else cross["benchmarks"][b.lower().replace("-", "")]["models"]
    )
    st = next(l for l in ap.splitlines() if b in l and "&" in l).split("&", 1)[1]
    for model in ("Qwen", "Gemma", "DeepSeek"):
        info = src[model]
        nn = n // 30
        x = info["original_correct"]
        y = info["augmented_correct"]
        u = info["repairs"]
        v = info["regressions"]
        assert x + u - v == y
        r.append("%.2f" % (100 * (y - x) / nn))
        s += ["%.2f" % (100 * j / nn) for j in (x, y)]
    assert re.findall(r"\{(\d+)\}\{(\d+)\}", st) == [
        (str(src[l]["repairs"]), str(src[l]["regressions"]))
        for l in ("Qwen", "Gemma", "DeepSeek")
    ]
    assert numbers(st) == s, (b, st, s)
    assert (
        numbers(
            next(
                l
                for l in tex("backbone-scale-summary").splitlines()
                if b in l and "&" in l
            )
        )
        == r
    ), (b, r)
record["t3_t13_t14"] = "All size and backbone results reconciled"
rep = pd.read_csv(R / "route-evidence-20261214/fixed-trace.csv")
x = pd.read_csv(Z / "retro_tasks.csv")
y = pd.read_csv(Z / "retro_ledger.csv")
x = x.merge(
    rep,
    on=["benchmark", "task", "original"],
    validate="one_to_one",
    suffixes=["", "_archive"],
)
assert len(x) == 728 and x.original.sum() == 346
assert (
    (x.prior == x.full).all()
    and (x.prior_choice == x.full_index).all()
    and (x.initial_tokens == x.original_tokens).all()
)
assert (x.prior_tokens == x.learned_tokens).all() and (
    x.attempt == (x.eligible > 0)
).all()
assert not y.duplicated(["benchmark", "task", "index"]).any()
df = (
    y.groupby(["benchmark", "task"])
    .grade.agg(["min", "max", "count", "size"])
    .reset_index()
)
x = x.merge(df, how="left", on=["benchmark", "task"], validate="1:1").fillna(
    {"count": 0, "size": 0}
)
assert (x["count"] == x.observed).all() and (x["size"] == x.eligible).all()
op = (x["max"] == 1) & (x.original == 0)
mixed = op & (x["min"] == 0)
risk = (x["min"] == 0) & (x.original == 1)
assert (
    (op == x.found).all()
    and (mixed == x.verified_difference).all()
    and (risk == x.original_at_risk).all()
)
assert [
    sum((x.original == 0) & (x.attempt == 0)),
    sum(op),
    sum((x.original == 0) & (x["max"] == 0) & (x["count"] == x["size"])),
    sum((x.original == 0) & (x["count"] < x["size"]) & ~op),
] == [80, 13, 11, 278]
assert sum(op & ~mixed & (x.full == 1) & (x.screened == 1)) == 6
assert [
    sum(mixed & (x.full == u) & (x.screened == v))
    for u, v in [(1, 1), (1, 0), (0, 1), (0, 0)]
] == [1, 1, 3, 2]
assert risk.sum() == 4 and x[risk].full.sum() == 4 and x[risk].screened.sum() == 3
assert (x[op & (x.benchmark == "MedCalc")].eligible == 1).all()
assert ((x.eligible > 1).sum(), (x.eligible == 1).sum()) == (555, 18)
record["recomputed_opportunities"] = {}
for j, b in enumerate(names + ["Pooled"]):
    l = x if b == "Pooled" else x[x.benchmark == b]
    counts = [
        int(v)
        for v in (
            l.attempt.sum(),
            l.observed.sum(),
            l.eligible.sum(),
            l.found.sum(),
            l.verified_difference.sum(),
        )
    ]
    record["recomputed_opportunities"][b] = counts
training = get((R / "scihelix-final-20261215") / "refits/summary.json")
diag = get(V / "fixed_dev_probability_diagnostics.json")["results"]
assert training["native_ablation"]["masked_points"] == dict(
    compatibility=0, strict_need=36, sufficiency=1205
)
for k, result in training["results"].items():
    assert get(V / (k + ".json")) == get(
        (R / "scihelix-final-20261215") / ("refits/" + k + ".json")
    )
    assert result["checkpoint_sha256"] == diag[k]["checkpoint_sha256"]
    assert result["dev"]["strict_need_menu_points"]["correct"] == 24
    assert result["dev"]["sufficiency_native_points"][0]["correct"] == 3
assert [
    training["results"][k]["dev"]["sufficiency_native_points"][1]["correct"]
    for k in ["full", "no_sufficiency", "no_native_outcomes"]
] == [13, 11, 11]
assert [
    round(diag[k]["strict_need"]["brier"], 4)
    for k in ["full", "no_necessity", "no_native_outcomes"]
] == [0.022, 0.0433, 0.0281]
assert get((R / "scihelix-final-20261215") / "update_audit.json")["max_error"] == 0
u = pd.read_csv((R / "scihelix-final-20261215") / "workflows_ledger.csv")
assert len(u) == 1434
assert (u.groupby(["split", "task"]).correct.nunique() == 2).all()
record["t16"] = []
for n, f, m, z in [
    (36, "workflows.csv", "variant", "no_compatibility"),
    (60, "update_outcomes.csv", "method", "omit"),
]:
    c = pd.read_csv((R / "scihelix-final-20261215") / f).rename(
        columns={"choice": "partner"}
    )
    c = c.merge(
        u,
        on=["task", "split", "partner", "correct", "compatible", "group"],
        validate="many_to_one",
    )
    assert len(c) == (5 if n == 36 else 3) * 258
    for part in ["dev", "held"]:
        a = c[(c[m] == "full") & (c.split == part)].set_index("task")
        b = c[(c[m] == z) & (c.split == part)].set_index("task").loc[a.index]
        rec = list(
            map(
                int,
                [
                    n,
                    len(a),
                    a.correct.sum(),
                    b.correct.sum(),
                    (a.correct > b.correct).sum(),
                    (a.correct < b.correct).sum(),
                    (a.partner != b.partner).sum(),
                ],
            )
        )
        row = "%d/%d & %d/%d & %d / %d" % (
            rec[2],
            len(a),
            rec[3],
            len(a),
            rec[4],
            rec[5],
        )
        assert row in tex("appendix")
        record["t16"].append(rec)
assert record["t16"] == [
    [36, 81, 49, 45, 6, 2, 8],
    [36, 177, 64, 64, 5, 5, 16],
    [60, 81, 51, 48, 3, 0, 4],
    [60, 177, 62, 66, 0, 4, 12],
]
print(
    "Passed. All 55 Table 1 cells, Fig. 4, shared numbers in Tables 3/13/14, Table 16 and B.2 candidate coverage checked against original and replay records."
)
