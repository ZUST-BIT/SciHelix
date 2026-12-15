"""Recompute paired point estimates using only the Python standard library."""

import csv
from collections import Counter, defaultdict
from pathlib import Path

B = Path(__file__).parent


def read(name):
    with open(B / (name + ".csv"), newline="") as h:
        return list(csv.DictReader(h))


def total(rows, k):
    return sum(int(x[k]) for x in rows)


def split(rows, *cols):
    g = defaultdict(list)
    for row in rows:
        g[tuple(row[c] for c in cols)].append(row)
    return g


m = read("main")
assert len(m) == 21840 and len(
    {(v["item"], v["selector"], v["seed"]) for v in m}
) == len(m)
assert len(split(m, "item")) == 728 and {len(g) for g in split(m, "item").values()} == {
    30
}
assert all(int(r["after"]) in (0, 1) and int(r["before"]) in (0, 1) for r in m)
print(
    "Table 1 | benchmark, selector, initial accuracy, final accuracy, repair rate (%)"
)
pos = 0
for (dataset, selector), d in sorted(split(m, "bench", "selector").items()):
    a = total(d, "before")
    b = total(d, "after")
    fix = sum(r["after"] > r["before"] for r in d)
    pos += int(b > a)
    print(
        dataset,
        selector,
        *(
            f"{x:.2f}"
            for x in [100 * a / len(d), 100 * b / len(d), 100 * fix / (len(d) - a)]
        ),
    )
assert pos == 43
print("Positive cells", pos)
u = read("heterogeneous")
assert len(u) == 728
by = split(m, "item")
for x in u:
    g = by[(x["item"],)]
    assert sum(v["before"] < v["after"] for v in g) == int(x["repairs"])
    assert sum(v["before"] > v["after"] for v in g) == int(x["regressions"])
    assert sum(v["before"] == "0" for v in g) == int(x["initial_errors"])
    assert (
        int(x["confirmed_mixed_repairs"])
        <= int(x["mixed_repairs"])
        <= int(x["repairs"])
    )
for k in (
    "repairs",
    "regressions",
    "mixed_repairs",
    "mixed_regressions",
    "confirmed_mixed_repairs",
):
    print(k, total(u, k), "on", sum(int(r[k]) > 0 for r in u), "tasks")
assert [
    total(u, k)
    for k in (
        "repairs",
        "regressions",
        "mixed_repairs",
        "mixed_regressions",
        "confirmed_mixed_repairs",
    )
] == [511, 119, 391, 80, 207]
print("Table 2 | benchmark, repairs, rate, regressions, change, tasks")
for (ds,), g in sorted(split(u, "benchmark").items()):
    x = total(g, "mixed_repairs")
    y = total(g, "mixed_regressions")
    print(
        ds,
        x,
        round(100 * x / total(g, "initial_errors"), 2),
        y,
        x - y,
        sum(int(r["mixed_repairs"]) > 0 for r in g),
        len(g),
    )
print(
    "Total token change (%)",
    round(100 * (total(m, "tokens_after") / total(m, "tokens_before") - 1), 1),
)
print(
    "No extra tokens (%)",
    round(100 * sum(x["tokens_before"] == x["tokens_after"] for x in m) / len(m), 1),
)
print(
    "Figure 4 | restoring a component, correct only without / only with, difference, token change (%)"
)
for (component,), g in sorted(split(read("first_repeat"), "component").items()):
    assert len(g) == 728 and total(g, "full") == 365 and total(g, "original") == 348
    left = sum(v["full"] < v["correct"] for v in g)
    right = sum(v["full"] > v["correct"] for v in g)
    print(
        component,
        left,
        right,
        right - left,
        round(100 * (total(g, "full_tokens") / total(g, "tokens") - 1), 2),
    )
print(
    "Table 16 | schedule, split, n, with, without, only with, only without, different first choices"
)
for (scheme, part), g in sorted(
    split(read("supervision"), "schedule", "split").items()
):
    changed = sum(u["chosen_with"] != u["chosen_without"] for u in g)
    print(
        scheme,
        part,
        len(g),
        total(g, "with"),
        total(g, "without"),
        sum(v["with"] > v["without"] for v in g),
        sum(v["with"] < v["without"] for v in g),
        changed,
    )
print(
    "Table 10 | fixed candidate, attempts, extra calls, repairs, regressions, correct, tokens"
)
o = read("screening")
out = {}
for policy in ("eligible", "quota_bge", "quota_focus", "router"):
    selected = [v for v in o if v[policy] == "1"]
    delta = [int(v[policy]) * (int(v["raw"]) - int(v["original"])) for v in o]
    calls = total(selected, "raw_calls")
    tok = (
        total(o, "initial_tokens")
        + total(selected, "raw_tokens")
        - total(selected, "initial_tokens")
    )
    out[policy] = (delta, calls, tok)
    print(
        policy,
        len(selected),
        calls,
        delta.count(1),
        delta.count(-1),
        total(o, "original") + sum(delta),
        tok,
    )
a, b = out["quota_focus"], out["router"]
assert a[0] == b[0] and (a[1] - b[1], a[2] - b[2]) == (31, 67893)
print("Appendix B.2 | benchmark, attempts, graded, eligible, repaired, both grades")
vs = read("partner_grades")
pairs = Counter()
for (bench,), g in sorted(split(vs, "benchmark").items()):
    d = split(g, "item")
    fixed = mixed = 0
    for k, choices in d.items():
        grades = {x["grade"] for x in choices if x["grade"]}
        assert grades and grades <= {"1", "0"}
        if choices[0]["initial"] == "0":
            fixed += int("1" in grades)
            mixed += int(len(grades) == 2)
            if len(grades) == 2:
                pairs[(choices[0]["compatibility"], choices[0]["bge"])] += 1
    print(bench, len(d), sum(bool(z["grade"]) for z in g), len(g), fixed, mixed)
assert pairs == {("1", "1"): 1, ("1", "0"): 1, ("0", "1"): 3, ("0", "0"): 2}
print("Among rank-sensitive repairs | (Compatibility, BGE)", dict(pairs))

# Keep ten-selector repeats separate from the single-selector transfer experiment.
import json

models = json.loads((B / "backbones.json").read_text())
print("Table 3 | correct-answer change in percentage points")
print(
    "Benchmark | Qwen 4B, 9B, 27B (ten selectors) | Qwen, Gemma, DeepSeek (one selector)"
)
for name in list(models) + ["Pooled"]:
    subset = list(models) if name == "Pooled" else [name]
    gains = []
    for panel, columns in (
        ("ten_selectors", ("4B", "9B", "27B")),
        ("one_selector", ("Qwen", "Gemma", "DeepSeek")),
    ):
        for column in columns:
            group = [models[n][panel][column] for n in subset]
            n, before, after, fixes, losses = (
                total(group, k)
                for k in (
                    "pairs",
                    "original_correct",
                    "augmented_correct",
                    "repairs",
                    "regressions",
                )
            )
            assert (
                after - before == fixes - losses
                and 0 <= before <= n
                and 0 <= after <= n
            )
            if column == "9B":
                raw = [r for r in m if r["bench"] in subset]
                assert (len(raw), total(raw, "before"), total(raw, "after")) == (
                    n,
                    before,
                    after,
                )
                assert n == 30 * sum(
                    models[d]["one_selector"]["Qwen"]["pairs"] for d in subset
                )
            gains.append(f"{100 * (after - before) / n:+.2f}")
    print(name, *gains[:3], "|", *gains[3:])
