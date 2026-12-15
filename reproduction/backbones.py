"""Rebuild the aggregate model comparisons without exposing run paths or prompts."""

import json
from pathlib import Path


def collect(private_tree):
    root = private_tree / "output/paper/scihelix_experiment_audits"
    scale = json.loads((root / "backbone-scale-20261214-complete.json").read_bytes())
    transfer = json.loads(
        (root / "table3-bge-review-replay-20261214.json").read_bytes()
    )
    out = {}
    for dataset, rows in scale["benchmarks"].items():
        out[dataset] = {}
        for protocol, models in (
            ("ten_selectors", {m: rows[m] for m in ["4B", "9B", "27B"]}),
            (
                "one_selector",
                transfer["benchmarks"][dataset.lower().replace("-", "")]["models"],
            ),
        ):
            out[dataset][protocol] = {}
            for name, row in models.items():
                n = rows["9B"]["paired"]
                count = n if protocol == "ten_selectors" else n // 30
                out[dataset][protocol][name] = {
                    "pairs": count,
                    **{
                        k: row[k]
                        for k in [
                            "original_correct",
                            "augmented_correct",
                            "repairs",
                            "regressions",
                        ]
                    },
                }
    return out
