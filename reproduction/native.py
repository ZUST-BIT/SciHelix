import json
import os
import pathlib
import sys

root = pathlib.Path.cwd()
base = pathlib.Path(__file__).resolve().parents[1]
mode = sys.argv[1]


def offline(ev, args):
    if ev == "socket.connect":
        raise RuntimeError("Network is disabled for replay")
    if ev == "open" and isinstance(args[0], (str, bytes)):
        path = pathlib.Path(os.fsdecode(args[0])).absolute()
        if (
            (
                path.is_relative_to(base)
                and not path.is_relative_to(root)
                and not path.is_relative_to(base / "local/python")
                and not path.is_relative_to(base / "reproduction")
                and not path.is_relative_to(base / "scihelix")
                and not path.is_relative_to(base / "evidence")
                and not path.is_relative_to(base / "paper")
            )
            or (path.is_relative_to(oldroot) and not path.is_relative_to(base))
            or path.is_relative_to(oldroot.parents[1] / "dataset")
        ):
            raise RuntimeError("Unexpected path during isolated replay: " + str(path))


# Some signed experiment protocols store absolute release paths. Resolve
# those paths at open time so neither the signed files nor their hashes change.
oldroot = pathlib.Path(
    json.loads(
        (
            root
            / "output/paper/scihelix_experiment_audits/backbone-scale-20261214-complete.json"
        ).read_text()
    )["source"]["path"]
).parents[2]
if not oldroot.is_absolute() or oldroot.name.lower() != "skillhelix":
    raise ValueError("Unknown original project root")
from_json = json.loads


def rebased(blob, *args, **kwargs):
    # Hash checks still read the unmodified bytes. Only decoded absolute file
    # references under the original root are translated for the report readers.
    if isinstance(blob, (bytes, bytearray)) and bytes(oldroot) in blob:
        blob = blob.replace(bytes(oldroot) + b"/", bytes(root) + b"/")
    elif isinstance(blob, str) and str(oldroot) in blob:
        blob = blob.replace(str(oldroot) + "/", str(root) + "/")
    source = oldroot.parents[1] / "dataset"
    if isinstance(blob, (bytes, bytearray)) and bytes(source) in blob:
        blob = blob.replace(
            bytes(source) + b"/", bytes(root / "home/Desktop/dataset") + b"/"
        )
    elif isinstance(blob, str) and str(source) in blob:
        blob = blob.replace(str(source) + "/", str(root / "home/Desktop/dataset") + "/")
    return from_json(blob, *args, **kwargs)


json.loads = rebased
sys.addaudithook(offline)
sys.path[:0] = [str(root / "scripts"), str(root / "reports/route-evidence-20261214")]
if mode == "main":
    import pandas as pd
    from paper_report_selector_cost import (
        POOLED_SOURCE,
        collect_benchmark,
        geo_inputs,
        gym_inputs,
        load,
        medcalc_inputs,
        text_inputs,
    )

    pooled = load(POOLED_SOURCE)["benchmarks"]
    ds = []
    for name, fn in zip(
        ("SciBench", "DS-1000", "MedCalc", "GeoMMBench", "SciAgentGym"),
        (
            lambda: text_inputs("scibench"),
            lambda: text_inputs("ds1000"),
            medcalc_inputs,
            geo_inputs,
            None,
        ),
    ):
        try:
            if fn:
                grp, _, p, _ = fn()
                pairs = list(p)
            else:
                pairs, _ = gym_inputs(pooled[name]["sources"]["primary_audit"])
                grp = {r["task"]: (r["task"], "all") for r in pairs}
            panel = collect_benchmark(name, pairs, pooled[name])
            for r in pairs:
                x, y = (r["meter"][i][0] for i in ("baseline", "append"))
                ds.append(
                    [
                        name,
                        r["task"],
                        *grp[r["task"]],
                        "rrf" if r["host"] == "rrf_top1" else r["host"],
                        r["seed"],
                        int(r["right"]["baseline"]),
                        int(r["right"]["append"]),
                        x,
                        y,
                    ]
                )
            print(name, len(pairs), flush=True)
        except Exception:
            raise
    q = root / "reports/figure4-audit-20261215/raw-main.csv"
    b = pd.read_csv(q)
    a = pd.DataFrame(ds, columns=b.columns)
    pd.testing.assert_frame_equal(
        a.sort_values(list(a.columns)).reset_index(drop=True),
        b.sort_values(list(b.columns)).reset_index(drop=True),
    )
    print("main cohort identical")
elif mode == "scale":
    import json

    import paper_report_backbone_scale as x

    a = x.report(x.REPORT)
    ref = json.loads(
        (
            root
            / "output/paper/scihelix_experiment_audits/backbone-scale-20261214-complete.json"
        ).read_bytes()
    )
    a["geommbench_matched_subset"] = x.geommbench_common_panel(
        ref["geommbench_matched_subset"]["tasks"]
    )
    # The active ledger is updated independently of the published snapshot.
    assert a["benchmarks"] == ref["benchmarks"]
    assert a["geommbench_matched_subset"] == ref["geommbench_matched_subset"]
    assert a["sciagentgym_source"] == ref["sciagentgym_source"]
    print("All 15 benchmark/scale panels and the matched GeoMMBench subset agree.")
elif mode == "control":
    import json

    r = root / "reports/scihelix-table10-20261215/recheck.py"
    source = r.read_text().split("z.to_csv")[0]
    scope = {"__file__": str(r), "__name__": "__main__"}
    exec(compile(source, str(r), "exec"), scope)
    assert scope["out"] == json.loads((r.parent / "verified.json").read_text())
    assert scope["z"].to_csv() == (r.parent / "grades.csv").read_text()
    print("All nine routing policies agree with the separate 728-task control.")
elif mode == "tables":
    exec(compile((base / "reproduction/tables.py").read_text(), "tables.py", "exec"))
elif mode == "models":
    import hashlib

    import numpy as np
    import torch

    torch.set_num_threads(1)
    sys.path.insert(0, str(base))
    from paper_full_arch_transfer import Adapter
    from paper_scihelix_independent import route
    from paper_scihelix_independent_readout import load_checkpoint

    import scihelix

    index = from_json((base / "reproduction/models.json").read_text())
    for record in index.values():
        assert (
            hashlib.sha256((root / record["path"]).read_bytes()).hexdigest()
            == record["sha256"]
        )
    state = torch.load(
        root / index["transfer_pretrain.pt"]["path"],
        map_location="cpu",
        weights_only=True,
    )
    official = Adapter().eval()
    shared = scihelix.load_encoder()
    official.load_state_dict(state, strict=True)
    for k, tensor in shared.state_dict().items():
        torch.testing.assert_close(state[k], tensor, rtol=0, atol=0)
    pool = (root / index["api_records.jsonl"]["path"]).read_bytes().splitlines()
    data = np.load(root / index["api_embeddings.npy"]["path"])
    assert data.shape == (len(pool), 384) and len(pool) == 13570
    print("Pool and encoder verified.", data.shape)
    args = [
        torch.from_numpy(data[:8]),
        torch.zeros(8, len(scihelix.PORTS)),
        torch.eye(8, len(scihelix.PORTS)),
    ]
    with torch.no_grad():
        for x, y in zip(official.embeddings(*args), shared.embeddings(*args)):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
    path = (root / index["append"]["path"]).with_name("fit_supervision.jsonl")
    plans = [
        np.array(from_json(row)["features"], dtype=np.float32)
        for row in path.read_bytes().splitlines()
    ]
    plans = [v for v in plans if v.ndim == 2 and v.shape[1] == 38]
    assert len(plans) > 0
    for name in ("append", "standalone", "joint"):
        model = load_checkpoint(root / index[name]["path"])
        small = scihelix.Router(base / "scihelix/weights" / f"{name}.json")
        for v in plans:
            for observed in ("unknown", "missing"):
                ref = route(model, v, observed=observed)
                out = scihelix.route(small, v, observed=observed)
                assert vars(ref) == vars(out)
        print(name, len(plans), "menus checked for both observation states.")
elif mode == "evidence":
    file = root / "reports/scihelix-final-20261215/evidence.py"
    program = file.read_text().split("shutil.copyfile(D/'recompute.py'")[0]
    exec(
        compile(program, str(file), "exec"),
        {"__file__": str(file), "__name__": "__main__"},
    )
    files = list((base / "evidence").glob("*.csv"))
    assert len(files) == 6
    for p in files:
        assert p.read_bytes() == (file.parent / "evidence" / p.name).read_bytes(), p
    print("All six anonymous datasets regenerate byte for byte.")

if mode == "evidence":
    from backbones import collect

    assert collect(root) == json.loads((base / "evidence/backbones.json").read_bytes())
    print("The two separate backbone panels agree with the stored counts.")
