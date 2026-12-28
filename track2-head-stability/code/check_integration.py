"""Can analyse.py read what run_study.py writes? Random-weight model only: nothing here says anything about the study.

    python -m shared.heavyjob python track2-head-stability/code/check_integration.py        (from ai-studies/)

The runner covers all 32 cells for two ablations, then its files go through analyse.main() unchanged.

analyse.py accepts only kind "full", which needs a frozen plan. This check does not relax that. It writes its own
one-line plan in a temporary folder, raw/SYNTHETIC_check_*, freezes that and runs there. The study's plan.md is not
touched, the model is called "synthetic" in every file name and record, and the folder is removed at the end.
"""
import json
import tempfile
from itertools import product
from pathlib import Path

import numpy as np

import run_study as rs  # before analyse, so that the heavy imports fail first if they fail
import analyse as an

ABLATIONS = ("donor", "mean_knockout_only")


def plain_damage(records, k, ablation):
    """(cross-wording, same-wording) mean damage within a name order, from the runner's records with plain loops."""
    cross, same = [], []
    for r in records:
        if r["type"] == "knockout" and (r["k"], r["ablation"]) == (k, ablation) and r["sel_order"] == r["eval_order"]:
            (same if r["sel_wording"] == r["eval_wording"] else cross).append(np.mean(r["drops"]))
    assert (len(cross), len(same)) == (16 * 15 * 2 * 2, 16 * 2 * 2)  # targets x other sources x orders x draws
    return np.mean(cross), np.mean(same)


def main():
    assert rs.PLANNED == an.PLANNED
    assert (rs.MIN_ACCURACY, rs.MIN_LD) == (an.MIN_ACCURACY, an.MIN_LD)
    with tempfile.TemporaryDirectory(dir=rs.TRACK / "raw", prefix="SYNTHETIC_check_") as tmp:
        tmp = Path(tmp)
        (tmp / "plan.md").write_text("SYNTHETIC random-weight check, not the study plan", encoding="utf-8")
        rs.freeze_plan(tmp)
        paths, records = [], []
        for ablation in ABLATIONS:
            runner = rs.Runner(tmp, "full", "full", rs.SYNTHETIC, n=4, n_heldout=8, threads=2, ablation=ablation)
            rs.run_full(runner)
            paths.append(runner.log.path)
            records += [r for unit in rs.complete_units(runner.log.path).values() for r in unit]

        out = tmp / "SYNTHETIC_result.json"
        print("SYNTHETIC random weights, not a study result:")
        # Thresholds low enough to keep every cell: random weights cannot do the task. analyse.py allows this for the
        # synthetic model only.
        an.main([*map(str, paths), "--min-accuracy", "0", "--min-ld=-1e9", "--n-boot", "200", "--out", str(out)])
        results = json.loads(out.read_text(encoding="utf-8"))["results"]

    groups = {(g["k"], g["ablation"]): g for g in results}
    assert len(results) == len(groups) and groups.keys() == set(product(rs.KS, ABLATIONS))
    for (k, ablation), g in groups.items():
        assert g["model"] == rs.SYNTHETIC and len(g["cells"]) == 32 and all(c["kept"] for c in g["cells"])
        for name in ("te_jackknife", "te_bootstrap"):
            assert np.allclose([g[name]["cross_damage"], g[name]["same_damage"]], plain_damage(records, k, ablation))
        assert "decision" not in g["te_bootstrap"]
        assert ("decision" in g["te_jackknife"]) == ((k, ablation) == an.PRIMARY)
        assert ("cells" in g["random_control"]) == (k == rs.RANDOM_K)
    print("integration check passed")


if __name__ == "__main__":
    main()
