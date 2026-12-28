"""Exploratory, not planned: the full mean-ablation run (heads chosen and knocked out by mean ablation) beside the donor
run. What may be reported was fixed in raw/full-mean-before-analysis.md. plan.md and its analysis are unchanged.

    python -B code/explore_full_mean.py

Prints and writes results/explore_full_mean.md, and writes results/explore_full_mean.json. The two runs are read into
separate pools and never merged. Stops if TE differs from results/full_mean.json, or if the donor numbers differ from
results/explore_main.json. Definitions and weighting are those of explore_main.py.
"""
import hashlib
import json
import math
from collections import Counter

import numpy as np

from explore_main import (K, LABEL, MODELS, RUNS as DONOR_RUNS, TRACK, by_wording, directions, label, leave_one_out,
                          name, table)
from verify_main import CELLS, DRAWS, KS, MIN_ACCURACY, MIN_LD, cross_and_own, drops_for, jaccard, read_pools, te_of

RUNS = {"mean": ["raw/20261226T162444507488Z_full_gpt2.jsonl", "raw/20261226T162456369172Z_full_pythia-160m.jsonl"],
        "donor": DONOR_RUNS}
ANALYSES = {"mean": "results/full_mean.json", "donor": "results/full_main.json"}
EARLIER = "results/explore_main.json"


def check(what, mine, saved):
    if not math.isclose(mine, saved, rel_tol=0, abs_tol=1e-9):
        raise SystemExit(f"check failed, {what}: {mine!r} here, {saved!r} saved")


def clean_ld(pool):
    return {c: np.array(pool["clean", *c]["ld"]) for c in CELLS}


def kept_cells(pool):
    return [c for c, ld in clean_ld(pool).items() if np.mean(ld > 0) >= MIN_ACCURACY and ld.mean() >= MIN_LD]


def cl8_and_directions(kept, drops, official):
    """Item 1. The functions of explore_main.py also check their own numbers against the official analysis."""
    damage = {pair: x.mean() for pair, x in drops.items()}
    without = leave_one_out(kept, drops, damage, official)["without"]
    others = {w: te for w, te in without.items() if w != "cl8"}
    cl8 = by_wording(kept, damage)["cl8"]
    ways = directions(kept, damage, official)
    return {"te_without_cl8": float(without["cl8"]), "te_cl8_heads_on_others": cl8["source"],
            "te_other_heads_on_cl8": cl8["target"],
            "te_one_other_left_out": {pick.__name__: [w := pick(others, key=others.get), float(others[w])]
                                      for pick in (min, max)},
            "n_directions": ways["n_directions"], "n_below": ways["n_below"],
            "n_below_with_cl8": ways["n_cl8_source"] + ways["n_cl8_target"], "below_without_cl8": ways["others"]}


def own_over_clean(pool, kept, drops):
    """Item 2: mean own-heads damage of both draws / clean mean logit difference, one value per kept cell."""
    mean_ld = {c: ld.mean() for c, ld in clean_ld(pool).items()}
    ratio = {c: float(drops[c, c].mean() / mean_ld[c]) for c in kept}
    low, high = min(ratio, key=ratio.get), max(ratio, key=ratio.get)
    return {"mean": float(np.mean(list(ratio.values()))), "min": [name(low), ratio[low]],
            "max": [name(high), ratio[high]],
            "n_below_zero_after": sum(bool(mean_ld[c] - drops[c, c].mean() < 0) for c in kept),
            "cells": {name(c): x for c, x in ratio.items()}}


def describe_run(pool, ablation, official_by_k):
    """Items 1 and 2 for one run and model."""
    kept = kept_cells(pool)
    out = {"n_kept": len(kept), "te": {}, "own_over_clean": {}}
    for k in KS:
        drops = drops_for(pool, ablation, k, kept)
        te = te_of(*cross_and_own({pair: x.mean() for pair, x in drops.items()}, kept))
        check(f"TE, {ablation}, k = {k}", te, official_by_k[k]["te_jackknife"]["te"])
        out["te"][k], out["own_over_clean"][k] = float(te), own_over_clean(pool, kept, drops)
        if k == K:
            out["cl8"] = cl8_and_directions(kept, drops, official_by_k[k])
    return out


def check_donor(mine, saved):
    """The donor numbers against explore_main.json."""
    cl8, ways, without = mine["cl8"], saved["directions"], saved["leave_one_out"]["without"]
    others = [te for w, te in without.items() if w != "cl8"]
    check("donor TE without cl8", cl8["te_without_cl8"], without["cl8"])
    check("donor TE, cl8 as source", cl8["te_cl8_heads_on_others"], saved["by_wording"]["cl8"]["source"])
    check("donor TE, cl8 as target", cl8["te_other_heads_on_cl8"], saved["by_wording"]["cl8"]["target"])
    check("donor TE, one other left out, min", cl8["te_one_other_left_out"]["min"][1], min(others))
    check("donor TE, one other left out, max", cl8["te_one_other_left_out"]["max"][1], max(others))
    check("donor directions", cl8["n_directions"], ways["n_directions"])
    check("donor directions below", cl8["n_below"], ways["n_below"])
    check("donor directions below with cl8", cl8["n_below_with_cl8"], ways["n_cl8_source"] + ways["n_cl8_target"])
    own, before = mine["own_over_clean"], saved["own_and_random"]
    for k in KS:
        check(f"donor own / clean, k = {k}", own[k]["mean"], saved["own_by_k"][str(k)]["relative_mean"])
    check("donor own / clean, min", own[K]["min"][1], before["relative_min"]["value"])
    check("donor own / clean, max", own[K]["max"][1], before["relative_max"]["value"])
    check("donor cells below zero", own[K]["n_below_zero_after"], before["n_cells_below_zero_after"])


def compare_heads(pools, kept):
    """Item 3: heads of the same cell, draw and k in the two runs."""
    out = {}
    for k in KS:
        heads = {a: {(c, d): frozenset(map(tuple, pool["knockout", a, k, d, c, c]["heads"]))
                     for c in kept for d in DRAWS} for a, pool in pools.items()}
        out[k] = {"n_selections": len(heads["mean"]),
                  "n_identical": sum(heads["mean"][s] == heads["donor"][s] for s in heads["mean"]),
                  "mean_jaccard": float(np.mean([jaccard(heads["mean"][s], heads["donor"][s]) for s in heads["mean"]])),
                  "n_distinct_sets": {a: len(set(h.values())) for a, h in heads.items()}}
        if k == K:
            counts = {a: Counter(head for s in h.values() for head in s) for a, h in heads.items()}
            for a, b in (("mean", "donor"), ("donor", "mean")):
                out[k][f"heads_{a}"] = [{"head": label(h), "count": n, f"count_{b}": counts[b][h]}
                                        for h, n in sorted(counts[a].items(), key=lambda x: (-x[1], x[0]))]
    return out


def compare_clean(pools):
    """Item 4, over all 32 cells, kept or not."""
    ld = {a: clean_ld(pool) for a, pool in pools.items()}
    gap = {c: float(np.abs(ld["mean"][c] - ld["donor"][c]).max()) for c in CELLS}
    worst = max(gap, key=gap.get)
    return {"largest_difference": gap[worst], "cell": name(worst), "n_values": sum(x.size for x in ld["mean"].values()),
            "same_kept_cells": kept_cells(pools["mean"]) == kept_cells(pools["donor"]),
            "excluded": [name(c) for c in CELLS if c not in kept_cells(pools["mean"])]}


def markdown(results):
    columns = [(m, a) for m in MODELS for a in RUNS]
    runs = [results[m]["runs"][a] for m, a in columns]
    cl8, own = [r["cl8"] for r in runs], [r["own_over_clean"] for r in runs]
    header = ["", *(f"{m}, {a} run" for m, a in columns)]

    def at(pair):
        return f"{pair[1]:.4f} ({pair[0]})"

    out = [f"# Track 2: description of the full mean-ablation run ({LABEL})",
           f"Everything here is {LABEL}. It was written after the donor results were known, has no decision rule and "
           "changes no conclusion. k = 5 unless said. Kept cells only. The donor columns repeat explore_main.json. "
           "Comparing the two runs crosses jobs, and for GPT-2 also CPU types.",
           "## 1. The wording cl8", table(header, [
               ["TE, all kept wordings", *(f"{r['te'][K]:.4f}" for r in runs)],
               ["TE with cl8 left out", *(f"{x['te_without_cl8']:.4f}" for x in cl8)],
               ["TE of cl8's heads on the other wordings", *(f"{x['te_cl8_heads_on_others']:.4f}" for x in cl8)],
               ["TE of the other wordings' heads on cl8", *(f"{x['te_other_heads_on_cl8']:.4f}" for x in cl8)],
               *([f"TE with one other wording left out, {pick}", *(at(x["te_one_other_left_out"][pick]) for x in cl8)]
                 for pick in ("min", "max")),
               ["directions with TE below 0.90", *(f"{x['n_below']} of {x['n_directions']}" for x in cl8)],
               ["of these, with cl8", *(x["n_below_with_cl8"] for x in cl8)]])]
    out += [f"{m}, {a} run, below 0.90 without cl8: " + ("; ".join(
        f"{r['source']} -> {r['target']} {r['te']:.4f}" for r in x["below_without_cl8"]) or "none") + "."
        for (m, a), x in zip(columns, cl8)]
    out += ["## 2. Own-heads damage / clean mean logit difference, per kept cell", table(header, [
        *([f"mean, k = {k}", *(f"{x[k]['mean']:.4f}" for x in own)] for k in KS),
        ["min, k = 5", *(at(x[K]["min"]) for x in own)], ["max, k = 5", *(at(x[K]["max"]) for x in own)],
        ["cells with mean logit difference below 0 after the knockout, k = 5",
         *(f"{x[K]['n_below_zero_after']} of {r['n_kept']}" for x, r in zip(own, runs))]])]
    heads = [results[m]["heads"] for m in MODELS]
    out += ["## 3. Heads chosen in the mean run against the donor run (same cell, same draw)", table(["", *MODELS], [
        *([f"identical top-{k} sets", *(f"{h[k]['n_identical']} of {h[k]['n_selections']}" for h in heads)]
          for k in KS),
        *([f"mean Jaccard, k = {k}", *(f"{h[k]['mean_jaccard']:.4f}" for h in heads)] for k in KS),
        *([f"distinct top-5 sets, {a} run", *(h[K]["n_distinct_sets"][a] for h in heads)] for a in RUNS)])]
    for m, h in zip(MODELS, heads):
        for a, b in (("mean", "donor"), ("donor", "mean")):
            out.append(f"{m}, heads ever in a top 5 in the {a} run (selections of {h[K]['n_selections']}; * never in "
                       f"the {b} run): " + ", ".join(f"{x['head']}{'' if x[f'count_{b}'] else '*'} ({x['count']})"
                                                     for x in h[K][f"heads_{a}"]) + ".")
    clean = [results[m]["clean"] for m in MODELS]
    out += ["## 4. Clean logit differences in the two runs", table(["", *MODELS], [
        ["largest absolute difference, one prompt", *(f"{c['largest_difference']:.3g} ({c['cell']})" for c in clean)],
        ["prompts compared (all 32 cells)", *(c["n_values"] for c in clean)],
        ["same kept cells", *("yes" if c["same_kept_cells"] else "no" for c in clean)],
        ["excluded in the mean run", *(", ".join(c["excluded"]) or "none" for c in clean)]])]
    return "\n\n".join(out) + "\n"


def main():
    inputs, official, pools = {}, {}, {}
    for a, paths in RUNS.items():
        for path in (*paths, ANALYSES[a]):
            with open(TRACK / path, "rb") as f:
                inputs[path] = hashlib.file_digest(f, "sha256").hexdigest()
        analysis = json.loads((TRACK / ANALYSES[a]).read_text(encoding="utf-8"))
        if not all(inputs[path] in analysis["runs_sha256"] for path in paths):
            raise SystemExit(f"check failed: {ANALYSES[a]} was made from other run files")
        official[a] = {m: {r["k"]: r for r in analysis["results"] if (r["model"], r["ablation"]) == (m, a)}
                       for m in MODELS}
        pools[a] = read_pools([TRACK / path for path in paths])
    earlier = json.loads((TRACK / EARLIER).read_text(encoding="utf-8"))["results"]

    results = {}
    for m in MODELS:
        mine = {a: pools[a][m] for a in RUNS}
        runs = {a: describe_run(mine[a], a, official[a][m]) for a in RUNS}
        check_donor(runs["donor"], earlier[m])
        clean = compare_clean(mine)
        if not clean["same_kept_cells"]:
            raise SystemExit(f"{m}: the kept cells of the two runs differ, so the heads cannot be compared cell by cell")
        results[m] = {"runs": runs, "heads": compare_heads(mine, kept_cells(mine["mean"])), "clean": clean}

    text = markdown(results)
    with open(TRACK / "results/explore_full_mean.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump({"label": LABEL, "inputs_sha256": inputs, "k": K, "results": results}, f, indent=1, allow_nan=False)
    with open(TRACK / "results/explore_full_mean.md", "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(text)
    print("all checks passed: TE at k = 3, 5, 10 against full_mean.json and full_main.json, donor numbers against "
          "explore_main.json")


if __name__ == "__main__":
    main()
