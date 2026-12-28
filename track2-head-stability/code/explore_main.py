"""Exploratory, not planned: a post-hoc description of the donor full run. plan.md and its analysis are unchanged.

    python -B code/explore_main.py

Writes results/explore_main.json and results/explore_main.md. Stops if the numbers it shares with
results/full_main.json do not come out the same.
"""
import hashlib
import json
import math
from collections import Counter
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
from scipy import stats

from verify_main import (BLOCKS, CELLS, DRAWS, KS, MARGIN, WORDINGS, cross_and_own, jaccard, jackknife_interval,
                         read_pools)

TRACK = Path(__file__).resolve().parent.parent
RUNS = ["raw/20261226T063343565502Z_full_gpt2.jsonl", "raw/20261226T063329015547Z_full_pythia-160m.jsonl"]
ORDERS = {"ABBA": "IO first", "BABA": "S first"}
MODELS = ("gpt2", "pythia-160m")
LABEL = "exploratory, not planned"
K = 5


def check(what, mine, official):
    if not math.isclose(mine, official, rel_tol=0, abs_tol=1e-9):
        raise SystemExit(f"check failed, {what}: {mine!r} here, {official!r} in full_main.json")


def name(cell):
    return "/".join(cell)


def label(head):
    return f"{head[0]}.{head[1]}"


def labels(heads):
    return " ".join(label(h) for h in sorted(heads))


def top_sets(kept, heads):
    """Item 1."""
    selections = [(c, d) for c in kept for d in DRAWS]
    counts = Counter(h for s in selections for h in heads[s])
    out = {"n_selections": len(selections), "n_distinct_sets": len({heads[s] for s in selections}),
           "head_counts": {label(h): n for h, n in sorted(counts.items(), key=lambda x: (-x[1], x[0]))},
           "in_all": [label(h) for h in sorted(counts) if counts[h] == len(selections)], "orders": {}}
    for order in ORDERS:
        mine = [s for s in selections if s[0][1] == order]
        common, n = Counter(heads[s] for s in mine).most_common(1)[0]
        sharing, differing = {}, {}
        for cell, draw in mine:
            gained, lost = heads[cell, draw] - common, common - heads[cell, draw]
            group = sharing if not gained and not lost else differing.setdefault(
                " ".join([f"+{label(h)}" for h in sorted(gained)] + [f"-{label(h)}" for h in sorted(lost)]), {})
            group.setdefault(cell[0], []).append(draw)
        out["orders"][order] = {"most_common_set": labels(common), "n_selections": len(mine), "n_with_it": n,
                                "n_distinct_sets": len({heads[s] for s in mine}), "sharing": sharing,
                                "differing": differing}
    out["any_wording_differs"] = any(o["differing"] for o in out["orders"].values())
    return out


def leave_one_out(kept, drops, damage, official):
    """Item 2."""
    def te(cells):
        cross, own = cross_and_own(damage, cells)
        return cross / own

    full = te(kept)
    check("TE on all wordings", full, official["te_jackknife"]["te"])
    out = {"all": full, "without": {w: te([c for c in kept if c[0] != w]) for w in WORDINGS}}
    check("TE without cl4", out["without"]["cl4"], official["te_without_cl4"]["te"])
    for wording, entry in ((None, "te_jackknife"), ("cl4", "te_without_cl4")):
        lo, hi = jackknife_interval(drops, damage, [c for c in kept if c[0] != wording])
        check(f"{entry}, low", lo, official[entry]["lo"])
        check(f"{entry}, high", hi, official[entry]["hi"])

    logs = np.log([out["without"][w] for w in WORDINGS])
    squares = (logs - logs.mean()) ** 2
    se_wording, se_tuple = (official["te_jackknife"][key] for key in ("se_wording_log", "se_tuple_log"))
    check("wording part of the standard error", math.sqrt((len(logs) - 1) / len(logs) * squares.sum()), se_wording)
    out["variance"] = {"wording": se_wording ** 2, "tuple": se_tuple ** 2,
                       "share_of_wording_part": {w: float(x / squares.sum()) for w, x in zip(WORDINGS, squares)}}
    half = stats.t.ppf(0.975, BLOCKS - 1) * se_tuple
    out["interval_held_out_prompts_only"] = [float(full * math.exp(x)) for x in (-half, half)]
    return out


def by_wording(kept, damage):
    """Item 3, with plan.md's weighting: sources are averaged inside each evaluation cell, then the cells equally."""
    out = {}
    for w in WORDINGS:
        out[w] = {}
        for role, side in (("source", 0), ("target", 1)):
            cross, own = cross_and_own(damage, kept, lambda *pair: pair[side][0] == w)
            out[w][role] = float(cross / own)
    return out


def directions(kept, damage, official):
    """Item 4. Both damages are averaged over the name orders in which both wordings are kept, as in analyse.py."""
    rows = []
    for a, b in permutations(WORDINGS, 2):
        orders = [o for o in ORDERS if (a, o) in kept and (b, o) in kept]
        cross = np.mean([damage[(a, o), (b, o)] for o in orders])
        own = np.mean([damage[(b, o), (b, o)] for o in orders])
        rows.append({"source": a, "target": b, "te": float(cross / own), "target_own_damage": float(own)})
    lowest, saved = min(rows, key=lambda r: r["te"]), official["lowest_direction"]
    if (lowest["source"], lowest["target"]) != (saved["source"], saved["target"]):
        raise SystemExit(f"check failed: lowest direction is {lowest} here, {saved} in full_main.json")
    check("lowest direction, TE", lowest["te"], saved["te"])
    low = sorted((r for r in rows if r["te"] < MARGIN), key=lambda r: r["te"])
    return {"n_directions": len(rows), "n_below": len(low), "lowest": lowest,
            "n_cl8_source": sum(r["source"] == "cl8" for r in low),
            "n_cl8_target": sum(r["target"] == "cl8" for r in low),
            "others": [r for r in low if "cl8" not in (r["source"], r["target"])]}


def own_and_random(pool, kept, damage, official):
    """Item 5."""
    saved = {(r["wording"], r["order"]): r for r in official["random_control"]["cells"]}
    mean_ld = {(c["wording"], c["order"]): c["mean_ld"] for c in official["cells"]}
    cells, n_sets, reach, reach_cell_mean = {}, 0, 0, 0
    for c in kept:
        sets = {key[3:]: float(np.mean(r["drops"])) for key, r in pool.items()
                if key[:3] == ("random", "donor", c)}
        own = float(damage[c, c])
        check(f"own-heads damage, {name(c)}", own, saved[c]["own_heads"])
        check(f"largest random set, {name(c)}", max(sets.values()), saved[c]["random_max"])
        n_sets += len(sets)
        # A set is matched to one draw (it avoids that draw's heads), so analyse.py compares it with that draw.
        reach += sum(x >= np.mean(pool["knockout", "donor", K, d, c, c]["drops"]) for (d, _), x in sets.items())
        reach_cell_mean += sum(x >= own for x in sets.values())
        cells[name(c)] = {"own": own, "largest_random": max(sets.values()), "margin": own - max(sets.values()),
                          "relative": own / mean_ld[c], "mean_ld_after": mean_ld[c] - own}

    def extreme(key, pick):
        cell = pick(cells, key=lambda c: cells[c][key])
        return {"cell": cell, "value": cells[cell][key]}

    return {"own_min": extreme("own", min), "own_max": extreme("own", max),
            "random_largest": extreme("largest_random", max), "n_random_sets": n_sets,
            "n_random_reaching_own": int(reach), "n_random_reaching_cell_mean": int(reach_cell_mean),
            "smallest_margin": extreme("margin", min), "relative_min": extreme("relative", min),
            "relative_max": extreme("relative", max), "n_cells": len(cells),
            "n_cells_below_zero_after": sum(c["mean_ld_after"] < 0 for c in cells.values()), "cells": cells}


def own_by_k(pool, kept, official_by_k):
    """Item 5, the part for each k."""
    out = {}
    for k in KS:
        mean_ld = {(c["wording"], c["order"]): c["mean_ld"] for c in official_by_k[k]["cells"]}
        own = {c: np.mean([pool["knockout", "donor", k, d, c, c]["drops"] for d in DRAWS]) for c in kept}
        mean_own = float(np.mean(list(own.values())))
        check(f"mean own-heads damage, k = {k}", mean_own, official_by_k[k]["te_jackknife"]["same_damage"])
        relative = [own[c] / mean_ld[c] for c in kept]
        out[k] = {"mean_own": mean_own, "relative_mean": float(np.mean(relative)),
                  "n_relative_at_least_1": sum(bool(x >= 1) for x in relative)}
    return out


def by_shared_heads(pool, kept, heads):
    """Item 6."""
    groups = {}
    for a, b in permutations(kept, 2):
        if a[1] == b[1] and a[0] != b[0]:
            for d in DRAWS:
                groups.setdefault(len(heads[a, d] & heads[b, d]), []).append(
                    [np.mean(pool["knockout", "donor", K, d, s, b]["drops"]) for s in (a, b)])
    out = {}
    for shared, values in sorted(groups.items()):
        cross, own = np.mean(values, axis=0)
        out[shared] = {"n_pairs": len(values), "te": float(cross / own), "cross_damage": float(cross),
                       "own_damage": float(own)}
    return out


def name_order(pool, kept, heads, official):
    """Item 7."""
    both = [w for w in WORDINGS if all((w, o) in kept for o in ORDERS)]
    # Draw 1 against draw 2, as in analyse.py, so that the value can stand beside its between-wordings one.
    overlap = np.mean([jaccard(heads[(w, o), 1], heads[(w, p), 2]) for w in both for o, p in permutations(ORDERS)])
    between = np.mean([np.mean([jaccard(heads[a, 1], heads[b, 2]) for a in kept if a[1] == b[1] and a[0] != b[0]])
                       for b in kept])
    saved = official["top_k_jaccard"]
    check("Jaccard between wordings", between, saved["between_wordings"])

    def mean_damage(w, sel, ev):
        return np.mean([pool["knockout", "donor", K, d, (w, sel), (w, ev)]["drops"] for d in DRAWS])

    parts = {}
    for sel, ev in permutations(ORDERS):
        cross = np.mean([mean_damage(w, sel, ev) for w in both])
        own = np.mean([mean_damage(w, ev, ev) for w in both])
        parts[f"{ORDERS[sel]} -> {ORDERS[ev]}"] = {"te": float(cross / own), "cross_damage": float(cross),
                                                   "own_damage": float(own)}
    together = sum(p["cross_damage"] for p in parts.values()) / sum(p["own_damage"] for p in parts.values())
    check("name-order TE", together, official["te_name_order"]["te"])
    return {"n_wordings": len(both), "jaccard_name_orders": float(overlap),
            "jaccard_between_wordings": saved["between_wordings"], "jaccard_same_wording": saved["same_wording"],
            "te": float(together), "directions": parts}


def describe(pool, official_by_k):
    official = official_by_k[K]
    kept = [(c["wording"], c["order"]) for c in official["cells"] if c["kept"]]
    kept = [c for c in CELLS if c in kept]
    drops = {(a, b): np.mean([pool["knockout", "donor", K, d, a, b]["drops"] for d in DRAWS], axis=0)
             for a in kept for b in kept if a[1] == b[1]}
    damage = {pair: x.mean() for pair, x in drops.items()}
    heads = {(c, d): frozenset(tuple(h) for h in pool["knockout", "donor", K, d, c, c]["heads"])
             for c in kept for d in DRAWS}
    own, by_k = own_and_random(pool, kept, damage, official), own_by_k(pool, kept, official_by_k)
    if by_k[K]["n_relative_at_least_1"] != own["n_cells_below_zero_after"]:
        raise SystemExit("check failed: the two counts of cells whose whole logit difference is removed differ")
    return {"n_kept_cells": len(kept), "top_sets": top_sets(kept, heads),
            "leave_one_out": leave_one_out(kept, drops, damage, official), "by_wording": by_wording(kept, damage),
            "directions": directions(kept, damage, official),
            "own_and_random": own, "own_by_k": by_k,
            "by_shared_heads": by_shared_heads(pool, kept, heads),
            "name_order": name_order(pool, kept, heads, official)}


# --- the Markdown file ---

def table(header, rows):
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(str(x) for x in row) + " |" for row in lines)


def cells_by_draw(found):
    return ", ".join(w if len(d) == 2 else f"{w} (draw {d[0]})" for w, d in found.items()) or "none"


def markdown(results, inputs):
    gpt, pythia = (results[m] for m in MODELS)
    both = (gpt, pythia)
    pair = ["GPT-2 small", "Pythia-160M"]
    out = [f"# Track 2: description of the full run ({LABEL})",
           f"Everything in this file is {LABEL}, unless a line says it is in plan.md. It was written after the primary "
           "result was known, has no decision rule and changes no conclusion. Donor replacement, k = 5 unless "
           "another k is given. Only kept "
           "cells count (lex8 with IO first is excluded in both models). Heads are written layer.head. IO first is "
           "ABBA, S first is BABA.",
           "Inputs (SHA-256):\n\n" + "\n".join(f"- `{path}`: {digest}" for path, digest in inputs.items())]

    out.append(f"## 1. Top-5 head sets ({LABEL})")
    sets = [r["top_sets"] for r in both]
    out.append(table(["", *pair], [
        ["selections (kept cells x 2 draws)", *(s["n_selections"] for s in sets)],
        ["distinct top-5 sets", *(s["n_distinct_sets"] for s in sets)],
        ["heads in every selection", *(", ".join(s["in_all"]) or "none" for s in sets)],
        ["some kept wording differs in its top 5", *("yes" if s["any_wording_differs"] else "no" for s in sets)]]))
    out.append("plan.md's rule for a narrow interval near 1 applies only if no kept wording differs from the others in "
               "its top 5. " + ("Wordings differ in both models, so it does not apply."
                                if all(s["any_wording_differs"] for s in sets) else "See the last row above."))
    for model, s in zip(pair, sets):
        out.append(f"### {model}\n\nSelections each head appears in, of {s['n_selections']}: "
                   + ", ".join(f"{h} ({n})" for h, n in s["head_counts"].items()) + ".")
        for order, o in s["orders"].items():
            out.append(f"**{ORDERS[order]}:** {o['n_distinct_sets']} distinct sets. The most common is "
                       f"{o['most_common_set']}, in {o['n_with_it']} of {o['n_selections']} selections: "
                       f"{cells_by_draw(o['sharing'])}.\n\n"
                       + table(["heads in (+) and out (-)", "wordings (both draws unless said)"],
                               [[diff, cells_by_draw(found)] for diff, found in o["differing"].items()]))

    loo = [r["leave_one_out"] for r in both]
    out.append(f"## 2. TE with one wording left out ({LABEL}; leaving out cl4 is in plan.md)")
    out.append(table(["left out as source and target", *pair],
                     [["none (the main TE)", *(f"{x['all']:.4f}" for x in loo)],
                      *([w, *(f"{x['without'][w]:.4f}" for x in loo)] for w in WORDINGS)]))
    out.append("No interval is given for TE without cl8: cl8 was found to be the outlier by looking at these results, "
               "so an interval computed after leaving it out would be too narrow by construction.")
    out.append("What the main interval in full_main.json is made of. The jackknife variance of log TE is the sum of "
               "the first two rows.")
    out.append(table(["", *pair], [
        ["variance from wordings", *(f"{x['variance']['wording']:.2e}" for x in loo)],
        ["variance from held-out prompts", *(f"{x['variance']['tuple']:.2e}" for x in loo)],
        ["share of the wording part that comes from leaving out cl8",
         *(f"{x['variance']['share_of_wording_part']['cl8']:.1%}" for x in loo)],
        ["TE, 95% interval: sampling of held-out prompts only; the wordings and the chosen heads held fixed",
         *("{:.4f} ({:.4f} to {:.4f})".format(x["all"], *x["interval_held_out_prompts_only"]) for x in loo)]]))
    out.append("The share is the squared distance of log TE without cl8 from the mean of the 16 leave-one-out values, "
               f"divided by the sum of all 16. The last row uses t with {BLOCKS - 1} degrees of freedom ({BLOCKS} "
               "blocks of prompts).")

    out.append(f"## 3. Each wording as source and as target ({LABEL})")
    out.append("As a source: damage of its heads on the other wordings, divided by those targets' own damage. As a "
               "target: damage of the other wordings' heads on it, divided by its own damage. Weighting as in plan.md: "
               "damage is averaged over sources and draws inside each evaluation cell (name order, target wording), "
               "then over the cells, which count equally. The value is the ratio of the two means.")
    out.append(table(["wording", *(f"{m}, as {role}" for m in pair for role in ("source", "target"))],
                     [[w, *(f"{r['by_wording'][w][role]:.3f}" for r in both for role in ("source", "target"))]
                      for w in WORDINGS]))

    ways = [r["directions"] for r in both]
    out.append(f"## 4. Single directions below {MARGIN:.2f} ({LABEL}; TE per direction is in plan.md)")
    out.append(table(["", *pair], [
        ["directions", *(d["n_directions"] for d in ways)],
        [f"TE below {MARGIN:.2f}", *(d["n_below"] for d in ways)],
        ["of these, cl8 is the target", *(d["n_cl8_target"] for d in ways)],
        ["of these, cl8 is the source", *(d["n_cl8_source"] for d in ways)],
        ["of these, without cl8", *(len(d["others"]) for d in ways)],
        ["lowest", *(f"{d['lowest']['source']} -> {d['lowest']['target']}, {d['lowest']['te']:.3f}" for d in ways)]]))
    for model, d in zip(pair, ways):
        out.append(f"{model}, below {MARGIN:.2f} without cl8 (source -> target, TE): "
                   + ("; ".join(f"{r['source']} -> {r['target']} {r['te']:.3f}" for r in d["others"]) or "none") + ".")

    own = [r["own_and_random"] for r in both]

    def at(key, digits=3):
        return [f"{x[key]['value']:.{digits}f} ({x[key]['cell']})" for x in own]

    out.append(f"## 5. Own-heads damage against random sets ({LABEL}; the random control is in plan.md)")
    out.append(table(["kept cells", *pair], [
        ["smallest own-heads damage", *at("own_min")],
        ["largest own-heads damage", *at("own_max")],
        ["largest damage of one random set", *at("random_largest")],
        ["random sets reaching their cell's own damage",
         *(f"{x['n_random_reaching_own']} of {x['n_random_sets']}" for x in own)],
        ["smallest (own damage - largest random set)", *at("smallest_margin")],
        ["smallest own damage / clean logit difference", *at("relative_min")],
        ["largest own damage / clean logit difference", *at("relative_max")],
        ["cells with mean logit difference below 0 after own knockout",
         *(f"{x['n_cells_below_zero_after']} of {x['n_cells']}" for x in own)]]))
    out.append("Own damage is the mean of both draws. For the count of random sets, each set is compared with the "
               "draw it was matched to, as analyse.py does. Against the mean of both draws the count is "
               + " and ".join(str(x["n_random_reaching_cell_mean"]) for x in own) + ".")

    by_k = [r["own_by_k"] for r in both]
    out.append(f"Own damage by k ({LABEL}). The ratio is own damage / clean mean logit difference, one value per kept "
               "cell. At 1 or more, the knockout removes the whole mean logit difference.")
    out.append(table(["kept cells", *pair], [
        *([f"mean ratio, k = {k}", *(f"{x[k]['relative_mean']:.3f}" for x in by_k)] for k in KS),
        *([f"cells with a ratio of at least 1, k = {k}",
           *(f"{x[k]['n_relative_at_least_1']} of {r['n_kept_cells']}" for x, r in zip(by_k, both))] for k in KS),
        ["mean own damage at k = 3 / mean own damage at k = 5",
         *(f"{x[3]['mean_own'] / x[5]['mean_own']:.3f}" for x in by_k)]]))

    shared = [r["by_shared_heads"] for r in both]
    out.append(f"## 6. TE by number of shared heads ({LABEL})")
    out.append("Ordered pairs of kept cells with the same name order and different wordings. Draw d of the source is "
               "compared with draw d of the target, so each pair of cells counts twice.")
    out.append(table(["shared heads of 5", *(f"{m}, {what}" for m in pair for what in ("pairs", "TE"))],
                     [[n, *(x for s in shared for x in ((s[n]["n_pairs"], f"{s[n]['te']:.3f}")
                                                       if n in s else (0, "-")))]
                      for n in sorted({n for s in shared for n in s})]))

    order = [r["name_order"] for r in both]
    out.append(f"## 7. Name order ({LABEL}; the TE across name order is in plan.md, its split is not)")
    out.append(table(["", *pair], [
        ["wordings kept in both orders", *(x["n_wordings"] for x in order)],
        ["top-5 Jaccard, same wording, other name order", *(f"{x['jaccard_name_orders']:.3f}" for x in order)],
        ["top-5 Jaccard, between wordings (full_main.json)",
         *(f"{x['jaccard_between_wordings']:.3f}" for x in order)],
        ["top-5 Jaccard, same wording, draw 1 and 2 (full_main.json)",
         *(f"{x['jaccard_same_wording']:.3f}" for x in order)],
        ["TE across name order, both directions", *(f"{x['te']:.3f}" for x in order)],
        *([f"TE, heads chosen {way.replace(' -> ', ', tested on ')}", *(f"{x['directions'][way]['te']:.3f}"
                                                                       for x in order)]
          for way in order[0]["directions"])]))
    out.append("All three Jaccard rows compare draw 1 with draw 2, the reading analyse.py uses.")
    return "\n\n".join(out) + "\n"


def main():
    with open(TRACK / "results/full_main.json", encoding="utf-8") as f:
        analysis = json.load(f)
    inputs = {}
    for path in [*RUNS, "results/full_main.json"]:
        with open(TRACK / path, "rb") as f:
            inputs[path] = hashlib.file_digest(f, "sha256").hexdigest()
    if not all(inputs[path] in analysis["runs_sha256"] for path in RUNS):
        raise SystemExit("check failed: full_main.json was made from other run files")
    official = {m: {r["k"]: r for r in analysis["results"] if (r["model"], r["ablation"]) == (m, "donor")}
                for m in MODELS}
    pools = read_pools([TRACK / path for path in RUNS])
    results = {model: describe(pools[model], official[model]) for model in MODELS}
    with open(TRACK / "results/explore_main.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump({"label": LABEL, "inputs_sha256": inputs, "k": K, "ablation": "donor", "results": results}, f,
                  indent=1, allow_nan=False)
    with open(TRACK / "results/explore_main.md", "w", encoding="utf-8", newline="\n") as f:
        f.write(markdown(results, inputs))
    print("all checks against full_main.json passed; wrote results/explore_main.json and results/explore_main.md")


if __name__ == "__main__":
    main()
