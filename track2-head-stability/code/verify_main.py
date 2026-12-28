"""Second, independent calculation of the study's main numbers, from the raw run files.

    python -B code/verify_main.py RUN.jsonl [MORE.jsonl ...] --against ANALYSIS.json

Prints both versions of each number and exits with 1 if any differs. The calculation was written from plan.md and the
record format of run_study.py before analyse.py was opened, and shares no code with it. Added after reading it: the
comparison table, and the row "Jaccard between, analyse.py reading".

Readings chosen where plan.md leaves a detail open:
- All files of one model must have equal settings, which include the machine and job, and are pooled. The knockout-only
  file therefore uses the clean runs of the donor file. A missing or repeated unit is an error.
- Exclusion looks at the clean held-out runs once. It is not repeated inside the jackknife.
- For a target cell, the source wordings are averaged first (both draws, equal weight), then the target cells, equally.
  Own damage is averaged over the same target cells. A target without a source is left out of both.
- Clause-level guard: the same two steps, using only pairs whose source or target is clause-level.
- Mean own and other-wording damage are the two means that make up TE.
- Tuple blocks: 20 consecutive runs of held-out tuples in file order (5 each at 100 tuples).
- Each jackknife variance is (n - 1) / n times the sum of squared distances from the mean of the n leave-one-out values
  of log TE. The two are added. The interval is centred on the log TE of all data, without bias correction. Only
  wordings that contribute to TE are deleted and counted for the degrees of freedom.
- Jaccard between wordings: every unordered pair of kept cells with the same name order counts equally, and is averaged
  over the four combinations of a draw of one with a draw of the other. Within: draw 1 against draw 2, per kept cell.
  analyse.py compares draw 1 of the source with draw 2 of the target, averaged as in TE. plan.md allows both, so the
  two versions can differ when the draws chose different heads. The extra row shows whether that is the only reason.
"""
import argparse
import hashlib
import json
import math
import sys
from itertools import combinations

import numpy as np
from scipy import stats

DRAWS, KS, HEADS_PER_LAYER, BLOCKS, MARGIN = (1, 2), (3, 5, 10), 12, 20, 0.90
MIN_ACCURACY, MIN_LD = 0.80, 1.0
MIN_WORDINGS = 12  # contributing wordings needed for a decision
WORDINGS = [f"lex{i}" for i in range(1, 9)] + [f"cl{i}" for i in range(1, 9)]
CELLS = [(w, o) for w in WORDINGS for o in ("ABBA", "BABA")]


# --- reading ---

class Pool(dict):
    """Records by key. A missing one ends the program."""
    def __missing__(self, key):
        raise SystemExit(f"no finished unit holds {key}")


def read_file(path):
    """(meta record, records of the finished units)."""
    meta, waiting, finished = None, {}, []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                break  # cut off by a crash
            if r["type"] == "meta":
                meta = r
            elif r["type"] == "cell_done":
                unit = waiting.pop(r["cell"], [])
                if len(unit) == r["records"]:
                    finished += unit
            elif "cell" in r:
                waiting.setdefault(r["cell"], []).append(r)
    return meta, finished


def read_pools(paths):
    """{model: {record key: record}}"""
    pools, settings = {}, {}
    for path in paths:
        meta, records = read_file(path)
        model = meta["settings"]["model"]
        if settings.setdefault(model, meta["settings"]) != meta["settings"]:
            raise SystemExit(f"{path}: {model} was run on another machine, in another job or with other settings")
        pool = pools.setdefault(model, Pool())
        for r in records:
            if r["type"] == "clean":
                key = ("clean", r["wording"], r["order"])
            elif r["type"] == "knockout":
                key = ("knockout", r["ablation"], r["k"], r["draw"], (r["sel_wording"], r["sel_order"]),
                       (r["eval_wording"], r["eval_order"]))
            else:
                key = (r["type"], r["ablation"], (r["wording"], r["order"]), r["draw"], r.get("set"))
            if key in pool:
                raise SystemExit(f"{path}: {key} is there twice")
            pool[key] = r
    return pools


# --- transfer efficiency ---

def clause(cell):
    return cell[0].startswith("cl")


def clause_pair(a, b):
    return clause(a) or clause(b)


def sources_of(b, kept, allowed=None):
    return [a for a in kept if a[1] == b[1] and a[0] != b[0] and (allowed is None or allowed(a, b))]


def cross_and_own(damage, kept, allowed=None):
    """Numerator and denominator of TE. damage[a, b] is the mean over draws and tuples."""
    cross, own = [], []
    for b in kept:
        sources = sources_of(b, kept, allowed)
        if sources:
            cross.append(np.mean([damage[a, b] for a in sources]))
            own.append(damage[b, b])
    return (np.mean(cross), np.mean(own)) if own else (np.nan, np.nan)


def te_of(cross, own):
    return cross / own if own > 0 else np.nan


def jackknife_interval(drops, damage, kept):
    """95% interval for TE, or None if total or resampled damage is not positive. drops[a, b]: one value per tuple."""
    wordings = sorted({b[0] for b in kept if sources_of(b, kept)})
    if len(wordings) < 3:
        return None
    without_wording = [cross_and_own(damage, [c for c in kept if c[0] != w]) for w in wordings]
    without_block = []
    n_tuples = len(next(iter(drops.values())))
    if n_tuples < BLOCKS:
        raise SystemExit(f"{n_tuples} held-out tuples cannot fill {BLOCKS} blocks")
    for block in np.array_split(np.arange(n_tuples), BLOCKS):
        rest = np.setdiff1d(np.arange(n_tuples), block)
        without_block.append(cross_and_own({pair: x[rest].mean() for pair, x in drops.items()}, kept))
    full = cross_and_own(damage, kept)
    if not all(x > 0 for pair in [full, *without_wording, *without_block] for x in pair):
        return None
    variance = 0.0
    for left_out in (without_wording, without_block):
        logs = np.array([np.log(cross / own) for cross, own in left_out])
        variance += (len(logs) - 1) / len(logs) * np.sum((logs - logs.mean()) ** 2)
    half = stats.t.ppf(0.975, len(wordings) - 1) * np.sqrt(variance)
    centre = np.log(full[0] / full[1])
    return np.exp(centre - half), np.exp(centre + half)


def decide(interval, te_clause, n_wordings):
    if n_wordings < MIN_WORDINGS:
        return "descriptive only"
    if interval is None:
        return "undefined"
    if interval[1] < MARGIN:
        return "below"
    if interval[0] > MARGIN:
        return "above" if te_clause >= MARGIN else "withheld"  # an undefined (nan) te_clause also withholds
    return "inconclusive"


# --- one model ---

def drops_for(pool, ablation, k, kept):
    """{(source, target): drops per held-out tuple, averaged over draws}, same name order only."""
    return {(a, b): np.mean([pool["knockout", ablation, k, d, a, b]["drops"] for d in DRAWS], axis=0)
            for a in kept for b in kept if a[1] == b[1]}


def top(scores, k):
    ranked = sorted((-s, *divmod(i, HEADS_PER_LAYER)) for i, s in enumerate(scores))
    return [[layer, head] for _, layer, head in ranked[:k]]


def wrong_heads(pool):
    """(checked, wrong) knockout records, against the top k of the saved mean scores."""
    records = [r for key, r in pool.items() if key[0] == "knockout"]
    wrong = 0
    for r in records:
        scores = pool["scores", r["ablation"], (r["sel_wording"], r["sel_order"]), r["draw"], None]["mean_scores"]
        wrong += r["heads"] != top(scores, r["k"])
    return len(records), wrong


def jaccard(a, b):
    return len(a & b) / len(a | b)


def calculate(pool):
    """All numbers of one model."""
    accuracy, mean_ld = {}, {}
    for cell in CELLS:
        ld = np.array(pool["clean", *cell]["ld"])
        accuracy[cell], mean_ld[cell] = np.mean(ld > 0), ld.mean()
    kept = [c for c in CELLS if accuracy[c] >= MIN_ACCURACY and mean_ld[c] >= MIN_LD]
    out = {"accuracy": accuracy, "mean_ld": mean_ld, "kept": kept,
           "n_wordings": len({b[0] for b in kept if sources_of(b, kept)})}

    drops = drops_for(pool, "donor", 5, kept)
    damage = {pair: x.mean() for pair, x in drops.items()}
    out["cross"], out["own"] = cross_and_own(damage, kept)
    out["te_clause"] = te_of(*cross_and_own(damage, kept, clause_pair))
    out["interval"] = jackknife_interval(drops, damage, kept)
    out["decision"] = decide(out["interval"], out["te_clause"], out["n_wordings"])

    out["te"] = {}
    for ablation in sorted({key[1] for key in pool if key[0] == "knockout"}):
        for k in KS:
            means = {pair: x.mean() for pair, x in drops_for(pool, ablation, k, kept).items()}
            out["te"][ablation, k] = te_of(*cross_and_own(means, kept))

    random_sets = [np.mean(r["drops"]) for key, r in pool.items()
                   if key[0] == "random" and key[1] == "donor" and key[2] in kept]
    if len(random_sets) != 20 * len(kept):
        raise SystemExit(f"{len(random_sets)} random sets for {len(kept)} kept cells, 20 each expected")
    out["random"] = np.mean(random_sets)

    heads = {(c, d): {tuple(h) for h in pool["knockout", "donor", 5, d, c, c]["heads"]} for c in kept for d in DRAWS}
    out["identical"] = sum(heads[c, 1] == heads[c, 2] for c in kept)
    out["jaccard_within"] = np.mean([jaccard(heads[c, 1], heads[c, 2]) for c in kept])
    out["jaccard_between"] = np.mean([np.mean([jaccard(heads[a, d], heads[b, e]) for d in DRAWS for e in DRAWS])
                                      for a, b in combinations(kept, 2) if a[1] == b[1]])
    out["jaccard_between_1_2"] = np.mean([np.mean([jaccard(heads[a, 1], heads[b, 2]) for a in sources_of(b, kept)])
                                          for b in kept if sources_of(b, kept)])
    out["heads_checked"], out["heads_wrong"] = wrong_heads(pool)
    return out


# --- comparison ---

def rows_for(mine, official):
    """(quantity, mine, official) for one model. official: {(k, ablation): entry of the JSON file}."""
    main = official[5, "donor"]
    te, noise, overlap = main["te_jackknife"], main["same_wording_noise"], main["top_k_jaccard"]
    lo, hi = mine["interval"] or (None, None)
    cells = {(c["wording"], c["order"]): c for c in main["cells"]}
    yield "decision", mine["decision"], te["decision"]
    yield "TE, k=5, donor", mine["te"]["donor", 5], te["te"]
    yield "95% interval, low", lo, te["lo"]
    yield "95% interval, high", hi, te["hi"]
    yield "TE, pairs with a clause-level wording", mine["te_clause"], main["te_involving_clause"]["te"]
    yield "own-heads damage", mine["own"], te["same_damage"]
    yield "damage, heads of other wordings", mine["cross"], te["cross_damage"]
    yield "random-set damage", mine["random"], main["random_control"].get("random_mean")
    yield "wordings that contribute", mine["n_wordings"], te["n_wordings"]
    yield "kept cells", len(mine["kept"]), sum(c["kept"] for c in main["cells"])
    yield "kept cells, same heads in both draws", mine["identical"], noise.get("cells_with_identical_heads")
    yield "Jaccard within a wording", mine["jaccard_within"], overlap.get("same_wording")
    yield "Jaccard between wordings", mine["jaccard_between"], overlap.get("between_wordings")
    yield "Jaccard between, analyse.py reading", mine["jaccard_between_1_2"], overlap.get("between_wordings")
    for k, ablation in sorted({(k, a) for a, k in mine["te"]} | official.keys(), key=lambda x: (x[1], x[0])):
        if (k, ablation) != (5, "donor"):
            entry = official.get((k, ablation), {"te_jackknife": {"te": "absent"}})
            yield f"TE, k={k}, {ablation}", mine["te"].get((ablation, k), "absent"), entry["te_jackknife"]["te"]
    yield f"wrong heads in {mine['heads_checked']} knockout records", mine["heads_wrong"], 0  # 0 is the expected value
    for cell in CELLS:
        name = "/".join(cell)
        yield f"{name} kept", str(cell in mine["kept"]), str(cells[cell]["kept"])
        yield f"{name} accuracy", mine["accuracy"][cell], cells[cell]["accuracy"]
        yield f"{name} mean logit difference", mine["mean_ld"][cell], cells[cell]["mean_ld"]


def compare(mine, official):
    """(difference, whether they agree). An undefined value is nan or None and agrees only with another one."""
    if isinstance(mine, str) or isinstance(official, str):
        return None, mine == official
    a, b = (math.nan if x is None else float(x) for x in (mine, official))
    if math.isnan(a) or math.isnan(b):
        return None, math.isnan(a) and math.isnan(b)
    return a - b, math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


def show(x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "undefined"
    return f"{x:.10g}" if isinstance(x, float) else str(x)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("runs", nargs="+")
    p.add_argument("--against", required=True, help="the JSON file written by analyse.py")
    a = p.parse_args()
    with open(a.against, encoding="utf-8") as f:
        analysis = json.load(f)
    hashes = []
    for path in a.runs:
        with open(path, "rb") as f:
            hashes.append(hashlib.file_digest(f, "sha256").hexdigest())
    if sorted(hashes) != sorted(analysis["runs_sha256"]):
        raise SystemExit("the JSON file was made from other run files")
    official = {}
    for r in analysis["results"]:
        official.setdefault(r["model"], {})[r["k"], r["ablation"]] = r
    mine = {model: calculate(pool) for model, pool in read_pools(a.runs).items()}
    if mine.keys() != official.keys():
        raise SystemExit(f"models in the run files: {sorted(mine)}, models in the JSON file: {sorted(official)}")

    compared, wrong = 0, []
    print(f"{'quantity':<42} {'mine':>16} {'official':>16} {'difference':>11}")
    for model in sorted(mine):
        print(f"\n{model}")
        for name, x, y in rows_for(mine[model], official[model]):
            gap, same = compare(x, y)
            compared += 1
            wrong += [] if same else [f"{model}: {name}"]
            print(f"{name:<42} {show(x):>16} {show(y):>16} {'' if gap is None else format(gap, '.1e'):>11}"
                  f"  {'OK' if same else 'DIFFERS'}")
    print(f"\n{compared} compared, {len(wrong)} differ", *wrong, sep="\n  ")
    sys.exit(1 if wrong else 0)


if __name__ == "__main__":
    main()
