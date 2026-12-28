"""Transfer efficiency (TE) of attention heads across prompt wordings, with 95% intervals.

    python analyse.py RUN.jsonl [RUN2.jsonl ...] --out ../results/NAME.json

The settings are the constants below, as fixed in plan.md. The options that change them work for the synthetic model
only.

D(A, d -> B) is the mean drop in logit difference on held-out prompts of wording B when the top-k heads selected on
wording A, discovery draw d, are knocked out. TE is mean D(A, d -> B) over A != B, divided by mean D(B, d -> B).

Pass every file of a run that was stopped and resumed, and the donor file along with any other ablation, because clean
units are saved only once. Only finished units count, and the analysis is refused while any unit is missing.

Array conventions
  by_tuple  [..., O, A, B, T]  drops averaged over draws: name order, selected on, evaluated on, held-out tuple
  cells     [..., O, A, B]     the same, averaged over tuples
  weights   [..., O, W]        0 for an excluded cell, 1 for a kept cell, or bootstrap copy counts
"""
import argparse
import hashlib
import json
import sys
from itertools import combinations, product
from pathlib import Path

import numpy as np
from scipy import stats as st

MARGIN = 0.90
MIN_ACCURACY, MIN_LD = 0.80, 1.0  # plan.md: a cell below either limit is excluded
N_BLOCKS, N_BOOT, SEED = 20, 10_000, 0  # plan.md: held-out tuple blocks, bootstrap resamples, bootstrap seed
ANALYSIS = {"min_accuracy": MIN_ACCURACY, "min_ld": MIN_LD, "n_boot": N_BOOT, "seed": SEED}
PLANNED = {"n_discovery": 100, "n_heldout": 100, "seed": 0}  # plan.md: run settings. Twin of PLANNED in run_study.py.
SYNTHETIC = "synthetic"  # the only model that other settings are allowed for: random weights cannot do the task
MIN_WORDINGS = 12  # plan.md: with fewer wordings contributing to TE, a model is reported as descriptive only
PRIMARY = (5, "donor")  # plan.md: the decision rule covers only this k and ablation
LEXICAL, CLAUSE = (tuple(f"{group}{i}" for i in range(1, 9)) for group in ("lex", "cl"))
CELLS = tuple(product(LEXICAL + CLAUSE, ("ABBA", "BABA")))
# The only settings that may differ, and only between models. "machine" holds the CPU model and the hosted job id, so
# units from two jobs or two CPUs are never merged for one model.
MODEL_SETTINGS = ("model", "revision", "weights_sha256", "machine")


def _other(n):
    """Default pairs: every source except the evaluation cell itself."""
    return ~np.eye(n, dtype=bool)


def clause_pairs(wordings):
    """Pairs [A, B] in which the source, the target or both are clause-level."""
    clause = np.isin(wordings, CLAUSE)
    return _other(len(wordings)) & (clause[:, None] | clause)


def te_parts(cells, weights, pairs=None):
    """Mean cross-wording and mean same-wording damage, over the same evaluation cells with the same weights.

    Each evaluation cell averages over its own available sources first, so every cell counts equally in both means
    however many sources were excluded. A cell with no other source left is dropped from both.
    pairs [A, B] marks the cross-wording pairs to use; default all A != B. The diagonal is never one of them, so two
    bootstrap copies of one wording never form an A != B pair.
    Returns NaN when no cell is left; callers turn that into an explicit status.
    """
    pairs = _other(cells.shape[-1]) if pairs is None else pairs
    same = np.einsum("...bb->...b", cells)
    sources = weights @ pairs.astype(float)
    usable = sources > 0
    cross_sum = np.einsum("...ab,...a->...b", cells * pairs, weights)
    cross = np.where(usable, cross_sum / np.where(usable, sources, 1), 0)
    counted = np.where(usable, weights, 0)
    total = counted.sum((-2, -1))
    with np.errstate(invalid="ignore"):
        return (counted * cross).sum((-2, -1)) / total, (counted * same).sum((-2, -1)) / total


def contributing(weights, pairs=None):
    """Zero the cells that are in no usable pair, as source or target, so they do not inflate the count of wordings."""
    pairs = (_other(weights.shape[-1]) if pairs is None else pairs).astype(float)
    return np.where((weights @ pairs > 0) | (weights @ pairs.T > 0), weights, 0)


def _leave_one_out(weights, wording_axis):
    """The contributing wordings, and one copy of weights [O, W] for each with that wording removed as source and as
    target."""
    used = np.flatnonzero(weights.sum(1 - wording_axis))
    keep = used[:, None] != np.arange(weights.shape[wording_axis])
    return used, weights * (keep[:, None, :] if wording_axis == 1 else keep[:, :, None])


def _jackknife_var(replicates):
    n = replicates.shape[-1]
    return (n - 1) / n * ((replicates - replicates.mean(-1, keepdims=True)) ** 2).sum(-1)


def _log_ratio(num, den):
    ok = (num > 0) & (den > 0)
    return np.where(ok, np.log(np.where(ok, num, 1) / np.where(ok, den, 1)), np.nan)


def jackknife(by_tuple, weights, wording_axis=1, n_blocks=N_BLOCKS, conf=0.95, pairs=None, strata=None):
    """The primary interval: jackknife on log TE. Accepts leading batch dimensions on by_tuple.

    Variance = delete-one-wording + delete-block over held-out tuples, with t on (wordings - 1) degrees of freedom.
    Held-out tuples are shared by all cells, so they need their own part. Discovery tuples are drawn separately for
    every wording, name order and draw, so their noise belongs to the wording they were drawn for and is in the
    wording part.
    The wording part also holds the held-out noise that is specific to a wording, so adding the tuple part counts that
    piece twice. This errs towards a wider interval, which is the safer direction.
    strata lists groups of wording indices that play different roles (sources from one group, targets from another).
    Each group then gives its own delete-one variance, and the smallest one sets the degrees of freedom.
    Any replicate with a non-positive numerator or denominator makes the limits NaN; summarise() reports it.
    """
    weights = contributing(np.asarray(weights, float), pairs)
    used, loo = _leave_one_out(weights, wording_axis)
    groups = [np.isin(used, s) for s in (strata or [used])]
    df = min(int(g.sum()) for g in groups) - 1
    n_wordings, n_tuples = len(used), by_tuple.shape[-1]
    cells = by_tuple.mean(-1)
    num, den = te_parts(cells, weights, pairs)
    log_te = _log_ratio(num, den)

    if df < 2:
        nan = np.full(np.shape(log_te), np.nan)
        return {"num": num, "den": den, "lo": nan, "hi": nan, "se_wording": nan, "se_tuple": nan,
                "n_wordings": n_wordings, "df": df}

    replicates = _log_ratio(*te_parts(cells[..., None, :, :, :], loo, pairs))
    var_wording = sum(_jackknife_var(replicates[..., g]) for g in groups)
    blocks = np.array_split(np.arange(n_tuples), min(n_blocks, n_tuples))
    total = by_tuple.sum(-1)
    without = np.stack([(total - by_tuple[..., b].sum(-1)) / (n_tuples - len(b)) for b in blocks], axis=-4)
    var_tuple = _jackknife_var(_log_ratio(*te_parts(without, weights, pairs)))

    half = st.t.ppf((1 + conf) / 2, df) * np.sqrt(var_wording + var_tuple)
    return {"num": num, "den": den, "lo": np.exp(log_te - half), "hi": np.exp(log_te + half),
            "se_wording": np.sqrt(var_wording), "se_tuple": np.sqrt(var_tuple), "n_wordings": n_wordings,
            "df": df}


def _resample_counts(rng, n_boot, n):
    """How often each of n units appears in each of n_boot resamples of size n."""
    index = rng.integers(0, n, (n_boot, n)) + n * np.arange(n_boot)[:, None]
    return np.bincount(index.ravel(), minlength=n_boot * n).reshape(n_boot, n)


def bootstrap(by_tuple, weights, rng, n_boot=N_BOOT, conf=0.95):
    """The reported check on the jackknife: percentile bootstrap that resamples wordings and tuples together, for one
    data set.

    A resampled wording brings both name orders. A replicate without a usable ratio (non-positive denominator, or only
    one distinct wording drawn) counts as beyond both limits, so more than 2.5% of them give an unbounded interval.
    """
    weights = contributing(np.asarray(weights, float))
    used = np.flatnonzero(weights.sum(0))
    num, den = te_parts(by_tuple.mean(-1), weights)
    if len(used) < 3:
        return {"num": num, "den": den, "lo": np.nan, "hi": np.nan, "n_wordings": len(used), "bad_replicates": n_boot}
    n_tuples = by_tuple.shape[-1]
    copies = np.zeros((n_boot, weights.shape[1]))
    copies[:, used] = _resample_counts(rng, n_boot, len(used))
    tuple_copies = _resample_counts(rng, n_boot, n_tuples) / n_tuples
    cells = (tuple_copies @ by_tuple.reshape(-1, n_tuples).T).reshape((n_boot,) + by_tuple.shape[:-1])
    b_num, b_den = te_parts(cells, weights * copies[:, None, :])
    ok = b_den > 0
    ratio = b_num / np.where(ok, b_den, 1)
    lo = np.quantile(np.where(ok, ratio, -np.inf), (1 - conf) / 2, method="lower")
    hi = np.quantile(np.where(ok, ratio, np.inf), (1 + conf) / 2, method="higher")
    return {"num": num, "den": den, "lo": lo, "hi": hi, "n_wordings": len(used), "bad_replicates": int((~ok).sum())}


def decide(lo, hi, te_clause, margin=MARGIN):
    """Elementwise decision. Undefined or unbounded limits can never give a verdict.

    te_clause is the point value of TE over clause_pairs(). plan.md: "above" is withheld when it is below the margin or
    undefined (NaN). It changes no other decision.
    """
    finite = np.isfinite(lo) & np.isfinite(hi)
    above = finite & (lo > margin)
    return np.select([finite & (hi < margin), above & (te_clause >= margin), above, finite],
                     ["below", "above", "withheld", "inconclusive"], "undefined")


def point_te(num, den):
    """TE without an interval, elementwise. NaN when the denominator is not positive."""
    ok = den > 0
    return np.where(ok, num / np.where(ok, den, 1), np.nan)


def _num(x):
    """JSON number, or None for NaN and infinity. Every None from an interval comes with a status."""
    return float(x) if np.isfinite(x) else None


def summarise(r):
    """Plain dict for one interval, with the reason whenever TE or its limits are missing."""
    if not np.isfinite(r["den"]):
        status = "undefined: no evaluation cell has another wording or order to compare with"
    elif r["den"] <= 0:
        status = "undefined: mean same-source damage (the denominator) is zero or negative"
    elif r.get("df", r["n_wordings"] - 1) < 2:
        status = "no interval: fewer than 3 wordings contribute (counted per group when two groups are compared)"
    elif not (np.isfinite(r["lo"]) and np.isfinite(r["hi"])):
        status = "no interval: resampled numerators or denominators were zero or negative"
    else:
        status = "ok"
    out = {"te": _num(r["num"] / r["den"]) if r["den"] > 0 else None, "lo": _num(r["lo"]), "hi": _num(r["hi"]),
           "status": status, "cross_damage": _num(r["num"]), "same_damage": _num(r["den"]),
           "n_wordings": r["n_wordings"]}
    out.update({f"{k}_log": _num(r[k]) for k in ("se_wording", "se_tuple") if k in r})
    out.update({k: r[k] for k in ("df", "bad_replicates") if k in r})
    return out


def descriptive(r):
    """summarise() for everything except the primary interval: the 0.90 decision rule does not apply to it."""
    return {"label": "descriptive", **summarise(r)}


def decided(r, te_clause, margin=MARGIN):
    """summarise() with the decision, for the jackknife interval of the primary metric only.

    r["n_wordings"] leaves out a wording that has no other kept wording in the same name order to be compared with. It
    can be lower than n_wordings_remaining in the output, which counts the wordings kept in at least one name order.
    """
    enough = r["n_wordings"] >= MIN_WORDINGS
    decision = str(decide(r["lo"], r["hi"], te_clause, margin)) if enough else "descriptive only"
    return {"decision": decision, **summarise(r)}


def te_variants(within, valid, wordings, n_blocks=N_BLOCKS):
    """TE inside and between the wording groups, and without cl4.

    A group holds 8 wordings at most, so these intervals rest on 7 degrees of freedom or fewer.
    """
    groups = {"lexical": LEXICAL, "clause": CLAUSE}
    index = {name: np.flatnonzero(np.isin(wordings, group)) for name, group in groups.items()}
    if sum(map(len, index.values())) != len(wordings):
        raise ValueError(f"a wording is in neither group: {wordings}")
    out = {}
    for source, target in product(index, index):
        pairs = _other(len(wordings))
        pairs &= np.isin(np.arange(len(wordings)), index[source])[:, None]
        pairs &= np.isin(np.arange(len(wordings)), index[target])
        strata = [index[source]] if source == target else [index[source], index[target]]
        name = f"te_within_{source}" if source == target else f"te_{source}_to_{target}"
        out[name] = descriptive(jackknife(within, valid, n_blocks=n_blocks, pairs=pairs, strata=strata))
    out["te_without_cl4"] = descriptive(jackknife(within, valid & (np.array(wordings) != "cl4"), n_blocks=n_blocks))
    return out


def te_involving_clause(within, valid, wordings):
    """Point value of TE over clause_pairs(): the guard on the decision "above"."""
    num, den = te_parts(within.mean(-1), valid.astype(float), clause_pairs(wordings))
    te = _num(point_te(num, den))
    return {"label": "descriptive", "te": te, "cross_damage": _num(num), "same_damage": _num(den),
            "status": "ok" if te is not None else "undefined: no usable pair, or same-source damage not positive"}


def direction_te(group):
    """(TE = D(A -> B) / D(B -> B), target's own damage, name orders used), all [source, target], from the cell means.

    The cell means are already averaged over draws. Both damages are averaged over the name orders in which A and B are
    kept, before dividing. The diagonal is 1 by construction and carries no information.
    """
    cells = np.array(group["cell_means_order_sel_eval"], float)  # [order, source, target], null becomes NaN
    used = np.isfinite(cells)
    orders = used.sum(0)
    own = np.broadcast_to(np.einsum("obb->ob", cells)[:, None], cells.shape)
    cross, own = (np.where(used, x, 0).sum(0) / np.maximum(orders, 1) for x in (cells, own))
    return point_te(cross, own), own, orders


def lowest_direction(group):
    """The single direction A -> B with the lowest TE. Directions with an undefined TE cannot be the lowest."""
    te, own, orders = direction_te(group)
    te = np.where(_other(len(te)) & np.isfinite(te), te, np.inf)
    a, b = np.unravel_index(te.argmin(), te.shape)
    if not np.isfinite(te[a, b]):
        return {"status": "undefined: no direction has a defined TE"}
    return {"status": "ok", "source": group["wordings"][a], "target": group["wordings"][b], "te": float(te[a, b]),
            "target_own_damage": float(own[a, b]), "n_orders": int(orders[a, b])}


def random_control(randoms, same, valid, wordings, orders, model, k, ablation, n_t):
    """Damage from layer-matched random head sets against the cell's own heads. same is [O, W, draw].

    Each random set is compared with the own heads of the draw it was matched to. Excluded cells are listed too, but
    they are left out of the overall means.
    """
    sets = {}
    for (m, kk, abl, w, o, d, i), values in randoms.items():
        if (m, kk, abl) != (model, k, ablation):
            continue
        where = f"random heads, {model}, k={k}, {ablation}, {w}/{o}/draw {d}, set {i}"
        if w not in wordings or o not in orders or d not in (1, 2):
            raise ValueError(f"record does not match the design: {where}")
        if values.shape != (n_t,) or not np.isfinite(values).all():
            raise ValueError(f"drops have the wrong length or are not finite: {where}")
        sets.setdefault((orders.index(o), wordings.index(w)), []).append((d, values.mean()))
    if not sets:
        return {"status": "not run: no random-head records for this k and ablation"}
    if len({len(x) for x in sets.values()}) != 1 or any((o, b) not in sets for o, b in np.argwhere(valid)):
        raise ValueError(f"{model}, k={k}, {ablation}: random-head records are incomplete")
    rows = []
    for (o, b), found in sorted(sets.items()):
        damage, own = np.array([x for _, x in found]), same[o, b]
        rows.append({"wording": wordings[b], "order": orders[o], "kept": bool(valid[o, b]),
                     "own_heads": float(own.mean()), "random_mean": float(damage.mean()),
                     "random_min": float(damage.min()), "random_max": float(damage.max()), "n_sets": len(found),
                     "sets_at_least_own": int(sum(x >= own[d - 1] for d, x in found))})
    kept = [r for r in rows if r["kept"]]
    if not kept:
        return {"status": "undefined: no valid cells", "cells": rows}
    own, random = (float(np.mean([r[key] for r in kept])) for key in ("own_heads", "random_mean"))
    return {"status": "ok" if own > 0 else "ratio undefined: mean own-heads damage is zero or negative",
            "own_heads": own, "random_mean": random, "random_over_own": random / own if own > 0 else None,
            "cells": rows}


def same_wording_noise(same, valid, heads):
    """Spread between D(B, 1 -> B) and D(B, 2 -> B). same is [O, W, draw]; heads maps (order, wording, draw) to a set.

    This is the noise size to quote. A "same-wording TE" is not reported on purpose: averaged over both directions,
    draw 1 over draw 2 and draw 2 over draw 1 share numerator and denominator, so that ratio is 1 by construction and
    estimates nothing.
    """
    diff = (same[..., 0] - same[..., 1])[valid]
    if diff.size == 0:
        return {"status": "undefined: no valid cells"}
    level = same[valid].mean()
    out = {"status": "ok", "n_cells": int(diff.size), "mean_abs_difference": float(np.abs(diff).mean()),
           "sd_one_draw": float(np.sqrt((diff ** 2).mean() / 2)), "mean_damage": float(level),
           "cells_with_identical_heads": int(sum(heads[o, b, 0] == heads[o, b, 1] for o, b in np.argwhere(valid)))}
    if level > 0:
        out["mean_abs_difference_relative"] = out["mean_abs_difference"] / out["mean_damage"]
        out["sd_one_draw_relative"] = out["sd_one_draw"] / out["mean_damage"]
    else:
        out["status"] = "relative size undefined: mean same-wording damage is zero or negative"
    return out


def similarity(sim, valid, conf=0.95):
    """Between-wording similarity against its same-wording ceiling.

    sim[O, A, B] compares A draw 1 with B draw 2. Discovery tuples are drawn separately for every cell and draw, so any
    draw pair would be a fair comparison between wordings. The cross-draw pair is used because the same-wording value
    has to be draw 1 against draw 2, and one matrix then holds both. Its diagonal is the ceiling.
    The interval removes one wording at a time together with its discovery tuples, so it covers both.
    """
    if not np.isfinite(sim[valid[:, :, None] & valid[:, None, :]]).all():
        return {"status": "undefined: a similarity is not finite (constant scores?)"}
    weights = contributing(valid.astype(float))
    _, loo = _leave_one_out(weights, 1)
    if len(loo) < 3:
        return {"status": "no interval: fewer than 3 wordings contribute"}
    sim = np.nan_to_num(sim)
    cross, same = te_parts(sim, weights)
    loo_cross, loo_same = te_parts(sim[None], loo)
    half = st.t.ppf((1 + conf) / 2, len(loo) - 1) * np.sqrt(_jackknife_var(loo_cross - loo_same))
    gap = cross - same
    return {"status": "ok", "between_wordings": float(cross), "same_wording": float(same), "difference": float(gap),
            "difference_lo": float(gap - half), "difference_hi": float(gap + half), "n_wordings": len(loo)}


def _store(table, key, value):
    if key in table:
        raise ValueError(f"duplicate record for {key}")
    table[key] = value


def _parsed_lines(path):
    """Records up to the first line that is not valid JSON. Twin of _parsed_lines() in run_study.py."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                return


def finished_units(path):
    """(unit id, its records) for each finished unit of one run file.

    Twin of complete_units() in run_study.py, which cannot be imported here because it loads torch. Keep the two rules
    the same: a unit counts only if a cell_done record follows it and gives the right number of records.
    """
    pending = {}
    for record in _parsed_lines(path):
        if record["type"] == "cell_done":
            records = pending.pop(record["cell"], [])
            if len(records) == record["records"]:
                yield record["cell"], records
        elif "cell" in record:
            pending.setdefault(record["cell"], []).append(record)


def expected_units(model, ablation):
    """Unit ids of the whole grid for one model and ablation. Twin of Runner._unit() and run_full() in run_study.py."""
    for w, o in CELLS:
        cell = f"{model}|{w}|{o}"
        yield f"clean|{cell}"
        yield from (f"scores|{cell}|{ablation}|draw{d}" for d in (1, 2))
        yield from (f"{stage}|{cell}|{ablation}" for stage in ("knockout", "random"))


def _refuse_mixed(metas):
    """metas maps each path to its meta record. Files of two models may differ in MODEL_SETTINGS only."""
    fixed = {name: {"plan": m["plan"]["sha256"], "run seed": m["seed"], **m["settings"]} for name, m in metas.items()}
    for (name, a), (other, b) in combinations(fixed.items(), 2):
        allowed = MODEL_SETTINGS if a["model"] != b["model"] else ()
        differs = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k) and k not in allowed)
        if differs:
            raise ValueError(f"{name} and {other} must not be mixed: different {', '.join(differs)}")


def _refuse_unplanned(path, meta, overrides):
    """Refuse a run made under another plan than the one frozen in its track folder, and unplanned settings."""
    frozen = path.resolve().parents[1] / "plan.frozen.json"
    if not frozen.is_file():
        raise ValueError(f"{path.name}: no plan.frozen.json in the track folder {frozen.parent}")
    if meta["plan"]["sha256"] != json.loads(frozen.read_text(encoding="utf-8"))["sha256"]:
        raise ValueError(f"{path.name}: made under another plan than the plan.frozen.json in its track folder")
    settings = meta["settings"]
    if settings["model"] == SYNTHETIC:
        return
    if overrides:
        raise ValueError(f"{path.name}: {', '.join(overrides)} cannot be changed for {settings['model']}")
    differs = [f"{k} = {settings.get(k)}, planned {v}" for k, v in PLANNED.items() if settings.get(k) != v]
    if differs:
        raise ValueError(f"{path.name}: settings differ from plan.md: {'; '.join(differs)}")


def load(paths, overrides=()):
    """Tables of the finished units in one or more run files that together hold the whole grid.

    overrides names the analysis settings that were changed. Raises ValueError for a run that is not "full", another
    plan or unplanned settings, files that do not belong together, a unit finished twice, and missing units.
    """
    metas = {}
    for path in paths:
        metas[path] = next(_parsed_lines(path), {})
        # PROTOCOL.md: the main result must not be computed before the plan is frozen. RunLog only writes a "full"
        # run under a frozen plan. This is checked for all files before anything beyond the first line is read.
        if metas[path].get("kind") != "full":
            raise ValueError(f"{path.name}: only a 'full' run under the frozen plan may be analysed")
    for path, meta in metas.items():
        _refuse_unplanned(path, meta, overrides)
    _refuse_mixed(metas)

    units = {}
    for path in paths:
        for unit, records in finished_units(path):
            _store(units, unit, records)
    grids = {(m["settings"]["model"], m["ablation"]) for m in metas.values()}
    expected = {unit for grid in grids for unit in expected_units(*grid)}
    for problem, found in (("missing or unfinished", expected - units.keys()),
                           ("not in the design of these files", units.keys() - expected)):
        if found:
            raise ValueError("\n  ".join([f"{len(found)} units are {problem}:", *sorted(found)]))
    return index_records(r for records in units.values() for r in records)


def index_records(records):
    """Index RunLog records. Duplicates are refused, because averaging them would hide a rerun."""
    clean, scores, knockouts, randoms = {}, {}, {}, {}
    for r in records:
        if r["type"] == "clean":
            _store(clean, (r["model"], r["wording"], r["order"]), np.asarray(r["ld"], float))
        elif r["type"] == "scores":
            _store(scores, (r["model"], r["ablation"], r["wording"], r["order"], r["draw"]),
                   np.asarray(r["mean_scores"], float))
        elif r["type"] == "knockout":
            key = (r["model"], r["k"], r["ablation"], r["sel_wording"], r["sel_order"], r["draw"], r["eval_wording"],
                   r["eval_order"])
            _store(knockouts, key, (frozenset(map(tuple, r["heads"])), np.asarray(r["drops"], float)))
        elif r["type"] == "random":
            _store(randoms, (r["model"], r["k"], r["ablation"], r["wording"], r["order"], r["draw"], r["set"]),
                   np.asarray(r["drops"], float))
    return clean, scores, knockouts, randoms


def cell_check(clean, model, min_accuracy, min_ld):
    """Per-cell clean performance and whether the cell passes the thresholds fixed in plan.md."""
    wordings = sorted({w for m, w, _ in clean if m == model}, key=str)
    orders = sorted({o for m, _, o in clean if m == model}, key=str)
    rows, valid = [], np.zeros((len(orders), len(wordings)), bool)
    for (i, o), (j, w) in product(enumerate(orders), enumerate(wordings)):
        ld = clean.get((model, w, o))
        if ld is None or ld.size == 0 or not np.isfinite(ld).all():
            raise ValueError(f"clean logit differences missing or not finite: {model}, wording {w}, order {o}")
        accuracy, mean_ld = float((ld > 0).mean()), float(ld.mean())
        valid[i, j] = accuracy >= min_accuracy and mean_ld >= min_ld
        rows.append({"wording": w, "order": o, "accuracy": accuracy, "mean_ld": mean_ld, "kept": bool(valid[i, j])})
    return wordings, orders, valid, rows


def analyse_group(clean, scores, knockouts, randoms, model, k, ablation, min_accuracy=MIN_ACCURACY,
                  min_ld=MIN_LD, seed=SEED, n_boot=N_BOOT, n_blocks=N_BLOCKS, margin=MARGIN):
    """All statistics for one model, k and ablation type."""
    wordings, orders, valid, cell_rows = cell_check(clean, model, min_accuracy, min_ld)
    n_o, n_w = len(orders), len(wordings)
    if n_o != 2:
        raise ValueError(f"{model}: expected 2 name orders, found {orders}")
    n_t = {len(clean[model, w, o]) for w, o in product(wordings, orders)}
    if len(n_t) != 1:
        raise ValueError(f"{model}: cells have different numbers of held-out tuples: {sorted(n_t)}")
    n_t = n_t.pop()

    drops = np.full((n_o, n_o, 2, n_w, n_w, n_t), np.nan)  # sel_order, eval_order, draw, sel_wording, eval_wording
    heads = {}
    for (m, kk, abl, a, so, d, b, eo), (hs, values) in knockouts.items():
        if (m, kk, abl) != (model, k, ablation):
            continue
        where = f"{model}, k={k}, {ablation}, {a}/{so}/draw {d} -> {b}/{eo}"
        if a not in wordings or b not in wordings or so not in orders or eo not in orders or d not in (1, 2):
            raise ValueError(f"knockout record does not match the design: {where}")
        if values.shape != (n_t,) or not np.isfinite(values).all():
            raise ValueError(f"drops have the wrong length or are not finite: {where}")
        ia, isa = wordings.index(a), orders.index(so)
        if heads.setdefault((isa, ia, d - 1), hs) != hs:
            raise ValueError(f"head set changes between evaluations: {where}")
        drops[isa, orders.index(eo), d - 1, ia, wordings.index(b)] = values

    # Same name order: [O, A, B, T]. Every pair of kept cells must be present; excluded cells may be missing.
    recorded = np.stack([drops[o, o] for o in range(n_o)]).mean(1)
    needed = valid[:, :, None] & valid[:, None, :]
    missing = int((needed & np.isnan(recorded).any(-1)).sum())
    if missing:
        raise ValueError(f"{model}, k={k}, {ablation}: {missing} same-order pairs of kept cells are incomplete")
    within = np.where(needed[..., None], recorded, 0)
    if np.isnan(recorded).any():
        unfiltered = {"label": "descriptive", "status": "not available: knockouts of excluded cells are missing"}
    else:
        unfiltered = descriptive(jackknife(recorded, np.ones_like(valid), n_blocks=n_blocks))
    # Diagnostic: the two draws use separate discovery tuples in every cell, so these are two estimates that share only
    # the wordings and the held-out tuples. A gap that is large next to the interval is a warning.
    by_draw = [te_parts(np.where(needed, np.stack([drops[o, o, d].mean(-1) for o in range(n_o)]), 0),
                        valid.astype(float)) for d in range(2)]
    primary = jackknife(within, valid, n_blocks=n_blocks)
    clause = te_involving_clause(within, valid, wordings)
    te_clause = np.nan if clause["te"] is None else clause["te"]
    same = np.stack([[drops[o, o, :, b, b].mean(-1) for b in range(n_w)] for o in range(n_o)])  # [O, W, draw]
    out = {"model": model, "k": k, "ablation": ablation, "margin": margin, "wordings": wordings, "orders": orders,
           "n_wordings_remaining": int(valid.any(0).sum()), "n_tuples": n_t, "cells": cell_rows,
           "te_jackknife": decided(primary, te_clause, margin) if (k, ablation) == PRIMARY else descriptive(primary),
           "te_involving_clause": clause,
           # plan.md: the bootstrap is a check and never decides, whatever k and ablation are.
           "te_bootstrap": descriptive(bootstrap(within, valid, np.random.default_rng(seed), n_boot)),
           "te_without_exclusions": unfiltered, **te_variants(within, valid, wordings, n_blocks),
           "te_by_draw": [float(n / d) if d > 0 else "undefined: denominator not positive" for n, d in by_draw],
           "cells_with_nonpositive_same_wording_damage":
               [[wordings[b], orders[o]] for o, b in np.argwhere(valid) if within[o, b, b].mean() <= 0],
           "cell_means_order_sel_eval": np.where(needed, within.mean(-1), np.nan).tolist(),
           "same_wording_noise": same_wording_noise(same, valid, heads),
           "random_control": random_control(randoms, same, valid, wordings, orders, model, k, ablation, n_t)}

    out["lowest_direction"] = lowest_direction(out)

    # Other name order, same wording: the same estimator with name order as the source and wording as the grouping.
    flipped = np.stack([drops[:, :, :, b, b].mean(2) for b in range(n_w)])  # [W, sel_order, eval_order, T]
    both = valid.T & valid.all(0)[:, None]
    have = ~np.isnan(flipped[both.all(1)]).any(-1)
    off = ~np.eye(n_o, dtype=bool)
    if not have[:, off].any():
        out["te_name_order"] = {"status": "not run: no cross-order knockouts for a wording kept in both orders"}
    elif not have.all():
        raise ValueError(f"{model}, k={k}, {ablation}: cross-order knockouts are incomplete")
    else:
        cross_order = np.where(both[:, :, None, None], flipped, 0)
        out["te_name_order"] = descriptive(jackknife(cross_order, both, wording_axis=0, n_blocks=n_blocks))

    jaccard = np.full((n_o, n_w, n_w), np.nan)
    spearman = np.full((n_o, n_w, n_w), np.nan)
    for o, a, b in np.argwhere(needed):
        x, y = heads[o, a, 0], heads[o, b, 1]
        jaccard[o, a, b] = len(x & y) / len(x | y)
        sx = scores.get((model, ablation, wordings[a], orders[o], 1))
        sy = scores.get((model, ablation, wordings[b], orders[o], 2))
        if sx is None or sy is None:
            raise ValueError(f"{model}, {ablation}: head scores missing for a kept cell")
        if np.ptp(sx) > 0 and np.ptp(sy) > 0:
            spearman[o, a, b] = st.spearmanr(sx, sy).statistic
    out["top_k_jaccard"] = similarity(jaccard, valid)
    out["score_spearman"] = similarity(spearman, valid)
    return out


def _strict(x):
    """Replace NaN by null: excluded cells in the matrix of cell means are the only place it can occur."""
    if isinstance(x, dict):
        return {k: _strict(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_strict(v) for v in x]
    return None if isinstance(x, float) and not np.isfinite(x) else x


def _sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("runs", nargs="+", type=Path)
    for name, planned in ANALYSIS.items():
        p.add_argument(f"--{name.replace('_', '-')}", type=type(planned),
                       help=f"synthetic model only; fixed at {planned} for a real one")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    overrides = {name: getattr(a, name) for name in ANALYSIS if getattr(a, name) is not None}
    settings = {**ANALYSIS, **overrides}

    try:
        tables = load(a.runs, overrides)
    except ValueError as error:
        sys.exit(f"refused: {error}")
    groups = sorted({key[:3] for key in tables[2]}, key=str)
    results = [analyse_group(*tables, *g, **settings) for g in groups]
    with open(a.out, "x", encoding="utf-8") as f:  # never overwrite an earlier result
        json.dump(_strict({"runs": [r.name for r in a.runs], "runs_sha256": [_sha256(r) for r in a.runs],
                           "analyse_sha256": _sha256(__file__), **settings, "results": results}), f, indent=1,
                  allow_nan=False)
    for r in results:
        t = r["te_jackknife"]
        print(r["model"], f"k={r['k']}", r["ablation"], "TE", t["te"], (t["lo"], t["hi"]),
              t.get("decision", "descriptive"), t["status"], "| involving clause-level", r["te_involving_clause"]["te"],
              "| lowest direction", r["lowest_direction"].get("te"))


if __name__ == "__main__":
    main()
