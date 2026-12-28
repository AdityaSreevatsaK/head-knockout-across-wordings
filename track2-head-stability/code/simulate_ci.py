"""Can the TE interval be trusted with 16 wordings? Synthetic data only; no model output is read.

    python simulate_ci.py check | low | high | stress | sweep080 | sweep097 | drawshift | cellshift | lumpy

One held-out drop, for name order o, draw d, heads selected on A, evaluated on B, tuple i:
  drop = m[o,B] * (E[o,d,A,B] * (1 + tuple_main * t[i]) + (A != B) * tuple_transfer * v[i])
         + tuple_cell * u[o,B,i] + tuple_resid * e[o,d,A,B,i]
  E = (1 if A == B else theta0 + source[o,A] + target[o,B] + pair[o,A,B]) + selection noise by draw
m is log-normal with mean mu[o]. source, target and pair have mean zero, and part of each is shared by both orders.

True TE is the ratio of population means, E[D(A -> B), A != B] / E[D(B -> B)], over wordings, tuples and discovery
draws. m and target are correlated, so this is not the mean of pairwise ratios: E[m * target] is not zero, and theta0 is
shifted by exactly that amount to give the ratio the stated value. Each scenario also reports mean(numerator) /
mean(denominator) over all simulated studies as an independent check of the stated truth.

The parameter sizes were chosen before any coverage was seen. They are guesses, not estimates from a model.
The drawshift mode was added after the stress mode showed undercoverage, to find how large that shift can be. It
describes the first design, in which all wordings shared the discovery tuples of a draw. The study now draws them
separately for every wording, name order and draw. The cellshift mode describes that design, in two versions:
  all    poor tuples in cell A weaken the heads selected on A everywhere, on A itself too: numerator and denominator
  cross  the shift reaches only the cross-wording terms, so nothing in the denominator offsets it
The shift is a deviation from its average over tuple samples, so its mean is zero and the true TE stays as stated. The
base settings already hold an "all" shift of SD 0.05 (sel_source), and cellshift adds to it. They also keep sel_common,
which has no cause under separate tuples; it is left in so that only the shift differs from drawshift.

The lumpy mode was asked for in the plan review and has its own model, simulate_lumpy(). Most ordered pairs have exactly
the same head set, so their drops equal the target's own drops exactly. A few odd wordings are far off, as source and as
target: every pair with an odd wording loses the same mean share of the damage. That loss is set so that the true TE is
0.90 in every row:
  1 odd of 16      exactly one odd wording in every study. 30 of the 240 pairs are odd, with mean TE 0.20
  2 odd of 16      exactly two. 58 of 240 pairs are odd, with mean TE 0.586
  odd with p 1/8   each wording is odd with probability 1/8, so the number varies by study. The true TE of 0.90 is the
                   value over the population of wordings, in which 1 - (7/8)^2 = 23.4% of pairs are odd, with mean TE
                   0.573. It is not the TE of the 16 wordings drawn. A study without an odd wording has TE exactly 1 and
                   an interval of zero width; this counts as a miss, and zero_width reports how often it happens
These settings were fixed before any coverage of this mode was seen.

Decisions use the clause-level guard of analyse.decide(): the second half of the wordings is clause-level.
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"  # must be set before numpy is imported: other jobs are timed on this machine

import contextlib
import hashlib
import io
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy import stats as st

import analyse as an

CODE = Path(__file__).resolve().parent
RESULTS = CODE.parent / "results"
SEED, N_SIMS, N_BOOT, BATCH = 20261225, 2000, 1000, 50
WORDINGS = an.LEXICAL + an.CLAUSE
W, O, T = len(WORDINGS), 2, 100

BASE = dict(mu=(1.1, 0.9), target_scale_corr=0.5, order_specific=0.25, sel_source=0.05, sel_pair=0.05, sel_common=0.03,
            sel_common_transfer=0.0, tuple_main=0.5, tuple_transfer=0.2, tuple_cell=0.4, tuple_resid=0.3,
            pair_shape="normal", type_gap=0.0, n_excluded=0)
LOW = dict(scale_logsd=0.15, sd_source=0.02, sd_target=0.02, sd_pair=0.04)
DECISIONS = ("below", "above", "withheld", "inconclusive", "undefined")
SHIFT_SDS = (0.01, 0.02, 0.03, 0.05, 0.08)
HIGH = dict(scale_logsd=0.40, sd_source=0.08, sd_target=0.08, sd_pair=0.10)
# Variation in damage size and noise in the odd pairs as in the high scenario.
LUMPY = {k: {**BASE, **HIGH}[k] for k in ("mu", "order_specific", "scale_logsd", "sd_pair", "sel_pair", "tuple_main",
                                          "tuple_transfer", "tuple_cell", "tuple_resid", "n_excluded")}


def pair_sd(p):
    """SD of the true transfer efficiency over ordered wording pairs: the spread quoted in the report."""
    if "odd_loss" in p:
        share = p["odd_share"]
        return float(np.sqrt(share * p["sd_pair"] ** 2 + share * (1 - share) * p["odd_loss"] ** 2))
    return float(np.sqrt(p["sd_source"] ** 2 + p["sd_target"] ** 2 + p["sd_pair"] ** 2))


def _by_order(rng, n, shape, order_specific):
    """Unit-variance effect [n, O, *shape] whose order-specific part has the given share of the variance."""
    return (np.sqrt(1 - order_specific) * rng.standard_normal((n, 1) + shape)
            + np.sqrt(order_specific) * rng.standard_normal((n, O) + shape))


def simulate(rng, n, te, p):
    """n studies: by_tuple [n, O, A, B, T] averaged over the two draws, and a cell mask [n, O, W]."""
    s, rho = p["order_specific"], p["target_scale_corr"]
    z = _by_order(rng, n, (W,), s)
    m = np.array(p["mu"])[:, None] * np.exp(p["scale_logsd"] * z - p["scale_logsd"] ** 2 / 2)
    target = p["sd_target"] * (rho * z + np.sqrt(1 - rho ** 2) * _by_order(rng, n, (W,), s))
    source = p["sd_source"] * _by_order(rng, n, (W,), s)
    if p["pair_shape"] == "normal":
        pair = p["sd_pair"] * _by_order(rng, n, (W, W), s)
    else:  # most pairs transfer well, a few badly: mean-zero, long left tail (exponential loss)
        pair = p["sd_pair"] * (1 - rng.exponential(size=(n, 1, W, W))) * np.ones((1, O, 1, 1))
    kind = np.isin(WORDINGS, an.LEXICAL)  # half lexical, half clause-level; the gap averages to zero over A != B
    pair = pair + p["type_gap"] * ((kind[:, None] == kind) - (W / 2 - 1) / (W - 1))
    theta0 = te - rho * p["sd_target"] * p["scale_logsd"]  # E[m * target] / E[m], by Stein's lemma
    off = 1 - np.eye(W)
    eff = off * (theta0 + source[..., :, None] + target[..., None, :] + pair) + np.eye(W)
    # Selection noise, averaged over the two draws. The common parts are shared by all wordings and both orders: they
    # stand for the first design, where a draw used the same discovery tuples in every wording.
    half = np.sqrt(0.5)
    eff = eff + half * (p["sel_source"] * rng.standard_normal((n, O, W, 1))
                        + p["sel_pair"] * rng.standard_normal((n, O, W, W))
                        + p["sel_common"] * rng.standard_normal((n, 1, 1, 1))
                        + off * p["sel_common_transfer"] * rng.standard_normal((n, 1, 1, 1)))
    if p.get("cell_shift"):  # new parameters are optional, so that the random streams of the older modes do not change
        reach = 1 if p["cell_shift_reach"] == "all" else off
        eff = eff + half * reach * p["cell_shift"] * rng.standard_normal((n, O, W, 1))
    t, v = rng.standard_normal((2, n, 1, 1, 1, T))
    drops = (m[:, :, None, :, None] * (eff[..., None] * (1 + p["tuple_main"] * t)
                                       + off[..., None] * p["tuple_transfer"] * v)
             + p["tuple_cell"] * rng.standard_normal((n, O, 1, W, T))
             + half * p["tuple_resid"] * rng.standard_normal((n, O, W, W, T)))
    valid = np.ones((n, O, W))
    if p["n_excluded"]:
        cells = np.argsort(rng.random((n, O * W)), axis=1)[:, :p["n_excluded"]]
        np.put_along_axis(valid.reshape(n, -1), cells, 0, axis=1)
    return drops, valid


def simulate_lumpy(rng, n, p):
    """n studies in which every pair without an odd wording repeats the target's own drops exactly. See the top."""
    if "n_odd" in p:
        odd = rng.random((n, W)).argsort(1) < p["n_odd"]  # a random choice, so either group may hold the odd wordings
    else:
        odd = rng.random((n, W)) < p["odd_prob"]
    differs = ((odd[:, :, None] | odd[:, None, :]) & ~np.eye(W, dtype=bool))[:, None]  # [n, 1, A, B]
    m = np.array(p["mu"])[:, None] * np.exp(p["scale_logsd"] * _by_order(rng, n, (W,), p["order_specific"])
                                            - p["scale_logsd"] ** 2 / 2)
    half = np.sqrt(0.5)
    eff = 1 + differs * (p["sd_pair"] * _by_order(rng, n, (W, W), p["order_specific"]) - p["odd_loss"]
                         + half * p["sel_pair"] * rng.standard_normal((n, O, W, W)))
    t, v = rng.standard_normal((2, n, 1, 1, 1, T))
    odd_noise = differs[..., None] * half * p["tuple_resid"] * rng.standard_normal((n, O, W, W, T))
    drops = (m[:, :, None, :, None] * (eff[..., None] * (1 + p["tuple_main"] * t)
                                       + differs[..., None] * p["tuple_transfer"] * v)
             + p["tuple_cell"] * rng.standard_normal((n, O, 1, W, T)) + odd_noise)
    return drops, np.ones((n, O, W))


def run_scenario(name, te, p, seed, methods=("jackknife", "bootstrap")):
    start, rng = time.perf_counter(), np.random.default_rng(seed)
    limits = {m: [] for m in methods}
    parts, clause_parts = [], []
    for _ in range(N_SIMS // BATCH):
        drops, valid = simulate_lumpy(rng, BATCH, p) if "odd_loss" in p else simulate(rng, BATCH, te, p)
        if p["n_excluded"]:  # the mask differs by study, so these cannot share one jackknife call
            jk = [an.jackknife(d, v) for d, v in zip(drops, valid)]
            jk = {k: np.array([r[k] for r in jk]) for k in ("num", "den", "lo", "hi")}
        else:
            jk = an.jackknife(drops, valid[0])
        parts.append((jk["num"], jk["den"]))
        clause_parts.append(an.te_parts(drops.mean(-1), valid, an.clause_pairs(WORDINGS)))
        limits["jackknife"].append((jk["lo"], jk["hi"]))
        if "bootstrap" in methods:
            bs = [an.bootstrap(d, v, rng, N_BOOT) for d, v in zip(drops, valid)]
            limits["bootstrap"].append(([r["lo"] for r in bs], [r["hi"] for r in bs]))
    num, den = np.concatenate(parts, axis=1)
    te_clause = an.point_te(*np.concatenate(clause_parts, axis=1))
    est = num / den
    resid = num - num.mean() / den.mean() * den
    row = {"scenario": name, "true_te": te, "pair_sd": pair_sd(p), "seed": seed, "n_sims": len(est), "params": p,
           "truth_check": num.mean() / den.mean(), "truth_check_se": resid.std() / den.mean() / np.sqrt(len(est)),
           "estimate_mean": est.mean(), "estimate_sd": est.std(ddof=1),
           "te_clause_mean": float(te_clause.mean()), "methods": {}}
    for m in methods:
        lo, hi = np.concatenate([np.array(x, float) for x in limits[m]], axis=1)
        rate = {"coverage": (lo <= te) & (te <= hi), "missed_low": hi < te, "missed_high": lo > te,
                "zero_width": hi - lo < 1e-9}
        decisions = an.decide(lo, hi, te_clause)
        rate.update({d: decisions == d for d in DECISIONS})
        r = {k: float(x.mean()) for k, x in rate.items()}
        r["coverage_mc_se"] = float(np.sqrt(r["coverage"] * (1 - r["coverage"]) / len(est)))
        r["max_decision_mc_se"] = max(float(np.sqrt(r[d] * (1 - r[d]) / len(est))) for d in DECISIONS)
        width = (hi - lo)[np.isfinite(hi - lo)]
        r["mean_width"], r["width_mc_se"] = float(width.mean()), float(width.std(ddof=1) / np.sqrt(len(width)))
        row["methods"][m] = r
        print(f"{name:22s} TE {te:.2f} pairSD {row['pair_sd']:.3f} truth {row['truth_check']:.4f} "
              f"{m:9s} cover {r['coverage']:.3f}+-{r['coverage_mc_se']:.3f} width {r['mean_width']:.3f} "
              f"below {r['below']:.3f} above {r['above']:.3f} withheld {r['withheld']:.3f} "
              f"inconcl {r['inconclusive']:.3f} undef {r['undefined']:.3f} zero width {r['zero_width']:.3f}",
              flush=True)
    row["seconds"] = round(time.perf_counter() - start, 1)
    return row


def scenarios(mode):
    """(name, true TE, parameters) for one invocation."""
    if mode in ("low", "high"):
        p = {**BASE, **(LOW if mode == "low" else HIGH)}
        return [(mode, te, p) for te in (0.80, 0.90, 0.97)]
    if mode == "stress":  # each breaks one convenience of the main scenarios, at the margin, where errors matter most
        p = {**BASE, **HIGH}
        return [("skewed pair losses", 0.90, {**p, "pair_shape": "exponential"}),
                (f"{W // 2}+{W // 2} types, gap 0.20", 0.90, {**p, "type_gap": 0.20}),
                ("3 cells excluded", 0.90, {**p, "n_excluded": 3}),
                ("noisy tuples, low", 0.90, {**BASE, **LOW, "tuple_main": 1.0, "tuple_transfer": 0.5, "tuple_cell": 1.0,
                                             "tuple_resid": 0.6}),
                ("draw shifts TE, low", 0.90, {**BASE, **LOW, "sel_common_transfer": 0.05})]
    if mode == "drawshift":  # SD, per draw, of a shift in transfer that all wordings share
        return [(f"draw shift SD {sd:.2f}", 0.90, {**BASE, **LOW, "sel_common_transfer": sd})
                for sd in SHIFT_SDS]
    if mode == "cellshift":  # the same SDs, independent for every wording, name order and draw
        return [(f"cell shift {reach} {sd:.2f}", 0.90, {**BASE, **LOW, "cell_shift": sd, "cell_shift_reach": reach})
                for reach in ("all", "cross") for sd in SHIFT_SDS]
    if mode == "lumpy":  # the share of ordered pairs with an odd wording gives the loss that makes the true TE 0.90
        out = []
        for name, odd, share in (*((f"{n} odd of {W}", {"n_odd": n}, 1 - (W - n) * (W - n - 1) / (W * (W - 1)))
                                   for n in (1, 2)),
                                 ("odd with p 1/8", {"odd_prob": 1 / 8}, 1 - (7 / 8) ** 2)):
            out.append((name, 0.90, {**LUMPY, **odd, "odd_share": share, "odd_loss": (1 - 0.90) / share}))
        return out
    out = []
    for f in (0, 1, 2, 3, 4, 6, 8):  # multiples of the low spread, which has pair SD 0.049
        p = {**BASE, **LOW, **{k: f * LOW[k] for k in ("sd_source", "sd_target", "sd_pair")}}
        out.append((f"spread x{f}", {"sweep080": 0.80, "sweep097": 0.97}[mode], p))
    return out


def check():
    """Compare analyse.py with plain loops on synthetic records, with cells excluded in one name order only."""
    rng = np.random.default_rng(1)
    lexical, clause = an.LEXICAL, an.CLAUSE
    words, orders, n_t, model = lexical + clause, ["ABBA", "BABA"], 12, an.SYNTHETIC
    bad = {("lex2", "ABBA"), ("cl8", "BABA")}
    records, d_mean, score, top, random_mean = [{"type": "meta", "kind": "test"}], {}, {}, {}, {}
    for w in words:
        for o in orders:
            ld = np.abs(rng.normal(3, 1, n_t)) * (-1 if (w, o) in bad else 1)
            records.append(dict(type="clean", model=model, wording=w, order=o, ld=ld.tolist()))
            for i in range(4):
                x = rng.normal(0.6, 0.3, n_t)
                random_mean[w, o, i] = x.mean()
                records.append(dict(type="random", model=model, k=5, ablation="donor", wording=w, order=o, draw=1 + i // 2,
                                    set=i, heads=[], drops=x.tolist()))
            for d in (1, 2):
                score[w, o, d] = rng.normal(size=144).tolist()
                records.append(dict(type="scores", model=model, ablation="donor", wording=w, order=o, draw=d,
                                    mean_scores=score[w, o, d]))
                heads = [[int(h) // 12, int(h) % 12] for h in rng.choice(12, 5, replace=False)]
                top[w, o, d] = {tuple(h) for h in heads}
                for b in words:
                    for eo in orders:
                        if eo != o and b != w:
                            continue
                        x = rng.normal(1.0 if b == w else 0.8, 0.3, n_t)
                        d_mean[w, o, d, b, eo] = x.mean()
                        records.append(dict(type="knockout", model=model, k=5, ablation="donor", sel_wording=w, sel_order=o,
                                            draw=d, eval_wording=b, eval_order=eo, heads=heads, drops=x.tolist()))
    records = json.loads(json.dumps(records))

    def loop_parts(value, sources=words, targets=words, excluded=bad, skip=None, pair=lambda a, b: True):
        """Mean over evaluation cells of value(a, b, o) for a != b, and of value(b, b, o)."""
        cross, same = [], []
        for o in orders:
            for b in targets:
                usable = [a for a in sources if a not in (b, skip) and (a, o) not in excluded and pair(a, b)]
                if b != skip and (b, o) not in excluded and usable:
                    cross.append(np.mean([value(a, b, o) for a in usable]))
                    same.append(value(b, b, o))
        return np.mean(cross), np.mean(same)

    def damage(a, b, o):
        return (d_mean[a, o, 1, b, o] + d_mean[a, o, 2, b, o]) / 2

    def loop_te(**kw):
        cross, same = loop_parts(damage, **kw)
        return cross / same

    def loop_var(statistic, group):
        x = np.array([statistic(skip=w) for w in group])
        return (len(x) - 1) / len(x) * np.sum((x - x.mean()) ** 2)

    def run(recs):
        return an.analyse_group(*an.index_records(recs), model, 5, "donor", 0.5, 0.0, n_boot=500)

    r = run(records)
    assert np.isclose(r["te_bootstrap"]["te"], loop_te())
    no_cl4 = [w for w in words if w != "cl4"]
    for key, groups, kw in (("te_jackknife", [words], {}),
                            ("te_without_exclusions", [words], dict(excluded=())),
                            ("te_without_cl4", [no_cl4], dict(sources=no_cl4, targets=no_cl4)),
                            ("te_within_lexical", [lexical], dict(sources=lexical, targets=lexical)),
                            ("te_within_clause", [clause], dict(sources=clause, targets=clause)),
                            ("te_lexical_to_clause", [lexical, clause], dict(sources=lexical, targets=clause)),
                            ("te_clause_to_lexical", [lexical, clause], dict(sources=clause, targets=lexical))):
        var = sum(loop_var(lambda skip: np.log(loop_te(skip=skip, **kw)), g) for g in groups)
        t = r[key]
        assert np.isclose(t["te"], loop_te(**kw)) and np.isclose(t["se_wording_log"], np.sqrt(var)), key
        half = st.t.ppf(0.975, min(map(len, groups)) - 1) * np.hypot(t["se_wording_log"], t["se_tuple_log"])
        assert np.allclose([t["lo"], t["hi"]], t["te"] * np.exp([-half, half])), key
    involving = dict(pair=lambda a, b: a in clause or b in clause)
    assert np.isclose(r["te_involving_clause"]["te"], loop_te(**involving))

    def loop_direction(a, b):
        used = [o for o in orders if not {(a, o), (b, o)} & bad]
        if not used:  # lex2 and cl8 are never kept in the same order
            return np.inf, a, b, np.nan, 0
        own = np.mean([damage(b, b, o) for o in used])
        return np.mean([damage(a, b, o) for o in used]) / own, a, b, own, len(used)

    low = r["lowest_direction"]
    te, a, b, own, n = min(loop_direction(a, b) for a in words for b in words if a != b)
    assert (low["source"], low["target"], low["n_orders"]) == (a, b, n)
    assert np.allclose([low["te"], low["target_own_damage"]], [te, own])

    both = [w for w in words if not any((w, o) in bad for o in orders)]
    cross = np.mean([d_mean[w, o, d, w, e] for w in both for d in (1, 2) for o, e in (orders, orders[::-1])])
    same = np.mean([d_mean[w, o, d, w, o] for w in both for d in (1, 2) for o in orders])
    assert np.isclose(r["te_name_order"]["te"], cross / same)

    # Overlap, rank correlation, draw-to-draw noise and the random control.
    def jaccard(a, b, o):
        shared = sum(h in top[b, o, 2] for h in top[a, o, 1])
        return shared / (10 - shared)

    def spearman(a, b, o):  # textbook formula, valid because there are no ties
        x, y = ([sorted(s).index(v) for v in s] for s in (score[a, o, 1], score[b, o, 2]))
        return 1 - 6 * sum((i - j) ** 2 for i, j in zip(x, y)) / (144 * (144 ** 2 - 1))

    for key, value in (("top_k_jaccard", jaccard), ("score_spearman", spearman)):
        cross, same = loop_parts(value)
        half = st.t.ppf(0.975, 15) * np.sqrt(loop_var(lambda skip: np.subtract(*loop_parts(value, skip=skip)), words))
        assert np.allclose([r[key][x] for x in ("between_wordings", "same_wording", "difference_lo", "difference_hi")],
                           [cross, same, cross - same - half, cross - same + half]), key
    kept = [(w, o) for w in words for o in orders if (w, o) not in bad]
    own = {(w, o, d): d_mean[w, o, d, w, o] for w, o in kept for d in (1, 2)}
    gaps, noise = [own[w, o, 1] - own[w, o, 2] for w, o in kept], r["same_wording_noise"]
    assert len(kept) == 30
    assert np.isclose(noise["mean_abs_difference"], sum(map(abs, gaps)) / 30)
    assert np.isclose(noise["sd_one_draw"], np.sqrt(sum(g * g / 2 for g in gaps) / 30))  # SD of a pair, pooled
    assert np.isclose(noise["mean_damage"], sum(own.values()) / 60)
    assert noise["cells_with_identical_heads"] == sum(top[w, o, 1] == top[w, o, 2] for w, o in kept)
    control = r["random_control"]
    assert np.isclose(control["own_heads"], sum(own.values()) / 60) and len(control["cells"]) == 32
    assert np.isclose(control["random_mean"], sum(random_mean[w, o, i] for w, o in kept for i in range(4)) / 120)
    assert (sum(c["sets_at_least_own"] for c in control["cells"] if c["kept"])
            == sum(random_mean[w, o, i] >= own[w, o, 1 + i // 2] for w, o in kept for i in range(4)))

    # Copies of one wording must behave like distinct wordings whose mutual pair is left out.
    cells, copies = rng.normal(1, 0.2, (2, 5, 5)), np.array([2, 0, 1, 1, 1.0])
    ids = [0, 0, 2, 3, 4]
    num = np.mean([np.mean([cells[o, a, b] for a in ids if a != b]) for o in range(2) for b in ids])
    assert np.isclose(an.te_parts(cells, np.tile(copies, (2, 1)))[0], num)

    # The guard: "above" is withheld when the pairs that involve a clause-level wording lie below the margin.
    finite = [.95, .95, .95, .95, .5, .85, np.nan]
    assert list(an.decide(np.array(finite), np.array([1, 1, 1, 1, .8, .95, np.nan]),
                          np.array([.95, .90, .89, np.nan, np.nan, .5, .5]))) == [
        "above", "above", "withheld", "withheld", "below", "inconclusive", "undefined"]
    own_drops = {(x["sel_wording"], x["sel_order"], x["draw"]): x["drops"] for x in records if x["type"] == "knockout"
                 and (x["sel_wording"], x["sel_order"]) == (x["eval_wording"], x["eval_order"])}
    for between, decision in ((0.80, "withheld"), (0.95, "above")):  # TE between the groups; it is 1.10 inside each
        def transfer(x):
            a, b = x["sel_wording"], x["eval_wording"]
            factor = 1 if a == b else 1.10 if (a in clause) == (b in clause) else between
            return {**x, "drops": [factor * v for v in own_drops[b, x["eval_order"], x["draw"]]]}

        t = run([transfer(x) if x["type"] == "knockout" else x for x in records])
        assert t["te_jackknife"]["lo"] > 0.90 and t["te_jackknife"]["decision"] == decision
        assert (t["te_involving_clause"]["te"] < 0.90) == (decision == "withheld")

    # 12 wordings left may give a decision, 11 may not.
    few = ("lex1", "lex3", "cl1", "cl2")
    for dropped, allowed in ((few, True), ((*few, "cl3"), False)):
        t = run([{**x, "ld": [-1.0] * n_t} if x["type"] == "clean" and x["wording"] in dropped else x for x in records])
        assert t["te_jackknife"]["n_wordings"] == 16 - len(dropped)
        assert (t["te_jackknife"]["decision"] != "descriptive only") == allowed
    # A 12th wording kept only in the other name order has no partner there, so it does not count towards the 12.
    lone = {*((w, "ABBA") for w in words[:11]), (words[11], "BABA")}
    t = run([{**x, "ld": [3.0 if (x["wording"], x["order"]) in lone else -1.0] * n_t} if x["type"] == "clean" else x
             for x in records])
    assert (t["n_wordings_remaining"], t["te_jackknife"]["n_wordings"]) == (12, 11)
    assert t["te_jackknife"]["decision"] == "descriptive only"

    flipped = [{**x, "drops": [-v for v in x["drops"]]} if x["type"] == "knockout" else x for x in records]
    t = run(flipped)
    for key in ("te_jackknife", "te_bootstrap", "te_name_order", "te_within_lexical", "te_without_exclusions"):
        assert t[key]["te"] is None and t[key]["status"].startswith("undefined")
        assert t[key].get("decision", "undefined") == "undefined"
    # The last record belongs to an excluded cell: without it, only the TE without exclusions is lost.
    t = run(records[:-1])
    assert t["te_jackknife"] == r["te_jackknife"] and t["te_without_exclusions"]["status"].startswith("not available")
    needed = next(i for i, x in enumerate(records) if x["type"] == "knockout")
    for broken in (records[:needed] + records[needed + 1:], records + records[-1:]):  # missing pair, duplicate pair
        try:
            run(broken)
        except ValueError:
            continue
        raise AssertionError("incomplete or duplicate records were accepted")
    # TE rebuilt from the two draws: the denominators differ, so only the range is checked.
    assert min(r["te_by_draw"]) <= r["te_jackknife"]["te"] <= max(r["te_by_draw"])
    check_files(records[1:], an._strict(r))
    print("check passed")


def as_units(records, ablation):
    """The synthetic records as (unit id, records) in the order of run_study.py, repeated for k = 3 and 10."""
    units = {}
    for x in records:
        kind = x["type"]
        parts = [kind, x["model"], x.get("eval_wording", x.get("wording")), x.get("eval_order", x.get("order"))]
        if kind != "clean":
            parts.append(ablation)
            x = {**x, "ablation": ablation}
        if kind == "scores":
            parts.append(f"draw{x['draw']}")
        unit = "|".join(parts)
        copies = [{"k": k} for k in (3, 5, 10)] if kind == "knockout" else [{}]
        units.setdefault(unit, []).extend({**x, **c, "cell": unit} for c in copies)
    return sorted(units.items(), key=lambda u: ("clean", "scores", "knockout", "random").index(u[0].split("|")[0]))


def check_files(records, expected):
    """End to end on synthetic files of kind "full", in a temporary folder with its own frozen plan.

    expected is the k = 5 donor result that check() has compared with plain loops.
    """
    sys.path.insert(0, str(CODE.parents[1]))
    from shared.runlog import RunLog, freeze_plan

    donor = as_units(records, "donor")
    mean = [u for u in as_units(records, "mean") if not u[0].startswith("clean")]  # the runner saves clean units once

    with tempfile.TemporaryDirectory(dir=CODE, prefix="check_") as tmp:
        tmp = Path(tmp)
        for plan in ("plan_a", "plan_b"):
            (tmp / plan).mkdir()
            (tmp / plan / "plan.md").write_text(f"synthetic {plan}", encoding="utf-8")
            freeze_plan(tmp / plan)

        def write(units, plan="plan_a", ablation="donor", kind="full", seed=0, model=an.SYNTHETIC, job=1):
            settings = {**an.PLANNED, "model": model, "seed": seed, "machine": {"cpu": "made up", "job": job}}
            log = RunLog(tmp / plan, model, kind, seed, settings=settings, ablation=ablation)
            with open(log.path, "a", encoding="utf-8") as f:
                for unit, found in units:
                    for x in found + [{"type": "cell_done", "cell": unit, "records": len(found)}]:
                        f.write(json.dumps(x) + "\n")
            return log.path

        def analyse(*paths):
            """(printed text, saved result without the file names), or (reason, None) when the files are refused."""
            out, printed = tmp / "out.json", io.StringIO()
            try:
                with contextlib.redirect_stdout(printed):
                    an.main([*map(str, paths), "--min-accuracy", "0.5", "--min-ld", "0", "--n-boot", "500",
                             "--out", str(out)])
            except SystemExit as error:
                assert not out.exists()
                return str(error.code), None
            result = json.loads(out.read_text(encoding="utf-8"))
            out.unlink()
            assert result.pop("runs") == [p.name for p in paths]
            assert result.pop("runs_sha256") == [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
            return printed.getvalue(), result

        whole, other = write(donor), write(mean, ablation="mean")
        printed, result = analyse(whole, other)
        groups = {(g["k"], g["ablation"]): g for g in result["results"]}
        assert groups.keys() == {(k, a) for k in (3, 5, 10) for a in ("donor", "mean")}
        assert groups[5, "donor"] == expected
        for key, g in groups.items():
            primary = key == (5, "donor")
            assert ('"decision"' in json.dumps(g)) == ("decision" in g["te_jackknife"]) == primary, key
            assert "decision" not in g["te_bootstrap"] and g["te_bootstrap"]["label"] == "descriptive", key
            assert g["te_jackknife"].get("label") == (None if primary else "descriptive"), key
            assert all(g[name]["lo"] < g[name]["hi"] for name in ("te_jackknife", "te_bootstrap")), key
        verdicts = [line for line in printed.splitlines() if " descriptive " not in line]
        assert len(verdicts) == 1 and "k=5 donor" in verdicts[0]

        # Stopped inside the knockout unit of the 10th cell, in the middle of a line, then resumed in a second file.
        at = next(i for i, (unit, _) in enumerate(donor) if unit.startswith("knockout")) + 9
        lines = whole.read_text(encoding="utf-8").splitlines(keepends=True)
        end = next(i for i, line in enumerate(lines) if json.loads(line).get("cell") == donor[at][0]) + 7
        cut = whole.with_name("cut.jsonl")
        cut.write_text("".join(lines[:end]) + lines[end][:50], encoding="utf-8")
        rest = write(donor[at:])
        assert analyse(cut, rest, other) == (printed, result)

        reason, _ = analyse(cut, other)
        assert reason.startswith(f"refused: {len(donor) - at} units are missing") and donor[at][0] in reason
        for files, words in (((cut, write(donor[at:], plan="plan_b"), other), "different plan"),
                             ((cut, write(donor[at:], seed=1), other), "different run seed, seed"),
                             ((cut, write(donor[at:], job=2), other), "different machine"),
                             ((cut, write(donor[at - 1:]), other), "duplicate record"),
                             ((write(donor, kind="test"), other), "only a 'full' run"),
                             ((write([], model="gpt2"),), "cannot be changed for gpt2")):
            reason, result = analyse(*files)
            assert result is None and words in reason, reason
        an._refuse_mixed({name: {"plan": {"sha256": ""}, "seed": 0, "settings": {"model": name, "machine": name}}
                          for name in ("a", "b")})  # two models may come from two machines


def main():
    modes = ("low", "high", "stress", "sweep080", "sweep097", "drawshift", "cellshift", "lumpy")
    if len(sys.argv) != 2 or sys.argv[1] not in ("check",) + modes:
        sys.exit(__doc__)
    mode = sys.argv[1]
    if mode == "check":
        return check()
    methods = ("jackknife", "bootstrap") if mode in ("low", "high", "stress", "lumpy") else ("jackknife",)
    base = SEED + 100 * modes.index(mode)
    rows = [run_scenario(name, te, p, base + i, methods) for i, (name, te, p) in enumerate(scenarios(mode))]
    RESULTS.mkdir(exist_ok=True)
    out = {"synthetic": True, "mode": mode, "seed": SEED, "n_sims": N_SIMS, "n_boot": N_BOOT, "batch": BATCH,
           "n_wordings": W, "wordings": WORDINGS, "n_orders": O, "n_tuples": T, "margin": an.MARGIN, "conf": 0.95,
           "numpy": np.__version__, "analyse_sha256": an._sha256(an.__file__), "simulate_ci_sha256": an._sha256(__file__),
           "scenarios": rows}
    (RESULTS / f"sim_ci_w{W}_{mode}.json").write_text(json.dumps(out, indent=1, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
