"""Tables (Markdown) and figures (PNG, PDF) for the paper, from the JSON written by analyse.py.

    python report.py ../results/NAME.json [NAME2.json ...] --out ../results/report_NAME

Nothing is estimated here except TE per direction, which direction_te() derives from the saved cell means. TE inside and
between the wording groups is printed without the interval in the JSON, because plan.md reports it as a point value only.
A model whose name contains "synthetic" marks every table, figure and file name, and cannot be mixed with a real one.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

from analyse import CLAUSE, LEXICAL, PRIMARY, direction_te

SETTINGS = ("seed", "n_boot", "min_accuracy", "min_ld")
ORDER_NAMES = {"ABBA": "IO first", "BABA": "S first"}
ABLATION_NAMES = {"donor": "donor replacement", "mean": "mean ablation (selection and knockout)",
                  "mean_knockout_only": "mean ablation (knockout only, donor-selected heads)"}
# "below" must not claim more than this: it is about knockout damage, not about which heads matter.
DECISIONS = {"below": "wholly below the margin: heads from other wordings lose more than 10% of the knockout damage",
             "above": "wholly above the margin: wording-robust for practical purposes, for this set of wordings",
             "withheld": "interval wholly above the margin, but the conclusion is withheld: TE over the pairs that involve a "
                         "clause-level wording is below the margin or undefined",
             "inconclusive": "contains the margin: inconclusive"}
VARIANTS = (("te_without_cl4", "without cl4"), ("te_name_order", "across name order, same wording"),
            ("te_without_exclusions", "no exclusions"))
GROUP_VARIANTS = (("te_within_lexical", "within lexical"), ("te_within_clause", "within clause-level"),
                  ("te_lexical_to_clause", "lexical to clause-level"), ("te_clause_to_lexical", "clause-level to lexical"))
COLOUR_REACH = 0.5  # heatmap colours stop at 1 +- this, so that one tiny denominator cannot wash out all other cells
SYNTHETIC_MARK = "SYNTHETIC DATA, NOT A STUDY RESULT"


def load(paths):
    """{model: {(k, ablation): group}}. Each group gets a "source" entry with its file name and sha256."""
    models, settings = {}, {}
    for path in paths:
        raw = path.read_bytes()
        data = json.loads(raw)
        settings[path.name] = {key: data[key] for key in SETTINGS}
        for group in data["results"]:
            group.update(source=f"`{path.name}` (sha256 `{hashlib.sha256(raw).hexdigest()}`)", settings=settings[path.name])
            key = group["k"], group["ablation"]
            if key in models.setdefault(group["model"], {}):
                raise ValueError(f"{group['model']}, k={key[0]}, {key[1]} is in the input twice")
            models[group["model"]][key] = group
    if any(s != settings[paths[0].name] for s in settings.values()):
        raise ValueError(f"the input files were analysed with different settings: {settings}")
    if len({"synthetic" in m.lower() for m in models}) != 1:
        raise ValueError(f"synthetic and real models must not be mixed: {sorted(models)}")
    lacking = [m for m, groups in models.items() if PRIMARY not in groups]
    if lacking:
        raise ValueError(f"no primary analysis (k={PRIMARY[0]}, {PRIMARY[1]}) for {', '.join(lacking)}")
    return models


def display_order(group):
    """Wordings in the order of plan.md, and their positions in the arrays of the group."""
    names = [w for w in LEXICAL + CLAUSE if w in group["wordings"]]
    return names, [group["wordings"].index(w) for w in names]


# --- tables ---

def num(x, digits=3):
    return "undefined" if x is None or not np.isfinite(x) else f"{x:z.{digits}f}"  # z: no "-0.000"


def interval(t, lo="lo", hi="hi"):
    if t.get(lo) is None or t.get(hi) is None:
        return "undefined"
    return f"{num(t[lo])} to {num(t[hi])}"


def reason(t):
    return "" if t["status"] == "ok" else t["status"]


def flagged_cells(g):
    """Note on kept cells whose own heads did no damage: plan.md keeps them in the ratio and flags them."""
    cells = [f"{w} {ORDER_NAMES[o]}" for w, o in g["cells_with_nonpositive_same_wording_damage"]]
    return f"own-heads damage zero or negative in: {', '.join(cells)}" if cells else ""


def table(header, rows):
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(map(str, line)) + " |" for line in lines)


def section(title, groups, *parts):
    """One titled block with the sources of the groups it was made from."""
    mark = f"**{SYNTHETIC_MARK}**" if "synthetic" in groups[0]["model"].lower() else ""
    sources = "; ".join(dict.fromkeys(g["source"] for g in groups))
    return "\n\n".join(x for x in (f"## {title}", mark, *parts, f"Source: {sources}") if x)


def lowest(g):
    d = g["lowest_direction"]
    if "te" not in d:
        return d["status"]
    return (f"{d['source']} to {d['target']}: {num(d['te'])} (own damage of {d['target']}: {num(d['target_own_damage'])}; "
            f"{d['n_orders']} of {len(g['orders'])} name orders)")


def primary_table(primaries):
    """One column per model, because there are far more quantities than models."""
    top = f"Top-{PRIMARY[0]} overlap"
    names = ("TE", "95% jackknife interval", "Decision", "TE, pairs with a clause-level wording", "Lowest direction",
             f"{top}, between wordings", f"{top}, same wording", "95% bootstrap interval (check)", "Wordings kept", "Notes")
    columns = [names]
    for g in primaries:
        t, b, overlap = g["te_jackknife"], g["te_bootstrap"], g["top_k_jaccard"]
        notes = [f"{name}: {reason(x)}" for name, x in (("jackknife", t), ("bootstrap", b)) if reason(x)]
        notes += filter(None, [flagged_cells(g)])
        columns.append([num(t["te"]), interval(t), DECISIONS.get(t["decision"], t["decision"]),
                        num(g["te_involving_clause"]["te"]), lowest(g), num(overlap.get("between_wordings")),
                        num(overlap.get("same_wording")), interval(b),
                        f"{g['n_wordings_remaining']} of {len(g['wordings'])}", "; ".join(notes)])
    return section("(a) Primary result", primaries,
                   f"k = {PRIMARY[0]}, {ABLATION_NAMES[PRIMARY[1]]}, margin {primaries[0]['margin']:.2f}. The decision "
                   "uses the jackknife interval. TE over the pairs that involve a clause-level wording (as source, target "
                   "or both) can only withhold a conclusion of robustness. The lowest direction is the single pair of "
                   "wordings with the lowest TE. Overlap is the Jaccard index of two head sets, draw 1 against draw 2. The "
                   "bootstrap interval is a check.",
                   table(["Quantity", *(g["model"] for g in primaries)], zip(*columns)))


def cell_rows(group, cells):
    """The per-cell dicts in the order of plan.md."""
    names = display_order(group)[0]
    return sorted(cells, key=lambda c: (names.index(c["wording"]), c["order"]))


def accuracy_table(g):
    rows = [[c["wording"], ORDER_NAMES[c["order"]], num(c["accuracy"]), num(c["mean_ld"]),
             "kept" if c["kept"] else "excluded"] for c in cell_rows(g, g["cells"])]
    s = g["settings"]
    return section(f"(b) Clean performance per cell: {g['model']}", [g],
                   f"A cell is excluded if accuracy is below {s['min_accuracy']:g} or the mean logit difference is below "
                   f"{s['min_ld']:g}. {sum(c['kept'] for c in g['cells'])} of {len(g['cells'])} cells kept, "
                   f"{g['n_tuples']} held-out prompts per cell.",
                   table(["Wording", "Name order", "Accuracy", "Mean logit difference", "Status"], rows))


def secondary_table(groups):
    """groups maps (k, ablation) to the results of one model."""
    g = groups[PRIMARY]
    rows = []
    for key in ((k, ablation) for ablation in ABLATION_NAMES for k in (3, 5, 10)):
        if key == PRIMARY:
            continue
        label = f"k = {key[0]}, {ABLATION_NAMES[key[1]]}"
        if key not in groups:
            rows.append([label, "not run", "not run", "", "not in the input files"])
            continue
        t = groups[key]["te_jackknife"]
        rows.append([label, num(t["te"]), interval(t), t["n_wordings"], reason(t)])
    for key, label in VARIANTS:
        t = g[key]
        rows.append([label, num(t.get("te")), interval(t), t.get("n_wordings", ""), reason(t)])
    for key, label in GROUP_VARIANTS:  # a missing interval is no reason to add a note: none is reported
        t = g[key]
        rows.append([label, num(t["te"]), "point value only", t["n_wordings"], reason(t) if t["te"] is None else ""])
    return section(f"(c) Secondary TE: {g['model']}", list(groups.values()),
                   f"Descriptive: the decision rule does not apply. Rows without a k use k = {PRIMARY[0]} and "
                   f"{ABLATION_NAMES[PRIMARY[1]]}.",
                   table(["Analysis", "TE", "95% jackknife interval", "Wordings used", "Notes"], rows))


def direction_table(g):
    names, at = display_order(g)
    te, _, orders = (x[np.ix_(at, at)] for x in direction_te(g))
    star = np.where((orders == 1) & np.isfinite(te), "*", "")
    rows = [[a, *("own" if i == j else num(te[i, j], 2) + star[i, j] for j in range(len(at)))]
            for i, a in enumerate(names)]
    return section(f"(d) TE for each direction: {g['model']}", [g],
                   "Rows: wording the heads were selected on. Columns: wording they were knocked out on. Damage is divided "
                   "by the damage from the column wording's own heads, averaged over draws and name orders first. Point "
                   "values only. * one name order only, because a cell is excluded.", flagged_cells(g),
                   table(["Selected on", *names], rows))


def random_table(g):
    control = g["random_control"]
    flagged = {tuple(x) for x in g["cells_with_nonpositive_same_wording_damage"]}
    rows = []
    for c in cell_rows(g, control.get("cells", [])):
        notes = ["excluded"] * (not c["kept"]) + ["own damage zero or negative"] * ((c["wording"], c["order"]) in flagged)
        rows.append([c["wording"], ORDER_NAMES[c["order"]], num(c["own_heads"]), num(c["random_mean"]),
                     interval(c, "random_min", "random_max"), f"{c['sets_at_least_own']} of {c['n_sets']}", ", ".join(notes)])
    rows.append(["kept cells, mean", "", num(control.get("own_heads")), num(control.get("random_mean")), "", "",
                 reason(control)])
    return section(f"(e) Own heads against random heads: {g['model']}", [g],
                   "Mean drop in logit difference on held-out prompts. Random sets are matched by layer to the cell's own "
                   "heads.",
                   table(["Wording", "Name order", "Own heads", "Random sets, mean", "Random sets, range",
                          "Random sets at least as damaging", "Notes"], rows))


def similarity_table(primaries):
    rows = []
    for g in primaries:
        for key, label in (("top_k_jaccard", f"top-{g['k']} overlap (Jaccard)"),
                           ("score_spearman", "rank correlation of head scores (Spearman)")):
            s = g[key]
            rows.append([g["model"], label, num(s.get("between_wordings")), num(s.get("same_wording")),
                         num(s.get("difference")), interval(s, "difference_lo", "difference_hi"), reason(s)])
    return section("(f) Similarity of the selected heads", primaries,
                   "Always draw 1 against draw 2. The same-wording value is the reference for the value between "
                   "wordings. Descriptive.",
                   table(["Model", "Measure", "Between wordings", "Same wording", "Difference",
                          "95% jackknife interval of the difference", "Notes"], rows))


def noise_table(models):
    """How much the damage on a wording changes when its own heads are selected again on a second discovery draw."""
    rows = []
    for model, groups in models.items():
        for k in (3, 5, 10):
            if (k, "donor") not in groups:
                rows.append([model, k, *["not run"] * 6, "not in the input files"])
                continue
            n = groups[k, "donor"]["same_wording_noise"]
            identical = f"{n['cells_with_identical_heads']} of {n['n_cells']}" if "n_cells" in n else "undefined"
            rows.append([model, k, identical, *("exactly 0" if n.get(key) == 0 else num(n.get(key)) for key in (
                "mean_damage", "mean_abs_difference", "mean_abs_difference_relative", "sd_one_draw",
                "sd_one_draw_relative")), reason(n)])
    return section("(g) Noise reference", [g for groups in models.values() for (_, a), g in groups.items() if a == "donor"],
                   f"Damage from a wording's own heads, selected on draw 1 against draw 2, {ABLATION_NAMES['donor']}. A "
                   "difference of exactly 0 with identical heads in every kept cell means that the second selection gave no "
                   "noise at that k. Relative values are divided by the mean damage.",
                   table(["Model", "k", "Kept cells with identical heads in both draws", "Mean damage",
                          "Mean absolute difference between draws", "Relative to mean damage", "SD of one draw",
                          "Relative to mean damage", "Notes"], rows))


# --- figures ---

def panels(primaries, width, height, **kw):
    fig, axes = plt.subplots(1, len(primaries), figsize=(width * len(primaries), height), squeeze=False,
                             layout="constrained", **kw)
    if "synthetic" in primaries[0]["model"].lower():
        fig.suptitle(SYNTHETIC_MARK, fontweight="bold")
    return fig, axes[0]


def te_figure(primaries):
    fig, (ax,) = panels(primaries[:1], 6, 1.6 + 0.5 * len(primaries))
    for y, g in enumerate(primaries):
        t = g["te_jackknife"]
        if t["te"] is None:
            ax.text(0.5, y, "undefined", transform=ax.get_yaxis_transform(), ha="center", va="center")
            continue
        if t["lo"] is None or t["hi"] is None:
            ax.annotate("interval undefined", (t["te"], y), xytext=(0, 8), textcoords="offset points", ha="center")
        else:
            ax.errorbar(t["te"], y, xerr=[[t["te"] - t["lo"]], [t["hi"] - t["te"]]], color="black", capsize=4)
        ax.plot(t["te"], y, "o", color="black")
    ax.axvline(primaries[0]["margin"], color="black", linestyle="--", linewidth=1,
               label=f"margin fixed in advance ({primaries[0]['margin']:.2f})")
    ax.axvline(1, color="grey", linestyle=":", linewidth=1, label="as damaging as the wording's own heads (1.00)")
    ax.set_yticks(range(len(primaries)), [g["model"] for g in primaries])
    ax.set_ylim(len(primaries) - 0.5, -0.5)
    ax.set_xlabel("Transfer efficiency across wordings, with 95% interval")
    fig.legend(loc="outside lower center", fontsize=8, ncols=2, frameon=False)
    return fig


def heatmap_figures(primaries):
    """{model: figure}. One figure each, because two panels of 16 x 16 numbers are too small to read side by side."""
    tables = []
    for g in primaries:
        names, at = display_order(g)
        te = direction_te(g)[0][np.ix_(at, at)]
        np.fill_diagonal(te, np.nan)
        tables.append((names, te))
    # One symmetric scale for all models, so that equal colours mean equal values.
    largest = max([abs(x - 1) for _, te in tables for x in te[np.isfinite(te)]] + [0.05])
    reach = min(largest, COLOUR_REACH)
    norm = TwoSlopeNorm(1, 1 - reach, 1 + reach)
    figures = {}
    for g, (names, te) in zip(primaries, tables):
        fig, (ax,) = panels([g], 7.2, 7.8)
        ax.set_facecolor("0.85")
        image = ax.imshow(np.ma.masked_invalid(te), cmap="PuOr", norm=norm)
        for (i, j), x in np.ndenumerate(te):
            text = "own" if i == j else "n/a" if np.isnan(x) else f"{x:.2f}" if abs(x) < 10 else f"{x:.0f}"
            dark = np.isfinite(x) and abs(x - 1) > 0.6 * reach
            ax.text(j, i, text, ha="center", va="center", fontsize=7.5, color="white" if dark else "black")
        edge = sum(w in LEXICAL for w in names) - 0.5  # between the lexical and the clause-level wordings
        ax.axhline(edge, color="black", linewidth=1)
        ax.axvline(edge, color="black", linewidth=1)
        ax.set_xticks(range(len(names)), names)
        ax.set_yticks(range(len(names)), names)
        ax.set_xlabel("Wording the heads were knocked out on")
        ax.set_ylabel("Wording the heads were selected on")
        ax.set_title(g["model"])
        fig.colorbar(image, ax=ax, location="bottom", shrink=0.8, extend="both" if largest > reach else "neither",
                     label="Transfer efficiency (1 = as damaging as the knocked-out wording's own heads; n/a = undefined)")
        figures[g["model"]] = fig
    return figures


def random_figure(primaries):
    rows = max(len(g["random_control"].get("cells", [])) for g in primaries)
    fig, axes = panels(primaries, 4.6, max(5.4, 1.6 + 0.21 * rows))
    for ax, g in zip(axes, primaries):
        ax.set_title(g["model"])
        ax.set_xlabel("Mean drop in logit difference")
        cells = cell_rows(g, g["random_control"].get("cells", []))
        if not cells:
            ax.text(0.5, 0.5, "undefined: no random-head records", transform=ax.transAxes, ha="center")
            ax.set_yticks([])
            continue
        y = np.arange(len(cells))
        own, mean, low, high = (np.array([c[key] for c in cells], float)
                                for key in ("own_heads", "random_mean", "random_min", "random_max"))
        ax.hlines(y, low, high, color="grey", linewidth=2, label="random sets, range")
        ax.plot(mean, y, "s", color="black", markerfacecolor="white", label="random sets, mean")
        ax.plot(own, y, "o", color="black", label="the cell's own heads")
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_yticks(y, [f"{c['wording']}, {ORDER_NAMES[c['order']]}" + ("" if c["kept"] else " (excluded)")
                          for c in cells])
        ax.invert_yaxis()
    axes[0].set_ylabel("Wording and name order\n(IO: the correct name, S: the repeated name)")
    handles = {label: h for ax in axes for h, label in zip(*ax.get_legend_handles_labels())}
    fig.legend(handles.values(), handles.keys(), loc="outside lower center", fontsize=8, ncols=3, frameon=False)
    return fig


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("inputs", nargs="+", type=Path, help="JSON files written by analyse.py")
    p.add_argument("--out", type=Path, required=True, help="new folder for the tables and figures")
    a = p.parse_args(argv)
    try:
        models = load(a.inputs)
        a.out.mkdir(parents=True)  # a new folder, so that files from two reports never mix
    except (ValueError, FileExistsError) as error:
        sys.exit(f"refused: {error}")

    primaries = [groups[PRIMARY] for groups in models.values()]
    prefix = "SYNTHETIC_" if "synthetic" in primaries[0]["model"].lower() else ""
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 9})  # 42 keeps the text in the PDF selectable
    drawn = {"fig_te": te_figure(primaries), "fig_random": random_figure(primaries),
             **{f"fig_directions_{model}": fig for model, fig in heatmap_figures(primaries).items()}}
    figures = []
    for name, fig in drawn.items():
        for suffix in ("png", "pdf"):
            figures.append(f"{prefix}{name}.{suffix}")
            fig.savefig(a.out / figures[-1], dpi=200)
        plt.close(fig)

    parts = [primary_table(primaries), *map(accuracy_table, primaries), *map(secondary_table, models.values()),
             *map(direction_table, primaries), *map(random_table, primaries), similarity_table(primaries),
             noise_table(models), section("Figures", primaries, "\n".join(f"- {name}" for name in figures))]
    (a.out / f"{prefix}tables.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    print(f"wrote {prefix}tables.md and {len(figures)} figure files to {a.out}")


if __name__ == "__main__":
    main()
