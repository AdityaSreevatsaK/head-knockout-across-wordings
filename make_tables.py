"""Write the result tables of the paper, with its numbers and rounding, from the JSON files of the analyses.

    python make_tables.py RESULTS_FOLDER NEW_FILE.md

reproduce.py calls this. Tables 1, 7, 8 and 16 hold no results of the analyses, so they are not here (see README.md).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "track2-head-stability" / "code"))
from analyse import CLAUSE, LEXICAL, direction_te  # noqa: E402

MODELS = {"gpt2": "GPT-2 small", "pythia-160m": "Pythia-160M"}
ORDERS = {"ABBA": "IO first", "BABA": "S first"}
RUNS = {"second": "second run", "main": "main run"}


def num(x, digits=3):
    return f"{x:z.{digits}f}"  # z: no "-0.000"


def interval(t, lo="lo", hi="hi"):
    return f"{num(t[lo])} to {num(t[hi])}"


def te(t):
    return f"{num(t['te'])} ({interval(t)})"


def point(key):
    return lambda g: num(g[key]["te"])


def full(key):
    return lambda g: te(g[key])


def table(title, header, rows):
    lines = [header, ["---"] * len(header), *rows]
    return f"## {title}\n\n" + "\n".join("| " + " | ".join(map(str, line)) + " |" for line in lines)


def identical(g):
    n = g["same_wording_noise"]
    return f"{n['cells_with_identical_heads']} of {n['n_cells']}"


def own_damage(g, wording, order=None):
    """Damage from a wording's own heads, averaged over the kept name orders or for one of them."""
    i = g["wordings"].index(wording)
    if order is None:
        return num(direction_te(g)[1][i, i], 2)
    return num(g["cell_means_order_sel_eval"][g["orders"].index(order)][i][i], 2)


LOWEST = {"Lowest single direction": lambda g: f"{g['lowest_direction']['source']} to {g['lowest_direction']['target']}",
          "Its TE": lambda g: num(g["lowest_direction"]["te"]),
          "Target's own damage": lambda g: num(g["lowest_direction"]["target_own_damage"])}
CLAUSE_PAIRS = {"TE, pairs with a clause-level wording": point("te_involving_clause")}
OVERLAP = {"Top-5 overlap between wordings": lambda g: num(g["top_k_jaccard"]["between_wordings"]),
           "Top-5 overlap within a wording": lambda g: num(g["top_k_jaccard"]["same_wording"])}
CHECKS = {"TE, bootstrap interval": lambda g: interval(g["te_bootstrap"]),
          "TE without exclusions": full("te_without_exclusions"),
          "TE from draw 1 only": lambda g: num(g["te_by_draw"][0]),
          "TE from draw 2 only": lambda g: num(g["te_by_draw"][1]),
          "Cells with zero or negative own-heads damage": lambda g: len(g["cells_with_nonpositive_same_wording_damage"])}
GROUPS = {"TE within lexical wordings": point("te_within_lexical"),
          "TE within clause-level wordings": point("te_within_clause"),
          "TE, lexical to clause-level": point("te_lexical_to_clause"),
          "TE, clause-level to lexical": point("te_clause_to_lexical")}
OTHERS = {"TE without cl4": full("te_without_cl4"), "TE across name order, same wording": full("te_name_order")}
SECOND_RUN = {**CLAUSE_PAIRS, **LOWEST, **CHECKS,
              "Damage, random sets": lambda g: num(g["random_control"]["random_mean"]),
              "Kept cells with identical heads in both draws": identical,
              "Mean absolute difference between draws": lambda g: num(g["same_wording_noise"]["mean_abs_difference"]),
              "SD of one draw": lambda g: num(g["same_wording_noise"]["sd_one_draw"]),
              **OVERLAP, **GROUPS, **{label: point(key) for label, key in (
                  ("TE without exclusions", "te_without_exclusions"), ("TE without cl4", "te_without_cl4"),
                  ("TE across name order, same wording", "te_name_order"))},
              "In the text: interval of TE across name order": lambda g: interval(g["te_name_order"]),
              "In the text: interval of the overlap difference":
                  lambda g: interval(g["top_k_jaccard"], "difference_lo", "difference_hi")}


def rows_of(functions, groups):
    return [[label, *(value(g) for g in groups)] for label, value in functions.items()]


def cl8_row(label, key, runs):
    return [label, *(num(r["cl8"][key]) if isinstance(r["cl8"][key], float) else r["cl8"][key] for r in runs)]


def main(folder, out):
    def load(name):
        return json.loads((folder / name).read_text("utf-8"))

    # g[run, model, k, ablation]: one result of analyse.py
    g = {(run, r["model"], r["k"], r["ablation"]): r for run, name in (("main", "full_main.json"), ("second", "full_mean.json"))
         for r in load(name)["results"]}
    five = [g["main", m, 5, "donor"] for m in MODELS]
    explored = [load("explore_main.json")["results"][m] for m in MODELS]
    compared = load("explore_full_mean.json")["results"]
    names, wordings = list(MODELS.values()), LEXICAL + CLAUSE
    by_run = [(m, run, ablation) for m in MODELS for run, ablation in (("second", "mean"), ("main", "donor"))]
    run_names = [f"{MODELS[m]}, {RUNS[run]}" for m, run, _ in by_run]

    def both(k, ablation):
        return [te(g["main", m, k, ablation]["te_jackknife"]) for m in MODELS]

    cl8 = [compared[m]["runs"][ablation] for m, _, ablation in by_run]
    cl8_rows = [cl8_row("TE of the heads chosen on cl8, tested on the other wordings", "te_cl8_heads_on_others", cl8),
                cl8_row("TE of the other wordings' heads, tested on cl8", "te_other_heads_on_cl8", cl8),
                cl8_row("Directions with TE below 0.90, of 240", "n_below", cl8),
                cl8_row("Of these, directions that involve cl8", "n_below_with_cl8", cl8),
                cl8_row("TE with cl8 left out", "te_without_cl8", cl8)]
    ends = [r["cl8"]["te_one_other_left_out"] for r in cl8]
    left_out = ["TE with any one other wording left out, range", *(f"{num(e['min'][1])} to {num(e['max'][1])}" for e in ends)]

    parts = [
        "# The result tables of the paper",
        "Written by `make_tables.py`. TE is transfer efficiency, with its 95% jackknife interval in brackets.",
        table("Table 2. TE for the three set sizes, main run", ["", *names], [
            ["TE, 5 heads (planned)", *both(5, "donor")],
            ["Decision for 5 heads (planned)", *(f"{x['te_jackknife']['decision']} {x['margin']:.2f}" for x in five)],
            ["TE, 3 heads", *both(3, "donor")], ["TE, 10 heads", *both(10, "donor")],
            ["Damage, other wordings' heads", *(num(x["te_jackknife"]["cross_damage"]) for x in five)],
            ["Damage, own heads", *(num(x["te_jackknife"]["same_damage"]) for x in five)],
            *rows_of({**CLAUSE_PAIRS, **LOWEST, **OVERLAP}, five)]),
        table("Table 3. The wording cl8, main run (exploratory)", ["", *names],
              [[row[0], row[2], row[4]] for row in (*cl8_rows, left_out)]),
        table("Table 4. TE by number of shared heads (exploratory)",
              ["Heads shared, of 5", *(f"{n}, {what}" for n in names for what in ("pairs", "TE"))],
              [[shared, *(x for e in explored for x in (e["by_shared_heads"][shared]["n_pairs"],
                                                       num(e["by_shared_heads"][shared]["te"])))]
               for shared in sorted({s for e in explored for s in e["by_shared_heads"]})]),
        table("Table 5. Other descriptive analyses, main run", ["", *names], [
            *([f"{k} heads, mean ablation for knocking out only", *both(k, "mean_knockout_only")] for k in (3, 5, 10)),
            *rows_of({**GROUPS, **OTHERS}, five)]),
        table("Table 6. Second run beside the main run", ["Model", "Heads", "Damage, other wordings' heads",
                                                         "Damage, own heads", "TE, second run", "TE, main run"], [
            [MODELS[m], k, num(t["cross_damage"]), num(t["same_damage"]), te(t), te(g["main", m, k, "donor"]["te_jackknife"])]
            for m in MODELS for k in (3, 5, 10) for t in [g["second", m, k, "mean"]["te_jackknife"]]]),
        table("Table 9. Damage from a wording's own heads, draw 1 against draw 2",
              ["Model", "Heads", "Kept cells with identical heads", "Mean own-heads damage", "Mean absolute difference",
               "Relative to mean damage", "SD of one draw", "Relative to mean damage"], [
                  [MODELS[m], k, identical(x), *(num(x["same_wording_noise"][key]) for key in (
                      "mean_damage", "mean_abs_difference", "mean_abs_difference_relative", "sd_one_draw",
                      "sd_one_draw_relative"))]
                  for m in MODELS for k in (3, 5, 10) for x in [g["main", m, k, "donor"]]]),
        table("Table 10. Checks on the main result", ["", *names], rows_of(CHECKS, five)),
        table("Table 11. Similarity of head sets and scores",
              ["Model", "Measure", "Between wordings", "Same wording, two draws", "Difference", "95% interval of the difference"],
              [[n, label, num(s["between_wordings"]), num(s["same_wording"]), num(s["difference"]),
                interval(s, "difference_lo", "difference_hi")]
               for n, x in zip(names, five) for label, s in (("Overlap of top 5 (Jaccard)", x["top_k_jaccard"]),
                                                             ("Rank correlation of head scores", x["score_spearman"]))]),
        table("Table 12. Performance without knockout",
              ["Wording", "Name order", *(f"{n}, {what}" for n in names for what in ("accuracy", "logit difference", "kept"))],
              [[w, label, *(v for x in five for c in x["cells"] if (c["wording"], c["order"]) == (w, o)
                            for v in (num(c["accuracy"]), num(c["mean_ld"]), "yes" if c["kept"] else "no"))]
               for w in wordings for o, label in ORDERS.items()]),
        table("Table 13. Damage from 5 own heads", ["Wording", *(f"{n}{what}" for n in names for what in ("", ", S first only"))],
              [[w, *(own_damage(x, w, o) for x in five for o in (None, "BABA"))] for w in wordings]),
        table("Table 14. Second run beside the main run, 5 heads", ["", *run_names],
              rows_of(SECOND_RUN, [g[run, m, 5, ablation] for m, run, ablation in by_run])),
        table("Table 15. The wording cl8 in both runs (exploratory)", ["", *run_names], cl8_rows),
    ]
    out.write_text("\n\n".join(parts) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
