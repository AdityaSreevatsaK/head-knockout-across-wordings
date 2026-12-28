"""Count the finished units and records of full-run files, without printing any score, head or damage.

    python -I code/check_counts.py RUN.jsonl [MORE.jsonl ...]

Expected per file, from plan.md: 32 cells; clean, knockout and random units once per cell, score units once per cell
and draw (160 units, or 64 for a knockout-only file, which has no clean or score units).
"""
import json
import sys
from collections import Counter

for path in sys.argv[1:]:
    units, records, waiting, values, bad = Counter(), Counter(), Counter(), Counter(), 0
    sources, sets, ids = Counter(), Counter(), Counter()
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)  # a broken line is an error here
            kind = r["type"]
            if kind == "meta":
                meta = r
            elif kind == "cell_done":
                bad += waiting.pop(r["cell"], 0) != r["records"]
                units[r["cell"].split("|")[0]] += 1
                ids[r["cell"]] += 1
            elif "cell" in r:
                waiting[r["cell"]] += 1
                records[kind] += 1
                for name in ("ld", "drops", "mean_scores"):
                    if name in r:
                        values[f"{kind}: {len(r[name])} {name}"] += 1
                if kind == "knockout":
                    sources[r["eval_wording"], r["eval_order"], r["k"]] += 1
                    ids["set size", r["k"], len(r["heads"])] += 0
                if kind == "random":
                    sets[r["wording"], r["order"]] += 1
            else:
                records[f"other: {kind}"] += 1
    repeated = [k for k, n in ids.items() if n > 1]
    print(path.replace("\\", "/").split("/")[-1])
    print("  model", meta["settings"]["model"], "| ablation", meta["ablation"], "| kind", meta["kind"])
    print("  plan", meta["plan"]["sha256"], "| machine", meta["settings"].get("machine"))
    print("  finished units", dict(units), sum(units.values()), "| units with a wrong record count", bad,
          "| unfinished", len(waiting), "| repeated", len(repeated))
    print("  records", dict(records))
    print("  values per record", dict(values))
    print("  knockout records per evaluation cell and k", dict(Counter(sources.values())),
          "| random sets per cell", dict(Counter(sets.values())))
