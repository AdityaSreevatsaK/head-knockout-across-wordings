"""Runner for the head-stability study. Run it from ai-studies/ through the heavy-job lock:

    python -m shared.heavyjob python track2-head-stability/code/run_study.py selftest
    python -m shared.heavyjob python track2-head-stability/code/run_study.py pilot --model gpt2
        [--stage clean --cells ...]
    python -m shared.heavyjob python track2-head-stability/code/run_study.py full --model gpt2 [--stage S] [--cells ...]

pilot  pilot names only. Heads can be evaluated only on the wording and name order they were selected on.
       Head identities and scores are kept out of the log file, because they would show the overlap between wordings.
full   refused unless plan.md is frozen and unchanged and the settings are the PLANNED ones. Finished units are skipped
       when the command is repeated on the same machine and, on GitHub Actions, in the same job attempt.

A unit is the smallest piece that is saved or redone: one cell (wording x name order), or one cell and draw for scores.
Its records are written together once it is computed, followed by a "cell_done" record. Without a matching cell_done
record a unit does not count; complete_units() applies that rule.
"""
import argparse
import hashlib
import json
import math
import os
import platform
import random
import shutil
import sys
import time
from itertools import product
from pathlib import Path
from typing import NamedTuple
from unittest import mock

import torch

CODE = Path(__file__).resolve().parent
TRACK = CODE.parent
sys.path.insert(0, str(TRACK.parent))
import ablate  # noqa: E402  (before transformers: it replaces the version check that fails here)
import prompts  # noqa: E402
import transformers  # noqa: E402
from shared.runlog import RunLog, freeze_plan  # noqa: E402

PINNED = {  # model: (revision, sha256 of model.safetensors), as recorded in status.md
    "gpt2": ("607a30d783dfa663caf39e06633721c8d4cfcd7e",
             "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"),
    "pythia-160m": ("50f5173d932e8e61f858120bcb800b97af589f46",
                    "29d2e457a664e41c12c735f20a36dc0956a665f614a54ce5db21a32e75965270"),
}
SYNTHETIC = "synthetic"  # small random-weight model for the self-test; it carries no information about the study

CELLS = tuple(product(prompts.WORDINGS, prompts.ORDERS))
PILOT_CELLS = tuple(product(("lex1", "cl2"), prompts.ORDERS))
DRAWS = (1, 2)
KS = (3, 5, 10)
RANDOM_K = 5
RANDOM_SETS = 20
PLANNED = {"n_discovery": 100, "n_heldout": 100, "seed": 0}  # plan.md. Twin of PLANNED in analyse.py.
MIN_ACCURACY, MIN_LD = 0.80, 1.0  # plan.md, "Exclusions". Twins of the same names in analyse.py.
HEAD_DETAILS = ("mean_scores", "scores", "heads")  # record fields that never reach a pilot log
STAGES = ("clean", "scores", "knockout", "random")
# mean_knockout_only: heads selected with donor replacement, then knocked out with mean ablation.
ABLATIONS = ("donor", "mean", "mean_knockout_only")


class CrossCellError(RuntimeError):
    """Heads selected on one cell were about to be evaluated on another where that is not allowed."""


class Selection(NamedTuple):
    heads: tuple  # ((layer, head), ...)
    cell: tuple  # the (wording, order) the heads were selected on


class Target(NamedTuple):
    cell: tuple
    batch: dict
    clean: ablate.Clean
    donor: torch.Tensor


# --- head sets ---

def top_heads(mean_scores, k, n_heads):
    """The k best heads, best first. Ties go to the lower layer, then the lower head, which is the lower index."""
    best = sorted(range(len(mean_scores)), key=lambda i: (-mean_scores[i], i))[:k]
    return tuple(divmod(i, n_heads) for i in best)


def random_heads(selected, n_heads, rng):
    """Random heads with the same number per layer as `selected`.

    Selected heads are used only in a layer that has too few others.
    """
    out = []
    for layer in sorted({layer for layer, _ in selected}):
        own = [h for la, h in selected if la == layer]
        others = [h for h in range(n_heads) if h not in own]
        picked = rng.sample(others, min(len(own), len(others)))
        picked += rng.sample(own, len(own) - len(picked))
        out += [(layer, h) for h in sorted(picked)]
    return tuple(out)


# --- the computer ---

def machine():
    """Tells one computer or hosted job from another, so that their results are never mixed. No host or user name."""
    cpu = platform.processor()
    if sys.platform == "linux":
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            cpu = next((line.split(":", 1)[1].strip() for line in f if line.startswith("model name")), "unknown")
    job = ("GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT", "RUNNER_NAME")
    return {"cpu": cpu, **{name: os.environ[name] for name in job if name in os.environ}}


def peak_memory_mb():
    """Peak resident memory of this process, or None where it cannot be measured."""
    if sys.platform == "linux":
        import resource
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    try:
        import psutil
        return round(psutil.Process().memory_info().peak_wset / 2**20)  # this field exists on Windows only
    except (ImportError, AttributeError):
        return None


# --- log files ---

def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _parsed_lines(path):
    """Records up to the first line that is not valid JSON, which a crash while writing can leave at the end."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                return


def complete_units(path):
    """{unit id: its records} for the finished units of one run file."""
    pending, done = {}, {}
    for record in _parsed_lines(path):
        if record["type"] == "cell_done":
            records = pending.pop(record["cell"], [])
            if len(records) == record["records"]:
                done[record["cell"]] = records
        elif "cell" in record:
            pending.setdefault(record["cell"], []).append(record)
    return done


def without_head_details(record):
    """The record as a pilot log may hold it (see "Pilot limits" in plan.md)."""
    kept = {k: v for k, v in record.items() if k not in HEAD_DETAILS}
    return kept if len(kept) == len(record) else {**kept, "head_details": "withheld for blinding"}


def finished_earlier(log_path):
    """Finished units from other files of the same kind with the same plan hash and settings.

    The settings include the machine, so units from another computer or hosted job are never reused."""
    def plan_hash(meta):
        return meta["plan"] and meta["plan"]["sha256"]

    mine, done = next(_parsed_lines(log_path)), {}
    for path in sorted(log_path.parent.glob("*.jsonl")):
        meta = next(_parsed_lines(path), {}) if path != log_path else {}
        if meta.get("kind") != mine["kind"] or meta.get("settings", {}).get("model") != mine["settings"]["model"]:
            continue
        differs = [k for k in mine["settings"] if meta["settings"].get(k) != mine["settings"][k]]
        if plan_hash(meta) != plan_hash(mine):
            differs.append("plan")
        if differs:
            print(f"not resuming from {path.name}: different {', '.join(differs)}", flush=True)
            continue
        for unit, records in complete_units(path).items():
            done.setdefault(unit, records)
    return done


# --- models ---

def load_model(name):
    if name == SYNTHETIC:
        torch.manual_seed(0)
        config = transformers.GPT2Config(vocab_size=50257, n_positions=32, n_embd=48, n_layer=3, n_head=12)
        return ablate.HeadModel(ablate.GPT2LMHeadModel(config).eval())
    found = sha256(ablate.MODELS_DIR / name / "model.safetensors")
    if found != PINNED[name][1]:
        raise RuntimeError(f"{name}: model.safetensors is not the pinned file (sha256 {found})")
    return ablate.load(name)


# --- the runner ---

class Runner:
    def __init__(self, track, mode, kind, model, n=100, n_heldout=100, seed=0, threads=4, ablation="donor", **meta):
        """For kind "full", settings that are not PLANNED are refused first, then RunLog checks the frozen plan. Both
        come before any model work."""
        if mode not in ("pilot", "full"):
            raise ValueError("mode must be pilot or full")
        torch.set_num_threads(threads)
        revision, weights = PINNED.get(model, (None, None))
        settings = {
            "mode": mode, "model": model, "revision": revision, "weights_sha256": weights, "seed": seed,
            "n_discovery": n, "n_heldout": n_heldout, "ks": KS, "random_k": RANDOM_K, "random_sets": RANDOM_SETS,
            "code_sha256": {f: sha256(CODE / f) for f in ("prompts.py", "ablate.py", "run_study.py")},
            "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
            "machine": machine(),
        }
        differs = [f"{k} = {settings[k]}, planned {v}" for k, v in PLANNED.items() if settings[k] != v]
        if kind == "full" and model != SYNTHETIC and differs:
            raise RuntimeError(f"settings differ from plan.md: {'; '.join(differs)}")
        self.log = RunLog(track, model, kind, seed, settings=settings, ablation=ablation,
                          threads=torch.get_num_threads(), **meta)
        self.mode, self.kind, self.model, self.ablation = mode, kind, model, ablation
        self.n, self.n_heldout, self.seed = n, n_heldout, seed
        self.done = finished_earlier(self.log.path) if mode == "full" else {}
        self.cost = {}  # stage: [units, seconds, prompt runs], for this process only
        self.lm = load_model(model)

    # --- the guard and the only route to a knockout ---

    def _check_allowed(self, selection, target_cell):
        """Heads may leave their own cell only in full mode under a frozen plan, or on the synthetic model."""
        cross_ok = self.mode == "full" and (self.kind == "full" or self.model == SYNTHETIC)
        if selection.cell != target_cell and not cross_ok:
            raise CrossCellError(f"heads selected on {selection.cell} must not be evaluated on {target_cell} "
                                 f"in {self.mode} mode, kind {self.kind}")

    def damage(self, selection, target):
        """Drop in logit difference per held-out prompt when the selected heads are replaced together."""
        self._check_allowed(selection, target.cell)
        b = target.batch
        return self._finite(self.lm.knockout(b["clean"], target.donor, selection.heads, b["io_ids"], b["s_ids"],
                                             clean=target.clean))

    # --- inputs ---

    def _prompts(self, cell, role):
        """role is draw 1, draw 2 or "heldout". Pilot mode always uses the pilot pool.

        Held-out tuples are the same in every cell. Discovery tuples are sampled independently for every cell and draw,
        because an unlucky shared draw would shift all wordings together (see "Pools" in plan.md).
        """
        pool = "pilot" if self.mode == "pilot" else "heldout" if role == "heldout" else "discovery"
        tokenizer_of = "gpt2" if self.model == SYNTHETIC else self.model
        n, stream = (self.n_heldout, "heldout") if role == "heldout" else (self.n, "|".join((*cell, str(role))))
        return prompts.build(tokenizer_of, *cell, pool, stream, n, self.seed)

    def _target(self, cell):
        """Held-out prompts of a cell with cached clean and donor runs: 2 prompt runs per prompt."""
        batch = self._prompts(cell, "heldout")
        donor = (self.lm.run_clean(batch["donor"]).z if self.ablation == "donor"
                 else self.lm.mean_z(batch["donor"]))
        return Target(cell, batch, self.lm.run_clean(batch["clean"]), donor)

    def _selection(self, cell, draw, k):
        unit = self._unit("scores", cell, draw)
        if unit not in self.done:
            raise RuntimeError(f"no finished head scores for {unit}: run the scores stage for every cell first")
        record = next(r for r in self.done[unit] if r["type"] == "scores")
        return Selection(top_heads(record["mean_scores"], k, self.lm.n_heads), (record["wording"], record["order"]))

    # --- saving ---

    def _unit(self, stage, cell, draw=None, ablation=None):
        parts = [stage, self.model, *cell]
        if stage != "clean":  # clean performance does not depend on the ablation
            parts.append(ablation or self.ablation)
        return "|".join(parts + ([f"draw{draw}"] if draw else []))

    @staticmethod
    def _finite(values):
        if not torch.isfinite(values).all():
            raise RuntimeError("non-finite value in model output")
        return values

    def _run_unit(self, stage, cell, draw, compute):
        """compute() returns (records, prompt runs). Nothing is written until it has returned.

        self.done always keeps the head details, which later stages and pilot_summary() need.
        """
        unit = self._unit(stage, cell, draw)
        if unit in self.done:
            return
        start = time.perf_counter()
        records, runs = compute()
        seconds = time.perf_counter() - start
        records = [{**r, "cell": unit} for r in records]
        for record in records:
            self.log.write(without_head_details(record) if self.mode == "pilot" else record)
        self.log.write({"type": "cell_done", "cell": unit, "records": len(records), "seconds": round(seconds, 3),
                        "prompt_runs": runs})
        self.done[unit] = records
        cost = self.cost.setdefault(stage, [0, 0.0, 0])
        for i, x in enumerate((1, seconds, runs)):
            cost[i] += x
        print(f"done {unit}: {seconds:.1f} s, {runs} prompt runs", flush=True)

    # --- stages ---

    def run_clean(self, cell):
        def compute():
            b = self._prompts(cell, "heldout")
            logits, i = self.lm.run_clean(b["clean"]).logits, torch.arange(self.n_heldout)
            ld = self._finite(logits[i, b["io_ids"]] - logits[i, b["s_ids"]])
            return [{"type": "clean", "model": self.model, "wording": cell[0], "order": cell[1],
                     "ld": ld.tolist()}], self.n_heldout
        self._run_unit("clean", cell, None, compute)

    def run_scores(self, cell, draw):
        label = {"model": self.model, "ablation": self.ablation, "wording": cell[0], "order": cell[1], "draw": draw}

        def compute():
            if self.ablation == "mean_knockout_only":
                # analyse.py looks up the scores behind each ablation's head sets, so they are repeated under this name.
                source = self._unit("scores", cell, draw, "donor")
                if source not in self.done:
                    raise RuntimeError(f"no finished donor scores for {source}: run --ablation donor --stage scores")
                record = next(r for r in self.done[source] if r["type"] == "scores")
                return [{**record, "ablation": self.ablation, "copied_from": source}], 0
            b = self._prompts(cell, draw)
            donor = b["donor"] if self.ablation == "donor" else self.lm.mean_z(b["donor"])
            scores = self._finite(self.lm.head_scores(b["clean"], donor, b["io_ids"], b["s_ids"])).double()
            return [{"type": "scores", **label, "mean_scores": scores.mean(0).tolist()},
                    {"type": "score_matrix", **label,
                     "scores": [[round(x, 5) for x in row] for row in scores.tolist()]}], self.n * (2 + scores.shape[1])
        self._run_unit("scores", cell, draw, compute)

    def run_knockout(self, cell, sources):
        """Heads selected on every source cell, both draws and every k, evaluated on `cell`."""
        def compute():
            chosen = [(draw, k, self._selection(source, draw, k)) for source, draw, k in product(sources, DRAWS, KS)]
            for _, _, selection in chosen:
                self._check_allowed(selection, cell)
            target, by_set, records = self._target(cell), {}, []
            for draw, k, selection in chosen:
                key = frozenset(selection.heads)
                if key not in by_set:
                    by_set[key] = self.damage(selection, target).tolist()
                records.append({"type": "knockout", "model": self.model, "k": k, "ablation": self.ablation,
                                "sel_wording": selection.cell[0], "sel_order": selection.cell[1], "draw": draw,
                                "eval_wording": cell[0], "eval_order": cell[1], "heads": selection.heads,
                                "drops": by_set[key]})
            return records, self.n_heldout * (2 + len(by_set))
        self._run_unit("knockout", cell, None, compute)

    def run_random(self, cell):
        """Half of the random sets are matched to the cell's own draw 1 heads and half to its draw 2 heads."""
        def compute():
            target, records = self._target(cell), []
            for i in range(RANDOM_SETS):
                draw = DRAWS[i * len(DRAWS) // RANDOM_SETS]
                own = self._selection(cell, draw, RANDOM_K)
                rng = random.Random(f"random|{self.model}|{cell[0]}|{cell[1]}|{i}|{self.seed}")
                selection = Selection(random_heads(own.heads, self.lm.n_heads, rng), own.cell)
                records.append({"type": "random", "model": self.model, "k": RANDOM_K, "ablation": self.ablation,
                                "wording": cell[0], "order": cell[1], "draw": draw, "set": i, "heads": selection.heads,
                                "drops": self.damage(selection, target).tolist()})
            return records, self.n_heldout * (2 + RANDOM_SETS)
        self._run_unit("random", cell, None, compute)


def knockout_sources(cell):
    """The cells whose heads plan.md evaluates on `cell`: every wording in the same name order, itself included, and the
    same wording in the other name order."""
    return [source for source in CELLS if source[1] == cell[1] or source[0] == cell[0]]


def run_pilot(r, stage="all", cells=CELLS):
    for cell in cells:
        r.run_clean(cell)
    if stage == "clean":
        return "\n".join(clean_summary(r, cells))
    for cell, draw in product(PILOT_CELLS, DRAWS):
        r.run_scores(cell, draw)
    for cell in PILOT_CELLS:
        r.run_knockout(cell, [cell])
        r.run_random(cell)
    return pilot_summary(r)


def run_full(r, stages=STAGES, cells=CELLS):
    """Prints progress only, never results. A knockout unit always uses the heads of all its knockout_sources()."""
    for stage, cell in product(stages, cells):
        if stage == "clean":
            r.run_clean(cell)
        elif stage == "scores":
            for draw in DRAWS:
                r.run_scores(cell, draw)
        elif stage == "knockout":
            r.run_knockout(cell, knockout_sources(cell))
        else:
            r.run_random(cell)


def _mean(values):
    return math.fsum(values) / len(values)


def clean_summary(r, cells):
    """Lines with the clean performance of each cell and whether it passes the exclusion limits in plan.md."""
    lines = [f"PILOT SUMMARY {r.model}: {r.n} prompts per draw, {r.n_heldout} held-out prompts, pilot names",
             "", f"Clean        accuracy  mean logit difference  limits: {MIN_ACCURACY:.2f} and {MIN_LD:.1f}"]
    accuracies, means = [], []
    for cell in cells:
        ld = r.done[r._unit("clean", cell)][0]["ld"]
        accuracy, mean = _mean([x > 0 for x in ld]), _mean(ld)
        verdict = "pass" if accuracy >= MIN_ACCURACY and mean >= MIN_LD else "EXCLUDED"
        lines.append(f"{'/'.join(cell):<12} {accuracy:8.2f}  {mean:21.3f}  {verdict}")
        accuracies.append(accuracy)
        means.append(mean)
    return lines + [f"{'lowest':<12} {min(accuracies):8.2f}  {min(means):21.3f}"]


def pilot_summary(r):
    """Text allowed by "Pilot limits" in plan.md. Head identities and score vectors must not be added here: printed
    for several cells, they would show the overlap between wordings."""
    lines = clean_summary(r, CELLS)
    lines += ["", "Own-cell damage   k   draw 1   draw 2   difference"]
    for cell in PILOT_CELLS:
        by_key = {(rec["k"], rec["draw"]): _mean(rec["drops"]) for rec in r.done[r._unit("knockout", cell)]}
        for k in KS:
            one, two = by_key[k, 1], by_key[k, 2]
            lines.append(f"{'/'.join(cell):<16} {k:2d} {one:8.3f} {two:8.3f} {one - two:12.3f}")

    lines += ["", f"Same cell        top-{RANDOM_K} shared by draws 1 and 2   "
                  f"random sets of {RANDOM_K}: mean, min, max damage"]
    for cell in PILOT_CELLS:
        shared = set(r._selection(cell, 1, RANDOM_K).heads) & set(r._selection(cell, 2, RANDOM_K).heads)
        damage = [_mean(rec["drops"]) for rec in r.done[r._unit("random", cell)]]
        lines.append(f"{'/'.join(cell):<16} {len(shared)} of {RANDOM_K} {'':26} "
                     f"{_mean(damage):8.3f} {min(damage):8.3f} {max(damage):8.3f}")

    lines += ["", "Step       units   seconds   s per unit   prompt runs"]
    for stage, (units, seconds, runs) in r.cost.items():
        lines.append(f"{stage:<10} {units:5d} {seconds:9.1f} {seconds / units:12.2f} {runs:13d}")
    return "\n".join(lines)


# --- self-test ---

def _raises(error, call):
    try:
        call()
    except error:
        return True
    return False


def selftest():
    """Full-mode logic runs on the synthetic model only, so no real cross-wording damage is ever computed here."""
    global load_model
    start = time.perf_counter()
    tmp = TRACK / "raw" / f"selftest_{time.time_ns()}"
    small = {"n": 4, "n_heldout": 4, "threads": 2}

    def check(label, ok):
        if not ok:
            raise AssertionError(label)
        print(f"PASS  {label}", flush=True)

    try:
        tmp.mkdir(parents=True)

        scores = [0.0] * 144
        scores[7 * 12 + 1] = 2.0
        for layer, head in ((9, 0), (3, 8), (3, 2)):
            scores[layer * 12 + head] = 1.0
        check("ties go to the lower layer, then the lower head",
              top_heads(scores, 5, 12) == ((7, 1), (3, 2), (3, 8), (9, 0), (0, 0)))

        own = ((2, 1), (2, 5), (9, 0), (9, 11), (11, 3))
        sets = [random_heads(own, 12, random.Random(i)) for i in range(200)]
        check("random sets match the layer counts and avoid the selected heads",
              all(sorted(la for la, _ in s) == [2, 2, 9, 9, 11] and len(set(s)) == 5 and not set(s) & set(own)
                  for s in sets) and len(set(sets)) > 100)
        crowded = tuple((0, h) for h in range(10))
        check("a crowded layer uses its free heads first",
              {(0, 10), (0, 11)} < set(random_heads(crowded, 12, random.Random(0))))

        r = Runner(tmp / "pilot", "pilot", "pilot", SYNTHETIC, **small)
        lex1 = ("lex1", "ABBA")
        r.run_scores(lex1, 1)
        r.run_scores(lex1, 2)
        for other in (("lex2", "ABBA"), ("lex1", "BABA")):
            selection, target = r._selection(lex1, 1, 5), r._target(other)
            check(f"pilot refuses lex1/ABBA heads on {'/'.join(other)}",
                  _raises(CrossCellError, lambda: r.damage(selection, target))
                  and _raises(CrossCellError, lambda: r.run_knockout(other, [lex1])))
        r.mode, r.kind, r.model = "full", "test", "gpt2"
        check("a test run of a real model is refused too",
              _raises(CrossCellError, lambda: r.damage(selection, target)))

        r = Runner(tmp / "pilot2", "pilot", "test", SYNTHETIC, **small)
        check("the pilot runs and evaluates only on the selection cell",
              run_pilot(r).startswith("PILOT SUMMARY")
              and all((x["sel_wording"], x["sel_order"]) == (x["eval_wording"], x["eval_order"])
                      for records in r.done.values() for x in records if x["type"] == "knockout"))
        new_cells = [("lex5", "ABBA"), ("cl8", "BABA")]
        r2 = Runner(tmp / "pilot3", "pilot", "test", SYNTHETIC, **small)
        summary = run_pilot(r2, "clean", new_cells).splitlines()
        check("the clean-only pilot runs and summarises only the chosen cells",
              r2.done.keys() == {r2._unit("clean", cell) for cell in new_cells}
              and [line.split()[0] for line in summary[3:]] == ["lex5/ABBA", "cl8/BABA", "lowest"])
        written = [x for records in complete_units(r.log.path).values() for x in records]
        check("the pilot log has every unit but no head identities or scores",
              complete_units(r.log.path).keys() == r.done.keys()
              and all(("head_details" in x) == (x["type"] != "clean") for x in written)
              and not any(k in HEAD_DETAILS or (isinstance(v, (list, dict)) and k not in ("ld", "drops"))
                          for x in written for k, v in x.items()))

        plan = tmp / "frozen"
        plan.mkdir()
        (plan / "plan.md").write_text("temporary plan for the self-test", encoding="utf-8")
        real_loader, loads = load_model, []
        load_model = loads.append
        try:
            command = ["full", "--model", "gpt2", "--threads", "2"]
            check("full mode is refused without a frozen plan", _raises(SystemExit, lambda: main(command, plan)))
            freeze_plan(plan)
            check("full mode is refused with 50 prompts per draw",
                  _raises(SystemExit, lambda: main([*command, "--n", "50"], plan)))
            (plan / "plan.md").write_text("edited after the freeze", encoding="utf-8")
            check("full mode is refused when the plan changed", _raises(SystemExit, lambda: main(command, plan)))
            check("all three refusals came before any model work or log file",
                  not loads and not (plan / "raw").exists())
        finally:
            load_model = real_loader

        full = tmp / "full"
        r = Runner(full, "full", "test", SYNTHETIC, **small)
        run_full(r)
        first, path = r.done, r.log.path
        check("a full run finishes 32 clean, 64 score, 32 knockout and 32 random units",
              len(first) == 160 and complete_units(path).keys() == first.keys())
        tuples = {(cell, role): tuple(r._prompts(cell, role)["tuples"])
                  for cell in CELLS for role in (*DRAWS, "heldout")}
        check("discovery tuples differ in every cell and draw, held-out tuples are the same in every cell",
              len({t for (_, role), t in tuples.items() if role != "heldout"}) == 64
              and len({t for (_, role), t in tuples.items() if role == "heldout"}) == 1)
        knock = first[r._unit("knockout", lex1)]
        check("each evaluation cell has one record for each of 17 source cells, 2 draws and 3 k",
              len({(x["sel_wording"], x["sel_order"], x["draw"], x["k"]) for x in knock}) == len(knock) == 102)
        check("the sources are all wordings in the same name order and the same wording in the other order",
              {(x["sel_wording"], x["sel_order"]) for x in knock}
              == {(w, "ABBA") for w in prompts.WORDINGS} | {("lex1", "BABA")})

        # Cut the file inside the knockout unit of the 10th cell: 9 knockout units remain and no random unit.
        broken = r._unit("knockout", CELLS[9])
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        at = next(i for i, line in enumerate(lines) if json.loads(line).get("cell") == broken) + 40
        path.write_text("".join(lines[:at]) + lines[at][:50], encoding="utf-8")
        r = Runner(full, "full", "test", SYNTHETIC, **small)
        kept = set(r.done)
        run_full(r)
        redone = set(complete_units(r.log.path))
        check("resume keeps finished units and redoes the cut one",
              len(kept) == 105 and broken not in kept and redone == first.keys() - kept)
        check("redone units equal the originals",
              all(json.loads(json.dumps(first[u])) == complete_units(r.log.path)[u] for u in redone))
        check("other settings are not resumed",
              not Runner(full, "full", "test", SYNTHETIC, **{**small, "seed": 1}).done)
        with mock.patch.dict(os.environ, GITHUB_RUN_ID="another job"):
            other_job = Runner(full, "full", "test", SYNTHETIC, **small)
        check("units from another machine or job are not resumed", not other_job.done)

        r = Runner(full, "full", "test", SYNTHETIC, **small, ablation="mean_knockout_only")
        run_full(r, cells=CELLS)
        same_heads = [x["heads"] for x in r.done[r._unit("knockout", lex1)]] == [x["heads"] for x in knock]
        check("mean knockout only: donor-selected heads, different damage",
              same_heads and r.done[r._unit("knockout", lex1)][0]["drops"] != knock[0]["drops"])
        r = Runner(full, "full", "test", SYNTHETIC, **small, ablation="mean")
        r.run_scores(lex1, 1)
        check("mean ablation gives its own scores", r._unit("scores", lex1, 1) in r.done)

        for model in PINNED:
            r = Runner(tmp / "real", "pilot", "test", model, **small)
            r.run_clean(lex1)
            check(f"{model}: pinned weights load and give {small['n_heldout']} clean logit differences",
                  len(r.done[r._unit("clean", lex1)][0]["ld"]) == small["n_heldout"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"all self-tests passed in {time.perf_counter() - start:.1f} s")


# --- command line ---

def _cell(text):
    cell = tuple(text.split("/"))
    if cell not in CELLS:
        raise argparse.ArgumentTypeError(f"unknown cell {text!r}; use for example lex1/ABBA")
    return cell


def main(argv=None, track=TRACK):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("selftest")
    for name, stages in (("pilot", ("all", "clean")), ("full", ("all", *STAGES))):
        s = sub.add_parser(name)
        s.add_argument("--model", required=True, choices=list(PINNED))
        s.add_argument("--n", type=int, default=100, help="prompts per draw used for head scores")
        s.add_argument("--n-heldout", type=int, default=100, help="prompts used for clean runs and knockouts")
        s.add_argument("--seed", type=int, default=0)
        s.add_argument("--threads", type=int, default=4)
        s.add_argument("--stage", choices=stages, default="all")
        s.add_argument("--cells", type=_cell, nargs="+", default=list(CELLS),
                       help="for example lex1/ABBA; default all 32. In a pilot, only with --stage clean")
    s.add_argument("--ablation", choices=ABLATIONS, default="donor")
    a = p.parse_args(argv)

    if a.command == "selftest":
        return selftest()
    if a.command == "pilot" and a.stage == "all" and a.cells != list(CELLS):
        p.error("pilot --cells needs --stage clean")
    common = {"n": a.n, "n_heldout": a.n_heldout, "seed": a.seed, "threads": a.threads}
    if a.command == "pilot":
        r = Runner(track, "pilot", "pilot", a.model, stage=a.stage, cells=["/".join(c) for c in a.cells], **common)
        print(run_pilot(r, a.stage, a.cells))
    else:
        try:
            r = Runner(track, "full", "full", a.model, ablation=a.ablation, stage=a.stage,
                       cells=["/".join(c) for c in a.cells], **common)
        except (FileNotFoundError, RuntimeError) as error:
            sys.exit(f"full run not started: {error}")
        run_full(r, STAGES if a.stage == "all" else (a.stage,), a.cells)
    peak = peak_memory_mb()
    r.log.write({"type": "memory", "peak_mb": peak})
    print("peak memory:", "not measured" if peak is None else f"{peak} MB")
    print(f"log: {r.log.path}")


if __name__ == "__main__":
    main()
