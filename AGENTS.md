# Guide for agents and contributors

## Purpose

Code, frozen plan, raw records and saved results of the paper "Knocking Out Attention Heads Chosen on Another Wording: A Negative Result on One Task and Two Small Language Models". The study is finished. This repository exists so that others can repeat it, so its evidence must stay as it is. Read `README.md` first: it explains the study, the record format and where each table comes from.

## Layout

| Path | Content |
|---|---|
| `reproduce.py`, `make_tables.py` | repeat the analyses and compare them with the saved results |
| `paper_tables.md` | result tables with the numbers of the paper |
| `prepare_model_run.py` | prepares `new-run/` for optional new model runs |
| `track2-head-stability/plan.md`, `plan.frozen.json` | the frozen plan and its SHA-256 |
| `track2-head-stability/code/` | scripts of the study |
| `track2-head-stability/raw/` | raw records, pilots and output of the code checks |
| `track2-head-stability/results/` | saved results and figures |
| `shared/` | run log, and the check that stops a full run if the plan has changed |

## Set-up

Python 3.12. No GPU, model or data download is needed to repeat the results.

```
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
```

On Linux and macOS, use `.venv/bin/python`. The packages for new model runs are in `requirements-model-runs.txt`; use a separate environment for them.

## Commands

| Command | Use |
|---|---|
| `python reproduce.py` | the main check, about a minute; writes only to the new folder `rerun/` |
| `python reproduce.py --out FOLDER` | the same with another folder, which must not exist yet |
| `python prepare_model_run.py` | optional: downloads about 1 GB of models into `new-run/`; the runs after it take hours (README, section 4) |

## What must never change

- `track2-head-stability/plan.md` and `plan.frozen.json`, also not for spelling or wording.
- The frozen code: `prompts.py`, `ablate.py`, `run_study.py`, `analyse.py`, `simulate_ci.py` and `report.py`. The plan lists their SHA-256.
- Everything in `track2-head-stability/raw/` and `track2-head-stability/results/`, and `paper_tables.md`.
- The other scripts in `code/` and `shared/`. They made or checked the saved results.
- Line endings. `.gitattributes` switches their conversion off, because files are identified by their SHA-256.

Do not run scripts in `track2-head-stability/code/` directly: several write into the `results/` folder beside them. Use `reproduce.py`, or the copy it makes in `rerun/`. Put new records in `new-run/`, never in `raw/`.

**Pilot rule of the plan** (section "Pilot limits"): the pilot log leaves out head identities and head scores, because those of two wordings would show their overlap. Do not add them, and do not compute from the pilot any overlap between wordings or any damage from heads chosen on another wording.

## How to check a change

1. Commit it on a branch and make a clean clone in another folder.
2. Run `python reproduce.py` there. It must end with `RESULT: every number agrees with the saved results`, with exit code 0.
3. `git status` must show no change to a tracked file, and `git diff origin/main --stat` no path from the list above.
4. If a number differs, do not edit the saved result or the tolerance. Report the value, the system and the package versions.

`verify_main.txt` ends with "2 differ". This is expected (README, section 2).

Keep the wording of results as in the README: the hypothesis was not supported, findings marked "exploratory" stay marked, and "above 0.90" is not "no loss".

## Known limits

- One task, two small models and 16 wordings. README section 6 lists the limits of the study.
- The saved results come from Windows, Python 3.12.4 and the pinned packages. Another system can change last digits; another version of matplotlib can change the bytes of a figure.
- `reproduce.py` does not repeat the model runs, the simulations or the code checks.
- Some help texts name `python -m shared.heavyjob` and the folder `ai-studies/`. Neither is part of this repository (README, section 3).
