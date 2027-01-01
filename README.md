# Code and data: knocking out attention heads chosen on another wording

Aditya Sreevatsa K, Independent Author. Material for the paper *"Knocking Out Attention Heads Chosen on Another Wording: A Negative Result on One Task and Two Small Language Models"*.

## The study in one minute

A language model has many small parts called attention heads. To find the heads that matter for a task, researchers often knock heads out (replace their output) and measure how much worse the model does. The prompts often follow fixed sentence patterns.

**The question:** do heads chosen on one wording still matter when the same task is worded differently?

**What was done.** The task is indirect-object identification: in "When Mary and John went to the store, John gave a drink to", the model should continue with "Mary". There are 16 wordings of it. In GPT-2 small and Pythia-160M, the five heads whose removal hurt most were chosen separately on each wording. They were then knocked out together on every other wording.

**Transfer efficiency (TE)** is the damage done by heads from other wordings, divided by the damage done by the target wording's own heads. A TE of 0.96 means 4% less damage. The hypothesis was a TE below 0.90. The hypothesis, this margin and the analysis were frozen before the full run.

| Sets of 5 heads (planned test) | GPT-2 small | Pythia-160M |
|---|---|---|
| TE | 0.963 | 0.983 |
| 95% interval | 0.917 to 1.011 | 0.949 to 1.018 |

**Main result: the hypothesis was not supported.** This is a negative result. Heads from other wordings did 3.7% and 1.7% less damage, and both intervals lie above 0.90.

- **With three heads it is less clear.** In GPT-2 small, the interval reaches below 0.90 (0.878 to 1.007).
- **One wording behaves differently.** On "It was at the store that Mary met John, and John gave a drink to", heads from other wordings did only 79% and 78% of the damage of its own heads. These are averages over the two name orders, which differ: 0.676 with IO named first and 0.964 with S named first in GPT-2 small, 0.761 and 0.803 in Pythia-160M. All of this was found after the results were known, so it is exploratory.

**What it does not show:** that important heads in general do not depend on wording, that any single new sentence is safe, or that the loss is zero. See [Limits](#6-limits).

## 1. Repeat the results (about a minute)

A normal PC is enough: no GPU, no model and no download of data. Python 3.12, in this folder:

```
python -m pip install -r requirements.txt
python reproduce.py
```

The command

1. checks the SHA-256 of the six raw files, the frozen plan and the frozen code;
2. runs the unchanged analysis scripts on the raw files, at most two at the same time;
3. writes the result tables and draws the figures;
4. compares every number with the saved results, and prints "equal" or where they differ.

It writes only into a new folder `rerun/` (choose another with `--out FOLDER`) and never changes the saved results. It ends with:

```
RESULT: every number agrees with the saved results
```

Two complete runs took 46 and 71 seconds on a PC with 12 logical processors that was also doing other work. The copy of the raw files in `rerun/` takes 89 MB.

The saved results were made with Python 3.12.4 and the versions in `requirements.txt`, on Windows. Another system can change the last digits of a number. Differences up to 0.000000001 count as agreement and are reported. Another version of matplotlib can change the bytes of a figure, but not what it shows. The command compares the PNG files. The PDF files hold the same pictures.

## 2. Which table or figure comes from where

`paper_tables.md` holds the result tables with the numbers and rounding of the paper. The command writes it again as `rerun/paper_tables.md`. Other paths in the table are in `track2-head-stability/`.

| In the paper | Here | Made by |
|---|---|---|
| Tables 2, 5, 9 to 13: main run | `paper_tables.md`, from `results/full_main.json` | `code/analyse.py` |
| Tables 3 and 4: the wording cl8, shared heads (exploratory) | `paper_tables.md`, from `results/explore_main.json` and `results/explore_full_mean.json` | `code/explore_main.py`, `code/explore_full_mean.py` |
| Tables 6 and 14: second run | `paper_tables.md`, from `results/full_mean.json` and `results/full_main.json` | `code/analyse.py` |
| Table 15: cl8 in both runs (exploratory) | `paper_tables.md`, from `results/explore_full_mean.json` | `code/explore_full_mean.py` |
| Figure 1: TE with interval | `results/report_full_main/fig_te.pdf` | `code/report.py` |
| Figures 2 and 3: TE for each direction | `results/report_full_main/fig_directions_gpt2.pdf`, `fig_directions_pythia-160m.pdf` | `code/report.py` |
| Figure 4: own heads against random heads | `results/report_full_main/fig_random.pdf` | `code/report.py` |
| Exploratory numbers in the text: heads chosen, saturation, two readings of the interval, name order | `results/explore_main.md` and `.json`; for the second run `results/explore_full_mean.md` and `.json` | the two `explore_*.py` |
| The second program that recomputed the main numbers | `results/verify_main.txt` | `code/verify_main.py` |

`verify_main.txt` ends with "2 differ". These are the two values for overlap between wordings, which the second program defines in another way (Appendix A.5 of the paper).

Not repeated by the command:

| In the paper | Here |
|---|---|
| Table 1: the 16 wordings; Table 8: length of the prompts | `code/prompts.py`; `raw/check_prompts_w16.txt`, written by `code/check_prompts.py` |
| Table 7: models | `prepare_model_run.py` holds the exact versions and hashes |
| Table 16: raw files and hashes | `raw/`; `reproduce.py` checks the hashes |
| Appendix A.2: pilots | `raw/github-pilot/` and the section "Pilot outcome" of `plan.md` |
| Appendix A.4: simulations | `results/sim_ci_w16_*.json` for 16 wordings, written by `code/simulate_ci.py`. The other `results/sim_ci_*.json` are for the first design with 8 wordings, and an earlier version of the script wrote them |
| Appendix A.5: code checks | `raw/check_gpt2.txt` and `raw/check_pythia-160m.txt`, written by `code/check_ablate.py` |
| Section 4.3: cl8 split by name order (exploratory) | computed from the cell means in `results/full_main.json`; not in `paper_tables.md` |

To repeat a simulation, run it in the copy that `reproduce.py` made, for example `python rerun/track2-head-stability/code/simulate_ci.py sweep080`. It writes into the `results/` folder beside its own code, so do not run it in the original folder. This example took 75 seconds and gave the saved numbers again. Only the times in the field `seconds` differ.

## 3. What is where

| Path | Content |
|---|---|
| `reproduce.py`, `make_tables.py` | the one command, and the tables it writes |
| `paper_tables.md` | the result tables of the paper |
| `AGENTS.md` | short guide for changing this repository: what must stay as it is, and how to check a change |
| `prepare_model_run.py` | only for new model runs (section 4) |
| `track2-head-stability/plan.md`, `plan.frozen.json` | the plan, frozen on 26 December 2026, with its hash and time |
| `track2-head-stability/code/` | all scripts |
| `track2-head-stability/raw/` | the six raw files, the pilots and the output of the code checks |
| `track2-head-stability/results/` | the saved results |
| `shared/` | writes the logs and refuses a full run if the plan has changed |

The folder names are those of the study, because the frozen files use them.

The frozen plan names roles such as 'the lead', 'reader agents' and reviewers. These were AI assistants (Claude) working under the author's direction.

**Frozen code.** `prompts.py`, `ablate.py`, `run_study.py`, `analyse.py`, `simulate_ci.py` and `report.py` were frozen with the plan, which lists their SHA-256. The scripts `verify_main.py`, `explore_main.py` and `explore_full_mean.py` were written later. Some help texts show `python -m shared.heavyjob` or the folder `ai-studies/`. Both belong to the PC of the study: leave out the first, and use this folder in place of the second.

**The six raw files** (`*_full_*.jsonl`, 89 MB together):

| File starts with | Model | Knockout |
|---|---|---|
| `20261226T063343` | GPT-2 small | donor replacement (main run) |
| `20261226T103403` | GPT-2 small | mean ablation for knocking out only |
| `20261226T063329` | Pythia-160M | donor replacement (main run) |
| `20261226T080949` | Pythia-160M | mean ablation for knocking out only |
| `20261226T162444` | GPT-2 small | second run: mean ablation for choosing and knocking out |
| `20261226T162456` | Pythia-160M | second run: mean ablation for choosing and knocking out |

Each line is one record. The first describes the run: model, versions, hashes of the code and the plan, processor. The others have a `type`:

| Type | Content |
|---|---|
| `clean` | logit difference of each prompt without knockout (`ld`) |
| `scores`, `score_matrix` | damage from each of the 144 heads alone: mean per head, and per prompt |
| `knockout` | the chosen heads as [layer, head], where they were chosen (`sel_wording`, `sel_order`, `draw`), where they were tested (`eval_wording`, `eval_order`), and the damage for each prompt (`drops`) |
| `random` | the same for a random set of heads |
| `cell_done`, `memory` | time and number of prompt runs of a finished part; peak memory |

`ABBA` means that the right answer (IO) is named first, `BABA` that the repeated name (S) is named first. `lex1` to `lex8` are the lexical wordings, `cl1` to `cl8` the clause-level ones.

**Left out:** the text of the paper, notes from reading other papers, speed tests, checks on made-up data, the review of the plan, an unfinished local pilot, and the job logs of the runs. The plan names some of these files.

## 4. New model runs (optional, hours)

This makes new records. It needs about 1 GB of disk space for the models and 2 GB of memory.

```
python -m pip install -r requirements-model-runs.txt
python prepare_model_run.py
python new-run/track2-head-stability/code/run_study.py full --model pythia-160m
python new-run/track2-head-stability/code/run_study.py full --model pythia-160m --ablation mean_knockout_only
python new-run/track2-head-stability/code/run_study.py full --model pythia-160m --ablation mean
```

`prepare_model_run.py` downloads both models from Hugging Face at fixed versions, checks their hashes, and copies the frozen code and plan into the new folder `new-run/`. For the other model, use `--model gpt2`. New records go to `new-run/track2-head-stability/raw/`. A stopped run goes on when the command is given again on the same machine. `--stage clean` runs only the part without knockouts, in a few minutes.

Then analyse the new files of the first two commands together, and those of the third on their own:

```
python new-run/track2-head-stability/code/analyse.py FILE1 FILE2 --out NEW.json
```

The runs of the paper used GitHub's hosted Linux runners with 4 processors, Python 3.12.16 and no GPU:

| Hours, from the records | GPT-2 small | Pythia-160M |
|---|---|---|
| Donor replacement | 4.0 | 1.6 |
| Mean ablation for knocking out only | 0.8 | 0.4 |
| Second run | 2.9 | 1.6 |

Another processor can give slightly different numbers. In a test of `--stage clean` for Pythia-160M on a Windows PC, the logit differences of single prompts were within 0.015 of the records. The knockout stages were not tested there.

## 5. Licences

| What | Licence |
|---|---|
| Code | MIT, see [LICENSE](LICENSE) |
| Raw records, saved results, plan, tables and documentation | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), Aditya Sreevatsa K |
| Models | their own licences: MIT (GPT-2 small, `openai-community/gpt2`), Apache-2.0 (Pythia-160M, `EleutherAI/pythia-160m`). No weights are in this repository |

## 6. Limits

- One task, two small models, and 16 wordings written for this study. They are not a random sample of all wordings.
- The real coverage of the 95% intervals may be below 95%. In a simulation where each wording had a 1 in 8 chance of behaving very differently, it was 87.1%.
- Five heads removed about the whole effect on average, which may push TE towards 1.
- The 0.90 margin is a judgment. "Above 0.90" is not "equal to 1".
- Both models saw the same names, places and objects, so they are not two independent samples.
- The second run started when the main results were known. It is not independent evidence.

The paper gives the full list of limits, and states which AI tools were used and for what.
