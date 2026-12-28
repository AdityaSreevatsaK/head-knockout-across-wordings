# Track 2 analysis plan

Drafted 2026-12-25 and revised 2026-12-26 after the plan review (last section), before any cross-wording result was computed. Approved by the lead for freezing on 2026-12-26. Next: freeze, then the full run.

## Question
When an IOI prompt is reworded but name order is held fixed, do heads selected on one wording cause less damage when knocked out on another wording than heads selected on that wording itself?

**Closest earlier work:** arXiv 2605.09129 makes the same kind of comparison for edge circuits and sufficiency (keep the circuit, ablate the rest), pooling name order with voice. This study tests necessity (remove the set) for small sets of heads, with name order fixed and an independent second selection on the same wording as the noise reference.

**H1:** mean transfer efficiency (TE) is below 0.90 in GPT-2 small and in Pythia-160M. Each model is judged separately.

## Materials
- **Models:** `openai-community/gpt2` at 607a30d7 (MIT) and `EleutherAI/pythia-160m` at 50f5173d (Apache-2.0). 12 layers x 12 heads each, float32, CPU only.
- **Task:** indirect-object identification (IOI). The model should continue with the name mentioned once (IO), not the repeated one (S).
- **Wordings:** 16. Eight lexical (same structure, different verb or connective) and eight clause-level. Exact texts are in `code/prompts.py`. The study was first planned with 8. The second 8 (lex5 to lex8, cl5 to cl8) were added on 2026-12-26 after the plan review, because simulation showed that 8 were too few. They were written before any head score or damage was measured on them, and were chosen only by structure and token counts.
- **Name orders:** 2 (IO first, S first), giving 32 cells. Order is never mixed into the primary metric.
- **Sample per cell:** two independent discovery draws of 100 prompts, and 100 held-out prompts. This fits the measured speed (see Compute).
- **Pools:** discovery (48 names), held-out (48) and pilot (24) names are disjoint, each half female and half male. The 16 places and 16 objects are shared by all pools. Every name, place and object is one token in both tokenizers. Held-out tuples are the same in every cell, so evaluation cells with the same name order differ only in wording. Both models get the same tuples, so their two results are not independent of the word choices. **Discovery tuples are sampled independently for every wording, name order and draw.** With shared discovery tuples, simulation showed that an unlucky draw could shift all wordings together without the interval showing it (coverage 0.84 at a shift SD of 0.05).
- **Token length**, including the start token, same in both tokenizers: lex1 to lex8 = 15, cl1 and cl3 = 16, cl2 and cl5 to cl8 = 17, cl4 = 19.
- **Distance from the first to the second mention of S**, in tokens, IO first / S first: lex1 to lex8 = 6 / 8, cl1 and cl6 = 7 / 9, cl2 = 8 / 10, cl3 and cl4 = 4 / 6, cl5 = 5 / 7, cl7 = 11 / 13, cl8 = 3 / 5.
- **Prompts of the first 8 wordings are unchanged** by the additions: 192 builds were compared with the piloted version and were identical.

## Procedure
1. **Damage** is the drop in logit difference (IO minus S, last position) caused by an intervention.
2. **Head score:** mean damage over a discovery draw when one head's output, at all positions, is replaced by its output on a donor prompt. The donor has the same wording, place and object but three different, unrepeated names. For a given tuple the donor text is therefore the same in both name orders (held-out tuples are shared between orders, discovery tuples are not), so replacement removes name-order and repeated-name information together.
3. **Selection:** the 5 heads with the largest mean score, separately for each cell and draw. Ties go to the lower layer, then the lower head.
4. **Knockout:** replace the selected heads together on the held-out prompts of every wording with the same name order. For the secondary name-order analysis, they are also replaced on the same wording in the other order. No other combination is run.

## Primary metric
D(A, d -> B) is the mean held-out damage on wording B from the heads selected on wording A, draw d.

TE = mean of D(A, d -> B) over A not equal to B, divided by mean of D(B, d -> B). Both average over draws and name orders, and each evaluation cell counts equally. It is a ratio of means.

- TE is normalised by the *target* wording's own heads. It is not comparable with the transfer efficiency in arXiv 2606.06267 (Table 5), which is normalised by the source.
- The same-wording version of this ratio is 1 by construction, so it is not reported as a finding. The noise size is the spread between D(B, 1 -> B) and D(B, 2 -> B).

**Noise reference, fixed before the freeze.** In the pilot, both draws chose the same top 5 in every cell tested, so this spread may be exactly zero at k = 5. It is reported either way, never dropped. Named quantities, for k = 3, 5 and 10: the number of cells with identical heads in both draws, the mean absolute difference between draws, and the SD of one draw, each also relative to the mean damage. The paper uses one of two framings:
- **Both draws agree in every kept cell at k = 5:** "At 100 prompts per draw, the choice of the top 5 heads did not depend on the prompt sample. A gap between wordings is therefore not selection noise." The second draw is then a check that selection is stable. It is not presented as a measured noise level that TE is compared with, and the difference from arXiv 2605.09129 is stated in those smaller terms.
- **The draws differ in some kept cell at k = 5:** the spread is given as the size of selection noise, beside TE.
- In both cases the k = 3 and k = 10 spreads are given, because smaller or larger sets can be less stable. In the pilot, k = 3 differed in one Pythia cell (2.92 against 4.07), and k = 10 in some cells of both models.

## Decision rule, per model
| 95% interval for TE | Conclusion |
|---|---|
| Wholly below 0.90 | Supports H1: heads chosen on another of these wordings lose more than 10% of the knockout damage |
| Wholly above 0.90, and TE over pairs that involve a clause-level wording is at least 0.90 | Wording-robust for practical purposes, for this set of 16 wordings, this task and this model |
| Wholly above 0.90, but TE over those pairs is below 0.90 or undefined | Withheld. No robustness claim: the high average rests on mild lexical rewordings. Both values are reported |
| Contains 0.90 | Inconclusive. Report the precision reached and make no robustness claim |
| Cannot be computed, because total or resampled damage is zero or negative | Undefined. Report the damage values and the bootstrap, and draw no conclusion about H1. This can happen even when heads from other wordings do almost no damage, so the rule can miss very strong support for H1 |

The 0.90 margin is our judgment, not taken from earlier work.

**Clause-level guard.** Of the 240 ordered pairs of wordings, 56 are lexical to lexical and likely to sit near 1. We wrote the wordings, so mild ones could lift the average. The guard uses the point value of TE over the 184 pairs in which the source or the target is clause-level. It can only withhold a robustness claim, never create one. It is a cheap safeguard, not the main protection: it never fired in the simulations. If all clause-level pairs sat at 0.89 and the lexical ones at 1, the interval alone would already be too wide for "above". It does fire if each group transfers well internally but poorly to the other.

**Always printed beside the headline TE:**
- The lowest single direction A -> B, with the target's own damage. It is the smallest of up to 240 noisy values, so it is expected to look low even if nothing differs. It is a description, not a test.
- Top-5 overlap between wordings and within a wording.

**How "below" is worded.** A TE of 0.85 means that heads chosen on another wording do 15% less knockout damage than the target's own heads. It does not by itself mean that different heads matter. The paper states the percentage and the overlap in the same sentence.

**Two models.** They share every tuple and word list. "In both models" appears in the abstract only if both intervals give the same conclusion.

**Interval:** jackknife on log TE, deleting one wording at a time (as source and as target), with a t reference on wordings minus 1 degrees of freedom, plus a block-jackknife variance over held-out tuples. A bootstrap over wordings and tuples is reported as a check and never used for the decision. Fixed settings: 20 tuple blocks, 10,000 bootstrap resamples, seed 0.
- **Why:** on synthetic data with 16 wordings, the jackknife covered 95.3 to 96.8% in the main grid (2,000 studies per row, standard error about 0.5 points), so it is close to nominal and no longer clearly conservative, as it was with 8 wordings (97.0 to 97.8%). The bootstrap covered 93.6 to 96.3%. In a separate small simulation by the code reviewer with 8 wordings, real top-5 selection and heads that differ between wordings, the jackknife covered 94.3%, 95.0% and 98.0% (300 studies each).
- **Expected precision, 16 wordings:** see the table. A true TE between about 0.85 and 0.95 (low variation) or 0.82 and 0.98 (high variation) will usually be inconclusive. These ranges are the margin plus or minus half the mean width, an approximation. **With high variation the design is still weak near 1:** at a true TE of 0.97, 56% of studies are inconclusive. The variation levels are assumptions, not estimates from a model.

| Share of simulated studies that reach the right conclusion | 8 wordings | 16 wordings |
|---|---|---|
| Low variation, true TE 0.80 ("below") | 92% | 98% |
| Low variation, true TE 0.97 ("above") | 64% | 83% |
| High variation, true TE 0.80 ("below") | 36% | 71% |
| High variation, true TE 0.97 ("above") | 22% | 44% |
| Mean interval width, low / high variation | 0.12 / 0.23 | 0.10 / 0.15 |

Sources: results/sim_ci_low.json and sim_ci_high.json (8 wordings), sim_ci_w16_low.json and sim_ci_w16_high.json (16).

- **Independent discovery tuples:** coverage was 94.8 to 96.9% at every shift size tested (SD 0.01 to 0.08, results/sim_ci_w16_cellshift.json). With shared tuples, the abandoned design, it falls to 76.5% with 16 wordings at a shift SD of 0.05 (83.6% with 8): more wordings do not help against a shift that all wordings share.
- **Lumpy data, the reviewer's case** (results/sim_ci_w16_lumpy.json). Most pairs have exactly the same head set and one or two wordings are far off, with a true TE of 0.90. With exactly 1 or 2 odd wordings of 16, coverage was 100%, but the interval was so wide (0.41 and 0.28) that every study was inconclusive. **When each wording is odd with probability 1/8, coverage was only 87.1%.** In 12.3% of studies no odd wording was drawn, the interval shrank to the single point 1, and the study wrongly concluded "above".
- **Rule for that case, fixed now:** if no kept wording differs from the others in its top 5, a very narrow interval near 1 is not presented as precision. The paper then says that none of the wordings tried was odd, and that this does not exclude rare odd ones: even if 17% of similar wordings were odd, 16 random ones would all be normal 5% of the time.
- **What the interval does not cover:** all cells draw from the same 48 discovery names, 48 held-out names, 16 places and 16 objects. A shift caused by that choice of words would be common to all cells and invisible to the interval. Results are conditional on these word lists.
- **Scope of the rule:** the decision applies only to k = 5 with replacement from a donor that has three new names. The donor type changes which heads rank highest: the authors of arXiv 2606.27510 (Section 5.4) argue that with symmetric name swaps the induction heads would drop out of GPT-2's top 26.

**Multiplicity:** there are two separate primary tests, one per model, reported side by side without correction. We will not claim "in both models" unless both intervals agree.

## Secondary analyses (descriptive, no decision rule)
- k = 3 and k = 10.
- Mean ablation instead of donor replacement, in two versions: for selection and knockout, and for knockout only with the donor-selected heads. The mean is taken over the donor prompts of the same cell, per position. It matters because small differences between conditions can depend on the ablation: in arXiv 2606.06267 (Section 5.1.1, Appendix H.12) a small same-condition advantage was significant with resampled donors but not with mean ablation. That paper's main conclusion held under both. The knockout-only version runs in the same job as donor replacement. The version for selection and knockout has its own job and its own clean runs, and is analysed on its own (see Compute). It runs last, and only if there is time before the results are written up. Which versions were run is reported, whatever they show.
- TE for each direction A -> B, computed from the saved cell means, because averaging can hide asymmetry. Point values only. A direction can be extreme when the target's own damage is close to zero, so that damage is reported with it.
- TE within the lexical group, within the clause-level group, and between the groups (each direction separately, not pooled). Point values only: they rest on 8 wordings per group, and the coverage of such intervals was not simulated.
- TE without cl4. It is the longest wording, the only one that opens with the object and the only one that ends "gave it to", so it could drive the result alone. (cl7, a passive, also names the object before the giver.)
- TE across name order, for the same wording. Only wordings kept in both orders.
- TE from draw 1 only and from draw 2 only, as point values, to show how much the result depends on the discovery sample.
- Top-5 overlap (Jaccard) and rank correlation of head scores. Wordings are compared with each other, against the same-wording draw 1 versus draw 2 value. The difference is given with a descriptive interval and no decision.

## Controls and checks
- **Random heads:** 20 random sets of 5 per evaluation cell, matched by layer to that cell's own selected heads: 10 sets to the draw 1 heads and 10 to the draw 2 heads. A set avoids the heads of the draw it is matched to, but may contain heads that only the other draw selected.
- **Code checks before any run, passed on both models (raw/check_gpt2.txt, raw/check_pythia-160m.txt):** a no-op hook reproduces the logits, per-head parts sum to the layer output, the cached path equals the full pass (differences below 1e-11 in float64), and replacing all heads changes the output. Study runs use float32. Its median error per head score is below 0.0003, small next to a median score of 0.04 to 0.09 in the checks.

## Exclusions, fixed in advance
- A cell is excluded, for selection and evaluation, if held-out accuracy (IO above S) is below 0.80 or the mean logit difference is below 1.0. These limits were set before the pilot and are unchanged. In the first pilot the 16 cells of the first 8 wordings passed in both models (see Pilot outcome).
- **New wordings that fail in the clean pilot are not swapped for others.** They stay in the design and the same limits apply to them in the full run. If more than 4 of the 16 wordings have a failing cell in either model, the track stops and asks the lead before freezing.
- If fewer than 12 wordings contribute to TE in a model (three quarters, the same share as the earlier 6 of 8), that model is reported as descriptive only. A wording contributes if it forms at least one kept pair with another wording in the same name order.
- A cell with no other kept wording in its name order has no cross-wording source, so it is left out of TE.
- If the mean own-heads damage in a cell is zero or negative, the cell stays in the ratio of means and is flagged.
- No single prompt is removed. Every excluded cell is reported, with TE also given without exclusions.

## Confounds
- **Wordings differ in difficulty,** so damage differs in size. The ratio is taken against the target's own damage, and accuracy is reported per cell.
- **Token length** varies with wording. All lexical wordings have equal length, but the clause-level ones do not, so lexical versus clause-level is partly confounded with length and position.
- **Lexical wordings differ in unequal ways:** lex2 and lex3 change the connective and both verbs, while lex4 changes the connective, keeps "gave" and replaces motion with "were at". lex5 and lex8 change the connective and both verbs, lex6 the connective and the motion verb, and lex7 both verbs only. "Offered" (lex5) does not strictly say that the object changed hands.
- **Backup heads** can hide a head's importance when it is removed alone. This affects both sides of the ratio, but need not cancel, because the size of the effect may differ by wording.
- **Distance between the two mentions of S.** The original IOI paper (2211.00593, Appendix A) infers that the position signal depends on this distance and not on absolute position. It is equal across the lexical wordings but not the clause-level ones, so it is another reason why that comparison is confounded.
- **Heads in series** can do overlapping damage. In arXiv 2606.27510 (Section 5.3), all 36 pairs of S-inhibition heads with earlier heads had negative interaction. Different head sets on one path may then cause similar damage, so TE near 1 does not show that the same heads were found. Overlap is reported next to TE for this reason.
- **Damage does not always grow with more heads.** Replacing all 144 heads cost less (3.68) than replacing the 26 circuit heads (4.75) in arXiv 2606.27510 (Section 4). Some heads also lower the IO logit, and choosing by largest damage never picks them. TE above 1 is therefore possible and is not an error.
- **The fifth place may be close to a tie.** In arXiv 2606.27510 (Table 1, 1,000 pairs), ranks 5 and 6 scored 0.544 and 0.505. With 100 prompts, noise alone may swap them. The spread between draws and the k = 3 result show how much this matters.
- **Small own-wording damage is the main threat to this design.** Knocking out GPT-2's three name movers lowered the logit difference by 5% in the original paper (2211.00593, Section 3.4) and by 0.5% in a later audit (arXiv 2612.20402, S3.16, last position, mean ablation). In that audit the drop ran from -7.5% to 10.6% across template families and name orders, so small or negative damage in single cells is plausible. The original paper explains this by backup heads. In arXiv 2606.27510, three of the four backups that behave like name movers did not respond to the knockout, so that explanation is partial. Our knockout differs: it covers all positions, picks the top 5 of all heads and uses donor values. If the pilot still shows small own-wording damage, TE is unstable and the metric must be changed before freezing.
- **Dominant heads** can push TE towards 1 because they are in every top 5. This is likely in GPT-2: with a similar donor and pooled prompts, four heads (0.96 to 1.21) stood well clear of the fifth (0.54) in arXiv 2606.27510 (Table 1). The k = 10 result and overlap show whether this happens.
- **Same head, different role:** TE measures whether heads are interchangeable for knockout, not whether they do the same job.
- **Generality:** 16 wordings that we wrote, one task and two small models. The interval treats the wordings as a sample from a wider population of similar wordings. They are not a random sample from one, so conclusions are stated for this set.

## Pilot limits
The pilot uses pilot-pool names only. Clean accuracy and logit difference are measured in all cells: the first 16 on 2026-12-25, and the 16 cells of the added wordings in a second pilot that runs the clean stage only. Head scores, own-wording damage, random-set damage and draw-to-draw noise (including how many of the top 5 two draws of the same cell share) are measured in 4 cells: lex1 and cl2, both name orders. It may report those and timing, nothing else. The pilot log leaves out head identities and head scores, because those of two wordings would show their overlap. Its discovery and held-out prompts share the same 24 names, so its own-wording damage may be slightly optimistic. It must not compute any damage from heads selected on a different wording, or any overlap between wordings.

## Pilot outcome
**First pilot, 8 wordings.** Run on 2026-12-25 on GitHub Actions, one job per model (run 51834487383; logs in raw/github-pilot/). Pilot names only. No damage from another wording's heads and no overlap between wordings was computed. A local Pythia pilot started the same day did not finish (raw/*190919*) and is not used.

| Measure | GPT-2 small | Pythia-160M |
|---|---|---|
| Lowest clean accuracy, 16 cells (limit 0.80) | 0.93 | 0.90 |
| Lowest mean logit difference, 16 cells (limit 1.0) | 2.17 | 2.77 |
| Own-cell damage at k = 5, range over 4 cells | 2.58 to 5.02 | 4.65 to 6.19 |
| Random sets of 5: mean damage, range over 4 cells | -0.02 to 0.25 | -0.00 to 0.30 |
| Largest damage from any one random set | 0.85 | 1.31 |
| Top-5 heads shared by draws 1 and 2, each of 4 cells | 5 of 5 | 5 of 5 |

- **The small-damage threat did not appear** in the four pilot cells (lex1 and cl2, both orders): own-cell damage was far above every random set. The metric is unchanged. The other 12 cells were not tested for damage. The pilot's discovery and held-out prompts share names, so these values may be slightly optimistic.
- **The two draws chose the same top 5** in all four cells of both models. Their damage at k = 5 is therefore identical, and the draw-to-draw spread there is zero. At k = 3 and k = 10 the draws differed in some cells.
- Damage can exceed the clean logit difference, which means the knockout reversed the preference on average.

**Second pilot, clean stage only, for the 16 cells of the added wordings.** Run on 2026-12-26 on GitHub Actions, one job for both models (run 51904518374, branch track2-clean-pilot-16, commit ea67c79; log in raw/github-pilot/track2-clean-w16/). Pilot names only. No head scores and no knockouts were run on the real models.

| Measure, 16 new cells | GPT-2 small | Pythia-160M |
|---|---|---|
| Lowest clean accuracy (limit 0.80) | 0.82 (lex8, IO first) | **0.79 (lex8, IO first): below the limit** |
| Lowest mean logit difference (limit 1.0) | 1.36 (lex8, IO first) | 1.88 (cl7, IO first) |
| Cells that pass both limits | 16 of 16 | 15 of 16 |
| Peak memory of the clean stage | 1.3 GB | 1.5 GB |

- **lex8 stays in the design,** under the rule written before this pilot (see Exclusions). The full run uses other names, so lex8 may pass or fail there in either model. If a cell fails, it is excluded and reported, and TE is also given without exclusions.
- Other cells close to the accuracy limit: lex8 with S first in GPT-2 (0.85), and cl7 (0.83), lex5 (0.84), cl8 (0.85) and lex6 (0.86) with IO first in Pythia. Some may be excluded in the full run. One wording of 16 has a failing cell so far. The track would stop if there were more than 4.
- Own-heads damage was not measured on the added wordings, so the small-damage threat is untested there. It is greatest for lex8, where the clean logit difference is smallest.
- The self-test passed on the hosted runner, including the refusals of a full run without a frozen plan or with a changed one.
- This job ran on a third CPU type (AMD EPYC 9V74), which supports the one-job rule under Compute.

## Compute
**Full run:** GitHub Actions `ubuntu-24.04` runners (4 logical CPUs), 4 threads. Python 3.12, torch 2.7.1 (CPU), transformers 4.56.2. The analysis (`analyse.py`) reads the saved output.

**One machine per model.** The two pilot jobs ran on different CPUs under the same runner label (Xeon Platinum 8573C and Xeon 6975P-C), so the label alone does not fix the hardware.
- Each model gets one job. It runs donor replacement and then the knockout-only version in sequence, so all numbers compared within a model for these two come from one machine.
- Mean ablation for selection and knockout would make that job too long. It gets a separate, labelled job with its own clean runs. Its TE is a ratio within that job. Comparing it with the donor TE crosses machines, and the paper says so.
- **Units from two jobs are never merged for one model and ablation.** A failed job is rerun from zero, and its partial output is kept but not analysed. This replaces resuming, because a new job may get another CPU. The runner saves the CPU model and job number in its settings. It refuses to resume, and `analyse.py` refuses to combine files, when these differ within a model.
- Each log records `lscpu`, free memory before the run, and the peak memory of the process at the end.

**Time, estimated from the first pilot's speed.** Knockout counts are the most that could be needed, since identical head sets are run once.

| Step, per model | Prompt runs, at most | GPT-2 | Pythia-160M |
|---|---|---|---|
| Clean | 3,200 | under 1 min | under 1 min |
| Head scores (64 units) | 934,400 | 1.5 h | 1.2 h |
| Knockouts, donor (32 cells x 17 sources x 2 draws x 3 k) | 332,800 | 0.9 h | 0.7 h |
| Random sets, donor | 70,400 | 0.1 h | 0.1 h |
| Donor replacement, total | 1,340,800 | 2.5 h | 2.1 h |
| Mean ablation, knockout only, same job | 403,200 | 1.0 h | 0.9 h |
| **Main job, total** | 1,744,000 | **3.5 h** | **2.9 h** |
| Mean ablation, selection and knockout, separate job | 1,340,800 | 2.5 h | 2.1 h |

- The main jobs fit the 6-hour limit of a hosted job. The mean-ablation times assume donor speed, since the pilot did not time mean ablation.
- Not checked: whether the repository's free minutes cover these jobs, and peak memory of the scores and knockout stages on a runner (the clean stage used 1.5 GB of the 14 GB available).

**Earlier local estimate for 8 wordings, kept for reference only.** Measured 2026-12-25 on the study PC while other programs kept 5 to 8 of its 12 logical CPUs busy (raw/timing_run2.txt). GPT-2 was fastest with 10 threads and Pythia-160M with 4.

| Step, donor replacement | Prompt runs, at most | GPT-2 | Pythia-160M |
|---|---|---|---|
| Head scores | 467,200 | 82.0 per second, 1.6 h | 60.7 per second, 2.1 h |
| Knockouts and random sets | 192,000 | 33.4 per second, 1.6 h | 33.4 per second, 1.6 h |
| Total | 659,200 | 3.2 h | 3.7 h |

- Both models together need about 7 h. Clean runs (1,600 per model) add under a minute or two each.
- Mean ablation for knockout only adds about 3.2 h for both models. Mean ablation for selection and knockout adds about 7 h.
- These are estimates from short runs whose speed varied by up to about 40% between repeats.

## Code at the time of this plan
SHA-256 of the files in `code/`. The first three match the files pushed for the second pilot (commit ea67c79). The first pilot used earlier versions of prompts.py and run_study.py (e47297cb... and 98626820...). The analysis and simulation scripts have not been pushed. A change to any of them after freezing is reported as a deviation.

| File | SHA-256 |
|---|---|
| prompts.py | 8c2c46ef76a25cee1d1ea0796e96367518a2f7fc4b97a79dd630e73f602b36bd |
| ablate.py | 4f25ea64ba8d6017f65ca94f8275a5684898f760e939038f344fa66dd0775dfa |
| run_study.py | bec450a18d3bec441406c6ab226d050e85efee3ce23ca93250f486cd31ef01a6 |
| analyse.py | aeb61d2814405878cbe105a1155651f42156e9fd1d40732755e33b66af1b9a4c |
| simulate_ci.py | 1a15e2c81d2db043d47db422678604764e39a52b8e0bd5be7b4cab272123577d |
| report.py | 3b5ffa401fcaffce36d11c94abbb1a62bd10250b02d5fded4b4c18a30bcf404c |

## Limits of what was checked
- arXiv 2606.06267 was read in full as extracted text by reader agents on 2026-12-25 (figures and the reference list excluded). No rewording test and no transfer of head knockouts was found. Notes: raw/reading/2606.06267-part1.md and -part2.md.
- arXiv 2606.27510 and the original IOI paper (2211.00593, v1) were read in full as extracted text by reader agents on 2026-12-25, and the passages used here were checked against that text. Neither tests heads across wordings. Values shown only in figures were not read.
- arXiv 2611.08506 (v2), named by the plan reviewer, was read in full as extracted text by a reader agent on 2026-12-26. It ranks GPT-2 small heads on IOI by how their output dimensionality responds to the name. It has no knockouts and, in the text read, no selection per wording and no test across wordings, so it does not change the question. Notes: raw/reading/2611.08506.md.
- Not tested on complete runner output: intervals and decisions (random weights give damage near zero), and the full `mean` ablation through analyse.py. Coverage of the group intervals was not simulated.

## Answers to the plan review of 2026-12-26
Review: ../reviews/track2-head-stability-plan.md. Verdict there: FIX FIRST.

| Point | Answer | Where |
|---|---|---|
| 1. Too few wordings | Fixed: 16 wordings, 8 lexical and 8 clause-level. Clean pilot and simulations rerun. High variation near TE 1 remains weak, and the plan says so | Materials, Interval, Pilot outcome |
| 2. The average depends on the wordings we chose | Fixed: robustness is claimed for this set only, and withheld if TE over clause-level pairs is below 0.90. The lowest direction is printed beside the headline. Both are in analyse.py | Decision rule |
| 3. The noise reference may be exactly zero | Fixed: both framings are written down, and the k = 3, 5 and 10 spreads and identical-head counts are named quantities with their own table | Primary metric |
| 4. One machine per model | Fixed: donor and knockout-only runs share one job per model, full mean ablation has its own, and units from two jobs are never merged. The code enforces this and prints peak memory. The full-run workflow exists as a draft (hosted/full.yml) and has not run on GitHub. The frozen-plan refusals passed there in the self-test | Compute |
| 5a. Lumpy data not simulated | Done. Coverage falls to 87.1% when odd wordings are rare, and a rule now covers that case | Interval |
| 5b. Meaning of "below 0.90" | Fixed: stated as a loss of knockout damage, with overlap in the same sentence | Decision rule |
| 5c. "In both models" | Fixed: used in the abstract only if both intervals agree | Decision rule |
| Unread paper, arXiv 2611.08506 | Read: no knockouts, and no selection per wording found. The question stands | Limits of what was checked |

**Change beyond the review:** heads are no longer knocked out on a different wording in the other name order. No analysis used those runs, and leaving them out nearly halves the knockout work.
