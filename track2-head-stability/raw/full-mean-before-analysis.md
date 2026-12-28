# Full mean ablation (run 51974869451): fixed before analyse.py was run on it
Written 2026-12-27T06:00:36Z, after the counts and before any score, head or damage of this run was read. The results of the main run were known.

- **Counts** (code/check_counts.py): each model has 160 finished units (32 clean, 64 scores, 32 knockout, 32 random), 3,264 knockout records and 640 random sets.
  None missing, repeated or unfinished. Same plan hash, code hashes and settings as the donor run. Other machine for GPT-2.
- **Analysis:** analyse.py unchanged, one call with these two files only, into results/full_mean.json.
- **Status:** optional secondary analysis of the plan. Descriptive, no decision. H1 and its decision stay as they are, whatever comes out.
- **Reported for both models, whatever they show:** TE with interval for 3, 5 and 10 heads; own and cross damage; TE over pairs with a clause-level wording;
  lowest direction; excluded cells; TE without exclusions and per draw; cells with zero or negative own damage; random sets; draw noise; overlap between and within
  wordings; TE across name order; TE within and between the wording groups; TE without cl4.
- **Exploratory, chosen because of the main results:** TE with cl8 left out and in each cl8 direction, and the overlap of the heads chosen here with the donor-chosen heads.
- Comparing this run with the donor run crosses jobs, and for GPT-2 also CPU types.
