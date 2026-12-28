# Track 2: description of the full mean-ablation run (exploratory, not planned)

Everything here is exploratory, not planned. It was written after the donor results were known, has no decision rule and changes no conclusion. k = 5 unless said. Kept cells only. The donor columns repeat explore_main.json. Comparing the two runs crosses jobs, and for GPT-2 also CPU types.

## 1. The wording cl8

|  | gpt2, mean run | gpt2, donor run | pythia-160m, mean run | pythia-160m, donor run |
| --- | --- | --- | --- | --- |
| TE, all kept wordings | 0.9620 | 0.9629 | 0.9766 | 0.9828 |
| TE with cl8 left out | 0.9856 | 0.9845 | 0.9920 | 0.9986 |
| TE of cl8's heads on the other wordings | 0.7330 | 0.7899 | 0.9444 | 0.9720 |
| TE of the other wordings' heads on cl8 | 0.8222 | 0.7934 | 0.7971 | 0.7829 |
| TE with one other wording left out, min | 0.9588 (lex1) | 0.9598 (lex1) | 0.9740 (lex6) | 0.9802 (lex6) |
| TE with one other wording left out, max | 0.9631 (cl3) | 0.9642 (cl2) | 0.9773 (cl2) | 0.9835 (cl3) |
| directions with TE below 0.90 | 30 of 240 | 32 of 240 | 18 of 240 | 16 of 240 |
| of these, with cl8 | 27 | 29 | 18 | 15 |

gpt2, mean run, below 0.90 without cl8: cl6 -> cl3 0.8880; cl2 -> cl3 0.8902; cl6 -> cl4 0.8933.

gpt2, donor run, below 0.90 without cl8: lex8 -> cl2 0.8580; cl6 -> cl3 0.8914; cl6 -> cl4 0.8952.

pythia-160m, mean run, below 0.90 without cl8: none.

pythia-160m, donor run, below 0.90 without cl8: lex8 -> cl3 0.8832.

## 2. Own-heads damage / clean mean logit difference, per kept cell

|  | gpt2, mean run | gpt2, donor run | pythia-160m, mean run | pythia-160m, donor run |
| --- | --- | --- | --- | --- |
| mean, k = 3 | 0.7631 | 0.7771 | 0.9332 | 0.9556 |
| mean, k = 5 | 0.9669 | 0.9907 | 1.2294 | 1.2327 |
| mean, k = 10 | 1.1122 | 1.1669 | 1.3540 | 1.3547 |
| min, k = 5 | 0.5910 (cl1/ABBA) | 0.6077 (cl1/ABBA) | 0.8337 (lex7/BABA) | 0.8307 (lex5/BABA) |
| max, k = 5 | 1.5687 (cl2/BABA) | 1.6297 (cl2/BABA) | 2.3665 (cl8/ABBA) | 2.3639 (cl8/ABBA) |
| cells with mean logit difference below 0 after the knockout, k = 5 | 15 of 31 | 15 of 31 | 21 of 31 | 20 of 31 |

## 3. Heads chosen in the mean run against the donor run (same cell, same draw)

|  | gpt2 | pythia-160m |
| --- | --- | --- |
| identical top-3 sets | 59 of 62 | 49 of 62 |
| identical top-5 sets | 59 of 62 | 47 of 62 |
| identical top-10 sets | 17 of 62 | 26 of 62 |
| mean Jaccard, k = 3 | 0.9758 | 0.8952 |
| mean Jaccard, k = 5 | 0.9839 | 0.9194 |
| mean Jaccard, k = 10 | 0.8607 | 0.8847 |
| distinct top-5 sets, mean run | 10 | 8 |
| distinct top-5 sets, donor run | 9 | 5 |

gpt2, heads ever in a top 5 in the mean run (selections of 62; * never in the donor run): 5.5 (60), 8.10 (60), 7.9 (56), 8.6 (37), 5.9 (30), 6.9 (28), 3.0 (23), 7.3 (7), 0.10 (6), 6.0 (2), 8.3* (1).

gpt2, heads ever in a top 5 in the donor run (selections of 62; * never in the mean run): 5.5 (60), 8.10 (59), 7.9 (57), 8.6 (37), 5.9 (30), 6.9 (28), 3.0 (24), 7.3 (7), 0.10 (6), 6.0 (2).

pythia-160m, heads ever in a top 5 in the mean run (selections of 62; * never in the donor run): 8.9 (62), 3.2 (60), 4.11 (60), 6.6 (58), 1.6 (50), 3.0 (7), 6.5 (3), 7.2* (3), 7.9 (3), 9.5 (2), 4.1 (1), 5.8* (1).

pythia-160m, heads ever in a top 5 in the donor run (selections of 62; * never in the mean run): 8.9 (62), 3.2 (60), 4.11 (60), 6.6 (58), 1.6 (40), 3.0 (20), 6.5 (4), 4.1 (2), 7.9 (2), 9.5 (2).

## 4. Clean logit differences in the two runs

|  | gpt2 | pythia-160m |
| --- | --- | --- |
| largest absolute difference, one prompt | 3.81e-05 (lex5/ABBA) | 0 (lex1/ABBA) |
| prompts compared (all 32 cells) | 3200 | 3200 |
| same kept cells | yes | yes |
| excluded in the mean run | lex8/ABBA | lex8/ABBA |
