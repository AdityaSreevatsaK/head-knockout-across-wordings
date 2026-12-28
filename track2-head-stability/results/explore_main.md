# Track 2: description of the full run (exploratory, not planned)

Everything in this file is exploratory, not planned, unless a line says it is in plan.md. It was written after the primary result was known, has no decision rule and changes no conclusion. Donor replacement, k = 5 unless another k is given. Only kept cells count (lex8 with IO first is excluded in both models). Heads are written layer.head. IO first is ABBA, S first is BABA.

Inputs (SHA-256):

- `raw/20261226T063343565502Z_full_gpt2.jsonl`: b06bbc227c3474dfa0969e6ba3d1f33bee70b30504bd221fd1485e95736bd8ad
- `raw/20261226T063329015547Z_full_pythia-160m.jsonl`: 1855fd5acecfae058ff8c8f3284b4d30f5951de43790caf5178b6f9ec5aee91b
- `results/full_main.json`: 0500c34953c2fd5fbdbd0d45217ae5031274734f37a66356618b0cb23c257dd3

## 1. Top-5 head sets (exploratory, not planned)

|  | GPT-2 small | Pythia-160M |
| --- | --- | --- |
| selections (kept cells x 2 draws) | 62 | 62 |
| distinct top-5 sets | 9 | 5 |
| heads in every selection | none | 8.9 |
| some kept wording differs in its top 5 | yes | yes |

plan.md's rule for a narrow interval near 1 applies only if no kept wording differs from the others in its top 5. Wordings differ in both models, so it does not apply.

### GPT-2 small

Selections each head appears in, of 62: 5.5 (60), 8.10 (59), 7.9 (57), 8.6 (37), 5.9 (30), 6.9 (28), 3.0 (24), 7.3 (7), 0.10 (6), 6.0 (2).

**IO first:** 5 distinct sets. The most common is 3.0 5.5 5.9 7.9 8.10, in 17 of 30 selections: lex1, lex2, lex3, lex4, lex5, lex6, lex7 (draw 2), cl5, cl7.

| heads in (+) and out (-) | wordings (both draws unless said) |
| --- | --- |
| +8.6 -7.9 | lex7 (draw 1), cl2, cl6 |
| +8.6 -3.0 | cl1 |
| +0.10 -3.0 | cl3, cl4 |
| +0.10 +7.3 -3.0 -5.5 | cl8 |

**S first:** 4 distinct sets. The most common is 5.5 6.9 7.9 8.6 8.10, in 27 of 32 selections: lex1, lex2, lex3, lex4, lex5, lex6, lex7, lex8 (draw 2), cl1, cl3, cl4, cl5, cl6, cl7.

| heads in (+) and out (-) | wordings (both draws unless said) |
| --- | --- |
| +7.3 -8.10 | lex8 (draw 1) |
| +7.3 -6.9 | cl2 |
| +3.0 +6.0 +7.3 -6.9 -8.6 -8.10 | cl8 |

### Pythia-160M

Selections each head appears in, of 62: 8.9 (62), 3.2 (60), 4.11 (60), 6.6 (58), 1.6 (40), 3.0 (20), 6.5 (4), 4.1 (2), 7.9 (2), 9.5 (2).

**IO first:** 2 distinct sets. The most common is 1.6 3.2 4.11 6.6 8.9, in 28 of 30 selections: lex1, lex2, lex3, lex4, lex5, lex6, lex7, cl1, cl2, cl3, cl4, cl5, cl6, cl7.

| heads in (+) and out (-) | wordings (both draws unless said) |
| --- | --- |
| +4.1 +6.5 +9.5 -3.2 -4.11 -6.6 | cl8 |

**S first:** 4 distinct sets. The most common is 3.0 3.2 4.11 6.6 8.9, in 20 of 32 selections: lex1 (draw 2), lex2, lex3, lex5, lex8, cl1, cl2, cl4, cl5 (draw 2), cl6, cl7.

| heads in (+) and out (-) | wordings (both draws unless said) |
| --- | --- |
| +1.6 -3.0 | lex1 (draw 1), lex4, lex6, cl3, cl5 (draw 1) |
| +7.9 -3.0 | lex7 |
| +1.6 +6.5 -3.0 -6.6 | cl8 |

## 2. TE with one wording left out (exploratory, not planned; leaving out cl4 is in plan.md)

| left out as source and target | GPT-2 small | Pythia-160M |
| --- | --- | --- |
| none (the main TE) | 0.9629 | 0.9828 |
| lex1 | 0.9598 | 0.9813 |
| lex2 | 0.9608 | 0.9823 |
| lex3 | 0.9606 | 0.9822 |
| lex4 | 0.9606 | 0.9812 |
| lex5 | 0.9600 | 0.9809 |
| lex6 | 0.9604 | 0.9802 |
| lex7 | 0.9604 | 0.9818 |
| lex8 | 0.9630 | 0.9830 |
| cl1 | 0.9611 | 0.9812 |
| cl2 | 0.9642 | 0.9821 |
| cl3 | 0.9640 | 0.9835 |
| cl4 | 0.9630 | 0.9812 |
| cl5 | 0.9604 | 0.9813 |
| cl6 | 0.9632 | 0.9819 |
| cl7 | 0.9607 | 0.9817 |
| cl8 | 0.9845 | 0.9986 |

No interval is given for TE without cl8: cl8 was found to be the outlier by looking at these results, so an interval computed after leaving it out would be too narrow by construction.

What the main interval in full_main.json is made of. The jackknife variance of log TE is the sum of the first two rows.

|  | GPT-2 small | Pythia-160M |
| --- | --- | --- |
| variance from wordings | 5.25e-04 | 2.66e-04 |
| variance from held-out prompts | 5.93e-07 | 6.04e-07 |
| share of the wording part that comes from leaving out cl8 | 87.8% | 90.6% |
| TE, 95% interval: sampling of held-out prompts only; the wordings and the chosen heads held fixed | 0.9629 (0.9614 to 0.9645) | 0.9828 (0.9812 to 0.9844) |

The share is the squared distance of log TE without cl8 from the mean of the 16 leave-one-out values, divided by the sum of all 16. The last row uses t with 19 degrees of freedom (20 blocks of prompts).

## 3. Each wording as source and as target (exploratory, not planned)

As a source: damage of its heads on the other wordings, divided by those targets' own damage. As a target: damage of the other wordings' heads on it, divided by its own damage. Weighting as in plan.md: damage is averaged over sources and draws inside each evaluation cell (name order, target wording), then over the cells, which count equally. The value is the ratio of the two means.

| wording | GPT-2 small, as source | GPT-2 small, as target | Pythia-160M, as source | Pythia-160M, as target |
| --- | --- | --- | --- | --- |
| lex1 | 0.985 | 0.979 | 0.995 | 0.990 |
| lex2 | 0.985 | 0.969 | 0.972 | 0.999 |
| lex3 | 0.986 | 0.972 | 0.972 | 1.003 |
| lex4 | 0.986 | 0.973 | 1.018 | 0.969 |
| lex5 | 0.986 | 0.979 | 0.972 | 1.021 |
| lex6 | 0.986 | 0.975 | 1.018 | 0.983 |
| lex7 | 0.960 | 0.997 | 0.971 | 1.008 |
| lex8 | 0.955 | 1.000 | 0.964 | 1.022 |
| cl1 | 0.945 | 1.009 | 0.971 | 1.010 |
| cl2 | 0.970 | 0.942 | 0.972 | 1.006 |
| cl3 | 0.988 | 0.925 | 1.018 | 0.949 |
| cl4 | 0.988 | 0.940 | 0.972 | 1.015 |
| cl5 | 0.986 | 0.974 | 0.995 | 0.990 |
| cl6 | 0.936 | 0.994 | 0.972 | 1.005 |
| cl7 | 0.986 | 0.970 | 0.972 | 1.012 |
| cl8 | 0.790 | 0.793 | 0.972 | 0.783 |

## 4. Single directions below 0.90 (exploratory, not planned; TE per direction is in plan.md)

|  | GPT-2 small | Pythia-160M |
| --- | --- | --- |
| directions | 240 | 240 |
| TE below 0.90 | 32 | 16 |
| of these, cl8 is the target | 14 | 15 |
| of these, cl8 is the source | 15 | 0 |
| of these, without cl8 | 3 | 1 |
| lowest | cl6 -> cl8, 0.698 | lex7 -> cl8, 0.759 |

GPT-2 small, below 0.90 without cl8 (source -> target, TE): lex8 -> cl2 0.858; cl6 -> cl3 0.891; cl6 -> cl4 0.895.

Pythia-160M, below 0.90 without cl8 (source -> target, TE): lex8 -> cl3 0.883.

## 5. Own-heads damage against random sets (exploratory, not planned; the random control is in plan.md)

| kept cells | GPT-2 small | Pythia-160M |
| --- | --- | --- |
| smallest own-heads damage | 1.944 (cl7/ABBA) | 3.679 (lex8/BABA) |
| largest own-heads damage | 5.225 (lex1/BABA) | 7.536 (cl3/BABA) |
| largest damage of one random set | 0.853 (cl6/BABA) | 2.109 (lex7/BABA) |
| random sets reaching their cell's own damage | 0 of 620 | 0 of 620 |
| smallest (own damage - largest random set) | 1.522 (lex8/BABA) | 2.388 (cl7/ABBA) |
| smallest own damage / clean logit difference | 0.608 (cl1/ABBA) | 0.831 (lex5/BABA) |
| largest own damage / clean logit difference | 1.630 (cl2/BABA) | 2.364 (cl8/ABBA) |
| cells with mean logit difference below 0 after own knockout | 15 of 31 | 20 of 31 |

Own damage is the mean of both draws. For the count of random sets, each set is compared with the draw it was matched to, as analyse.py does. Against the mean of both draws the count is 0 and 0.

Own damage by k (exploratory, not planned). The ratio is own damage / clean mean logit difference, one value per kept cell. At 1 or more, the knockout removes the whole mean logit difference.

| kept cells | GPT-2 small | Pythia-160M |
| --- | --- | --- |
| mean ratio, k = 3 | 0.777 | 0.956 |
| mean ratio, k = 5 | 0.991 | 1.233 |
| mean ratio, k = 10 | 1.167 | 1.355 |
| cells with a ratio of at least 1, k = 3 | 5 of 31 | 7 of 31 |
| cells with a ratio of at least 1, k = 5 | 15 of 31 | 20 of 31 |
| cells with a ratio of at least 1, k = 10 | 20 of 31 | 28 of 31 |
| mean own damage at k = 3 / mean own damage at k = 5 | 0.791 | 0.795 |

## 6. TE by number of shared heads (exploratory, not planned)

Ordered pairs of kept cells with the same name order and different wordings. Draw d of the source is compared with draw d of the target, so each pair of cells counts twice.

| shared heads of 5 | GPT-2 small, pairs | GPT-2 small, TE | Pythia-160M, pairs | Pythia-160M, TE |
| --- | --- | --- | --- | --- |
| 2 | 64 | 0.785 | 56 | 0.789 |
| 3 | 64 | 0.814 | 44 | 0.946 |
| 4 | 294 | 0.958 | 228 | 0.993 |
| 5 | 478 | 1.000 | 572 | 1.000 |

## 7. Name order (exploratory, not planned; the TE across name order is in plan.md, its split is not)

|  | GPT-2 small | Pythia-160M |
| --- | --- | --- |
| wordings kept in both orders | 15 | 15 |
| top-5 Jaccard, same wording, other name order | 0.433 | 0.740 |
| top-5 Jaccard, between wordings (full_main.json) | 0.795 | 0.841 |
| top-5 Jaccard, same wording, draw 1 and 2 (full_main.json) | 0.978 | 0.978 |
| TE across name order, both directions | 0.832 | 0.989 |
| TE, heads chosen IO first, tested on S first | 0.805 | 1.043 |
| TE, heads chosen S first, tested on IO first | 0.875 | 0.924 |

All three Jaccard rows compare draw 1 with draw 2, the reading analyse.py uses.
