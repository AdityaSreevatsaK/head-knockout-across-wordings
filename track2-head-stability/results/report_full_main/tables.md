## (a) Primary result

k = 5, donor replacement, margin 0.90. The decision uses the jackknife interval. TE over the pairs that involve a clause-level wording (as source, target or both) can only withhold a conclusion of robustness. The lowest direction is the single pair of wordings with the lowest TE. Overlap is the Jaccard index of two head sets, draw 1 against draw 2. The bootstrap interval is a check.

| Quantity | gpt2 | pythia-160m |
| --- | --- | --- |
| TE | 0.963 | 0.983 |
| 95% jackknife interval | 0.917 to 1.011 | 0.949 to 1.018 |
| Decision | wholly above the margin: wording-robust for practical purposes, for this set of wordings | wholly above the margin: wording-robust for practical purposes, for this set of wordings |
| TE, pairs with a clause-level wording | 0.955 | 0.983 |
| Lowest direction | cl6 to cl8: 0.698 (own damage of cl8: 2.515; 2 of 2 name orders) | lex7 to cl8: 0.759 (own damage of cl8: 5.635; 2 of 2 name orders) |
| Top-5 overlap, between wordings | 0.795 | 0.841 |
| Top-5 overlap, same wording | 0.978 | 0.978 |
| 95% bootstrap interval (check) | 0.915 to 0.992 | 0.947 to 1.002 |
| Wordings kept | 16 of 16 | 16 of 16 |
| Notes |  |  |

Source: `full_main.json` (sha256 `0500c34953c2fd5fbdbd0d45217ae5031274734f37a66356618b0cb23c257dd3`)

## (b) Clean performance per cell: gpt2

A cell is excluded if accuracy is below 0.8 or the mean logit difference is below 1. 31 of 32 cells kept, 100 held-out prompts per cell.

| Wording | Name order | Accuracy | Mean logit difference | Status |
| --- | --- | --- | --- | --- |
| lex1 | IO first | 1.000 | 4.352 | kept |
| lex1 | S first | 1.000 | 4.576 | kept |
| lex2 | IO first | 1.000 | 3.935 | kept |
| lex2 | S first | 0.990 | 4.211 | kept |
| lex3 | IO first | 0.990 | 3.479 | kept |
| lex3 | S first | 0.980 | 3.965 | kept |
| lex4 | IO first | 0.990 | 3.371 | kept |
| lex4 | S first | 0.990 | 3.651 | kept |
| lex5 | IO first | 0.920 | 2.717 | kept |
| lex5 | S first | 0.970 | 4.469 | kept |
| lex6 | IO first | 1.000 | 3.151 | kept |
| lex6 | S first | 0.990 | 3.979 | kept |
| lex7 | IO first | 0.980 | 3.461 | kept |
| lex7 | S first | 0.980 | 4.475 | kept |
| lex8 | IO first | 0.780 | 1.187 | excluded |
| lex8 | S first | 0.880 | 1.625 | kept |
| cl1 | IO first | 1.000 | 4.533 | kept |
| cl1 | S first | 0.980 | 2.446 | kept |
| cl2 | IO first | 1.000 | 4.554 | kept |
| cl2 | S first | 0.970 | 2.459 | kept |
| cl3 | IO first | 1.000 | 3.959 | kept |
| cl3 | S first | 0.990 | 3.051 | kept |
| cl4 | IO first | 1.000 | 4.155 | kept |
| cl4 | S first | 1.000 | 3.791 | kept |
| cl5 | IO first | 0.990 | 3.906 | kept |
| cl5 | S first | 0.990 | 3.687 | kept |
| cl6 | IO first | 0.980 | 2.803 | kept |
| cl6 | S first | 0.970 | 2.732 | kept |
| cl7 | IO first | 1.000 | 2.831 | kept |
| cl7 | S first | 0.980 | 3.264 | kept |
| cl8 | IO first | 0.990 | 3.143 | kept |
| cl8 | S first | 0.990 | 2.650 | kept |

Source: `full_main.json` (sha256 `0500c34953c2fd5fbdbd0d45217ae5031274734f37a66356618b0cb23c257dd3`)

## (b) Clean performance per cell: pythia-160m

A cell is excluded if accuracy is below 0.8 or the mean logit difference is below 1. 31 of 32 cells kept, 100 held-out prompts per cell.

| Wording | Name order | Accuracy | Mean logit difference | Status |
| --- | --- | --- | --- | --- |
| lex1 | IO first | 0.980 | 3.823 | kept |
| lex1 | S first | 1.000 | 7.311 | kept |
| lex2 | IO first | 1.000 | 4.954 | kept |
| lex2 | S first | 1.000 | 6.847 | kept |
| lex3 | IO first | 0.940 | 3.021 | kept |
| lex3 | S first | 1.000 | 6.503 | kept |
| lex4 | IO first | 0.970 | 2.986 | kept |
| lex4 | S first | 1.000 | 6.915 | kept |
| lex5 | IO first | 0.850 | 2.350 | kept |
| lex5 | S first | 1.000 | 6.920 | kept |
| lex6 | IO first | 0.900 | 2.489 | kept |
| lex6 | S first | 1.000 | 5.411 | kept |
| lex7 | IO first | 0.970 | 3.320 | kept |
| lex7 | S first | 0.990 | 6.874 | kept |
| lex8 | IO first | 0.760 | 1.561 | excluded |
| lex8 | S first | 0.950 | 3.824 | kept |
| cl1 | IO first | 1.000 | 5.748 | kept |
| cl1 | S first | 1.000 | 5.929 | kept |
| cl2 | IO first | 1.000 | 4.381 | kept |
| cl2 | S first | 1.000 | 5.091 | kept |
| cl3 | IO first | 1.000 | 5.225 | kept |
| cl3 | S first | 1.000 | 6.602 | kept |
| cl4 | IO first | 1.000 | 4.436 | kept |
| cl4 | S first | 1.000 | 6.214 | kept |
| cl5 | IO first | 0.990 | 5.329 | kept |
| cl5 | S first | 1.000 | 6.602 | kept |
| cl6 | IO first | 0.970 | 4.709 | kept |
| cl6 | S first | 1.000 | 5.928 | kept |
| cl7 | IO first | 0.850 | 1.748 | kept |
| cl7 | S first | 1.000 | 6.252 | kept |
| cl8 | IO first | 0.920 | 2.292 | kept |
| cl8 | S first | 1.000 | 5.911 | kept |

Source: `full_main.json` (sha256 `0500c34953c2fd5fbdbd0d45217ae5031274734f37a66356618b0cb23c257dd3`)

## (c) Secondary TE: gpt2

Descriptive: the decision rule does not apply. Rows without a k use k = 5 and donor replacement.

| Analysis | TE | 95% jackknife interval | Wordings used | Notes |
| --- | --- | --- | --- | --- |
| k = 3, donor replacement | 0.940 | 0.878 to 1.007 | 16 |  |
| k = 10, donor replacement | 0.991 | 0.978 to 1.004 | 16 |  |
| k = 3, mean ablation (selection and knockout) | not run | not run |  | not in the input files |
| k = 5, mean ablation (selection and knockout) | not run | not run |  | not in the input files |
| k = 10, mean ablation (selection and knockout) | not run | not run |  | not in the input files |
| k = 3, mean ablation (knockout only, donor-selected heads) | 0.940 | 0.878 to 1.007 | 16 |  |
| k = 5, mean ablation (knockout only, donor-selected heads) | 0.963 | 0.917 to 1.011 | 16 |  |
| k = 10, mean ablation (knockout only, donor-selected heads) | 0.991 | 0.975 to 1.006 | 16 |  |
| without cl4 | 0.963 | 0.912 to 1.016 | 15 |  |
| across name order, same wording | 0.832 | 0.802 to 0.864 | 15 |  |
| no exclusions | 0.963 | 0.918 to 1.010 | 16 |  |
| within lexical | 0.997 | point value only | 8 |  |
| within clause-level | 0.930 | point value only | 8 |  |
| lexical to clause-level | 0.962 | point value only | 16 |  |
| clause-level to lexical | 0.964 | point value only | 16 |  |

Source: `full_main.json` (sha256 `0500c34953c2fd5fbdbd0d45217ae5031274734f37a66356618b0cb23c257dd3`)

## (c) Secondary TE: pythia-160m

Descriptive: the decision rule does not apply. Rows without a k use k = 5 and donor replacement.

| Analysis | TE | 95% jackknife interval | Wordings used | Notes |
| --- | --- | --- | --- | --- |
| k = 3, donor replacement | 0.955 | 0.910 to 1.001 | 16 |  |
| k = 10, donor replacement | 0.978 | 0.968 to 0.989 | 16 |  |
| k = 3, mean ablation (selection and knockout) | not run | not run |  | not in the input files |
| k = 5, mean ablation (selection and knockout) | not run | not run |  | not in the input files |
| k = 10, mean ablation (selection and knockout) | not run | not run |  | not in the input files |
| k = 3, mean ablation (knockout only, donor-selected heads) | 0.951 | 0.904 to 1.001 | 16 |  |
| k = 5, mean ablation (knockout only, donor-selected heads) | 0.981 | 0.946 to 1.017 | 16 |  |
| k = 10, mean ablation (knockout only, donor-selected heads) | 0.977 | 0.965 to 0.989 | 16 |  |
| without cl4 | 0.981 | 0.946 to 1.018 | 15 |  |
| across name order, same wording | 0.989 | 0.970 to 1.007 | 15 |  |
| no exclusions | 0.983 | 0.951 to 1.017 | 16 |  |
| within lexical | 0.998 | point value only | 8 |  |
| within clause-level | 0.964 | point value only | 8 |  |
| lexical to clause-level | 0.977 | point value only | 16 |  |
| clause-level to lexical | 0.997 | point value only | 16 |  |

Source: `full_main.json` (sha256 `0500c34953c2fd5fbdbd0d45217ae5031274734f37a66356618b0cb23c257dd3`)

## (d) TE for each direction: gpt2

Rows: wording the heads were selected on. Columns: wording they were knocked out on. Damage is divided by the damage from the column wording's own heads, averaged over draws and name orders first. Point values only. * one name order only, because a cell is excluded.

| Selected on | lex1 | lex2 | lex3 | lex4 | lex5 | lex6 | lex7 | lex8 | cl1 | cl2 | cl3 | cl4 | cl5 | cl6 | cl7 | cl8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lex1 | own | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.02 | 1.01* | 1.03 | 0.97 | 0.94 | 0.97 | 1.00 | 1.02 | 1.00 | 0.79 |
| lex2 | 1.00 | own | 1.00 | 1.00 | 1.00 | 1.00 | 1.02 | 1.01* | 1.03 | 0.97 | 0.94 | 0.97 | 1.00 | 1.02 | 1.00 | 0.79 |
| lex3 | 1.00 | 1.00 | own | 1.00 | 1.00 | 1.00 | 1.02 | 1.01* | 1.03 | 0.97 | 0.94 | 0.97 | 1.00 | 1.02 | 1.00 | 0.79 |
| lex4 | 1.00 | 1.00 | 1.00 | own | 1.00 | 1.00 | 1.02 | 1.01* | 1.03 | 0.97 | 0.94 | 0.97 | 1.00 | 1.02 | 1.00 | 0.79 |
| lex5 | 1.00 | 1.00 | 1.00 | 1.00 | own | 1.00 | 1.02 | 1.01* | 1.03 | 0.97 | 0.94 | 0.97 | 1.00 | 1.02 | 1.00 | 0.79 |
| lex6 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | own | 1.02 | 1.01* | 1.03 | 0.97 | 0.94 | 0.97 | 1.00 | 1.02 | 1.00 | 0.79 |
| lex7 | 0.98 | 0.98 | 0.97 | 0.98 | 0.98 | 0.98 | own | 1.01* | 1.00 | 0.95 | 0.92 | 0.93 | 0.97 | 1.01 | 0.99 | 0.74 |
| lex8 | 0.97* | 0.96* | 0.96* | 0.96* | 0.97* | 0.97* | 0.97* | own | 0.96* | 0.86* | 0.95* | 0.95* | 0.95* | 0.96* | 0.95* | 0.96* |
| cl1 | 0.97 | 0.95 | 0.96 | 0.95 | 0.96 | 0.96 | 0.98 | 1.01* | own | 0.94 | 0.91 | 0.92 | 0.97 | 0.98 | 0.96 | 0.76 |
| cl2 | 1.00 | 0.98 | 0.96 | 0.99 | 0.98 | 1.00 | 1.01 | 1.05* | 1.02 | own | 0.90 | 0.92 | 0.95 | 1.04 | 1.00 | 0.77 |
| cl3 | 1.00 | 0.98 | 0.99 | 0.98 | 1.00 | 0.99 | 1.01 | 1.01* | 1.03 | 0.95 | own | 1.00 | 1.01 | 0.99 | 0.97 | 0.90 |
| cl4 | 1.00 | 0.98 | 0.99 | 0.98 | 1.00 | 0.99 | 1.01 | 1.01* | 1.03 | 0.95 | 1.00 | own | 1.01 | 0.99 | 0.97 | 0.90 |
| cl5 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.02 | 1.01* | 1.03 | 0.97 | 0.94 | 0.97 | own | 1.02 | 1.00 | 0.79 |
| cl6 | 0.96 | 0.95 | 0.95 | 0.95 | 0.95 | 0.96 | 0.98 | 1.01* | 0.97 | 0.93 | 0.89 | 0.90 | 0.94 | own | 0.98 | 0.70 |
| cl7 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.02 | 1.01* | 1.03 | 0.97 | 0.94 | 0.97 | 1.00 | 1.02 | own | 0.79 |
| cl8 | 0.80 | 0.76 | 0.81 | 0.80 | 0.85 | 0.79 | 0.80 | 0.87* | 0.82 | 0.74 | 0.79 | 0.77 | 0.80 | 0.76 | 0.75 | own |

Source: `full_main.json` (sha256 `0500c34953c2fd5fbdbd0d45217ae5031274734f37a66356618b0cb23c257dd3`)

## (d) TE for each direction: pythia-160m

Rows: wording the heads were selected on. Columns: wording they were knocked out on. Damage is divided by the damage from the column wording's own heads, averaged over draws and name orders first. Point values only. * one name order only, because a cell is excluded.

| Selected on | lex1 | lex2 | lex3 | lex4 | lex5 | lex6 | lex7 | lex8 | cl1 | cl2 | cl3 | cl4 | cl5 | cl6 | cl7 | cl8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lex1 | own | 1.01 | 1.01 | 0.98 | 1.03 | 0.99 | 1.01 | 1.03* | 1.03 | 1.02 | 0.97 | 1.03 | 1.00 | 1.02 | 1.02 | 0.80 |
| lex2 | 0.98 | own | 1.00 | 0.96 | 1.00 | 0.97 | 0.99 | 1.00* | 1.00 | 1.00 | 0.94 | 1.00 | 0.99 | 1.00 | 1.00 | 0.77 |
| lex3 | 0.98 | 1.00 | own | 0.96 | 1.00 | 0.97 | 0.99 | 1.00* | 1.00 | 1.00 | 0.94 | 1.00 | 0.99 | 1.00 | 1.00 | 0.77 |
| lex4 | 1.02 | 1.01 | 1.02 | own | 1.07 | 1.00 | 1.03 | 1.06* | 1.06 | 1.04 | 1.00 | 1.07 | 1.01 | 1.04 | 1.05 | 0.82 |
| lex5 | 0.98 | 1.00 | 1.00 | 0.96 | own | 0.97 | 0.99 | 1.00* | 1.00 | 1.00 | 0.94 | 1.00 | 0.99 | 1.00 | 1.00 | 0.77 |
| lex6 | 1.02 | 1.01 | 1.02 | 1.00 | 1.07 | own | 1.03 | 1.06* | 1.06 | 1.04 | 1.00 | 1.07 | 1.01 | 1.04 | 1.05 | 0.82 |
| lex7 | 0.98 | 1.00 | 1.00 | 0.95 | 1.01 | 0.97 | own | 0.98* | 1.00 | 1.01 | 0.94 | 0.99 | 0.98 | 1.00 | 1.01 | 0.76 |
| lex8 | 0.96* | 1.00* | 1.00* | 0.93* | 1.00* | 0.96* | 0.99* | own | 1.00* | 1.00* | 0.88* | 1.00* | 0.98* | 1.00* | 1.00* | 0.78* |
| cl1 | 0.98 | 1.00 | 1.00 | 0.96 | 1.00 | 0.97 | 0.99 | 1.00* | own | 1.00 | 0.94 | 1.00 | 0.99 | 1.00 | 1.00 | 0.77 |
| cl2 | 0.98 | 1.00 | 1.00 | 0.96 | 1.00 | 0.97 | 0.99 | 1.00* | 1.00 | own | 0.94 | 1.00 | 0.99 | 1.00 | 1.00 | 0.77 |
| cl3 | 1.02 | 1.01 | 1.02 | 1.00 | 1.07 | 1.00 | 1.03 | 1.06* | 1.06 | 1.04 | own | 1.07 | 1.01 | 1.04 | 1.05 | 0.82 |
| cl4 | 0.98 | 1.00 | 1.00 | 0.96 | 1.00 | 0.97 | 0.99 | 1.00* | 1.00 | 1.00 | 0.94 | own | 0.99 | 1.00 | 1.00 | 0.77 |
| cl5 | 1.00 | 1.01 | 1.01 | 0.98 | 1.03 | 0.99 | 1.01 | 1.03* | 1.03 | 1.02 | 0.97 | 1.03 | own | 1.02 | 1.02 | 0.80 |
| cl6 | 0.98 | 1.00 | 1.00 | 0.96 | 1.00 | 0.97 | 0.99 | 1.00* | 1.00 | 1.00 | 0.94 | 1.00 | 0.99 | own | 1.00 | 0.77 |
| cl7 | 0.98 | 1.00 | 1.00 | 0.96 | 1.00 | 0.97 | 0.99 | 1.00* | 1.00 | 1.00 | 0.94 | 1.00 | 0.99 | 1.00 | own | 0.77 |
| cl8 | 1.00 | 0.94 | 0.96 | 0.99 | 1.05 | 1.05 | 1.05 | 1.12* | 0.92 | 0.93 | 0.92 | 0.96 | 0.93 | 0.91 | 0.99 | own |

Source: `full_main.json` (sha256 `0500c34953c2fd5fbdbd0d45217ae5031274734f37a66356618b0cb23c257dd3`)

## (e) Own heads against random heads: gpt2

Mean drop in logit difference on held-out prompts. Random sets are matched by layer to the cell's own heads.

| Wording | Name order | Own heads | Random sets, mean | Random sets, range | Random sets at least as damaging | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| lex1 | IO first | 3.194 | 0.219 | -0.071 to 0.798 | 0 of 20 |  |
| lex1 | S first | 5.225 | 0.164 | -0.162 to 0.678 | 0 of 20 |  |
| lex2 | IO first | 2.924 | 0.149 | -0.030 to 0.613 | 0 of 20 |  |
| lex2 | S first | 5.031 | 0.169 | -0.126 to 0.675 | 0 of 20 |  |
| lex3 | IO first | 2.619 | 0.174 | -0.082 to 0.495 | 0 of 20 |  |
| lex3 | S first | 4.525 | 0.141 | -0.201 to 0.645 | 0 of 20 |  |
| lex4 | IO first | 2.485 | 0.052 | -0.077 to 0.420 | 0 of 20 |  |
| lex4 | S first | 4.012 | 0.185 | -0.169 to 0.696 | 0 of 20 |  |
| lex5 | IO first | 2.612 | 0.068 | -0.093 to 0.511 | 0 of 20 |  |
| lex5 | S first | 4.579 | 0.128 | -0.354 to 0.521 | 0 of 20 |  |
| lex6 | IO first | 2.425 | 0.184 | -0.031 to 0.541 | 0 of 20 |  |
| lex6 | S first | 4.302 | 0.093 | -0.209 to 0.635 | 0 of 20 |  |
| lex7 | IO first | 2.821 | 0.129 | -0.020 to 0.576 | 0 of 20 |  |
| lex7 | S first | 4.892 | 0.144 | -0.118 to 0.604 | 0 of 20 |  |
| lex8 | IO first | 1.877 | 0.096 | -0.177 to 0.293 | 0 of 20 | excluded |
| lex8 | S first | 2.244 | 0.148 | -0.130 to 0.722 | 0 of 20 |  |
| cl1 | IO first | 2.755 | 0.125 | -0.107 to 0.576 | 0 of 20 |  |
| cl1 | S first | 3.701 | 0.154 | -0.371 to 0.748 | 0 of 20 |  |
| cl2 | IO first | 2.797 | 0.116 | -0.122 to 0.363 | 0 of 20 |  |
| cl2 | S first | 4.007 | 0.000 | -0.331 to 0.305 | 0 of 20 |  |
| cl3 | IO first | 2.873 | 0.097 | -0.152 to 0.468 | 0 of 20 |  |
| cl3 | S first | 4.285 | 0.188 | -0.336 to 0.841 | 0 of 20 |  |
| cl4 | IO first | 2.910 | 0.019 | -0.176 to 0.290 | 0 of 20 |  |
| cl4 | S first | 4.686 | 0.021 | -0.393 to 0.553 | 0 of 20 |  |
| cl5 | IO first | 2.504 | 0.109 | -0.164 to 0.486 | 0 of 20 |  |
| cl5 | S first | 4.672 | 0.142 | -0.316 to 0.725 | 0 of 20 |  |
| cl6 | IO first | 1.986 | 0.068 | -0.090 to 0.219 | 0 of 20 |  |
| cl6 | S first | 3.627 | 0.077 | -0.222 to 0.853 | 0 of 20 |  |
| cl7 | IO first | 1.944 | 0.061 | -0.175 to 0.401 | 0 of 20 |  |
| cl7 | S first | 4.107 | 0.216 | -0.478 to 0.713 | 0 of 20 |  |
| cl8 | IO first | 2.984 | 0.007 | -0.230 to 0.376 | 0 of 20 |  |
| cl8 | S first | 2.046 | 0.059 | -0.064 to 0.287 | 0 of 20 |  |
| kept cells, mean |  | 3.412 | 0.116 |  |  |  |

Source: `full_main.json` (sha256 `0500c34953c2fd5fbdbd0d45217ae5031274734f37a66356618b0cb23c257dd3`)

## (e) Own heads against random heads: pythia-160m

Mean drop in logit difference on held-out prompts. Random sets are matched by layer to the cell's own heads.

| Wording | Name order | Own heads | Random sets, mean | Random sets, range | Random sets at least as damaging | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| lex1 | IO first | 5.551 | 0.110 | -0.299 to 1.266 | 0 of 20 |  |
| lex1 | S first | 6.484 | 0.258 | -0.221 to 1.503 | 0 of 20 |  |
| lex2 | IO first | 5.782 | 0.226 | -0.430 to 1.657 | 0 of 20 |  |
| lex2 | S first | 6.126 | 0.237 | -0.197 to 0.965 | 0 of 20 |  |
| lex3 | IO first | 4.446 | 0.127 | -0.332 to 0.657 | 0 of 20 |  |
| lex3 | S first | 6.053 | 0.192 | -0.176 to 0.787 | 0 of 20 |  |
| lex4 | IO first | 4.990 | 0.234 | -0.440 to 1.643 | 0 of 20 |  |
| lex4 | S first | 6.177 | 0.336 | -0.076 to 1.464 | 0 of 20 |  |
| lex5 | IO first | 4.692 | 0.149 | -0.323 to 1.036 | 0 of 20 |  |
| lex5 | S first | 5.748 | 0.133 | -0.316 to 0.763 | 0 of 20 |  |
| lex6 | IO first | 4.359 | -0.001 | -0.624 to 0.435 | 0 of 20 |  |
| lex6 | S first | 6.770 | 0.338 | -0.275 to 1.546 | 0 of 20 |  |
| lex7 | IO first | 4.823 | 0.176 | -0.250 to 1.011 | 0 of 20 |  |
| lex7 | S first | 5.917 | 0.327 | -0.062 to 2.109 | 0 of 20 |  |
| lex8 | IO first | 2.807 | 0.179 | -0.359 to 0.719 | 0 of 20 | excluded |
| lex8 | S first | 3.679 | 0.263 | -0.248 to 0.795 | 0 of 20 |  |
| cl1 | IO first | 6.673 | 0.210 | -0.292 to 0.594 | 0 of 20 |  |
| cl1 | S first | 6.724 | 0.232 | -0.299 to 0.804 | 0 of 20 |  |
| cl2 | IO first | 4.435 | 0.043 | -0.252 to 0.434 | 0 of 20 |  |
| cl2 | S first | 4.951 | 0.277 | 0.062 to 0.642 | 0 of 20 |  |
| cl3 | IO first | 6.676 | 0.210 | -0.707 to 1.241 | 0 of 20 |  |
| cl3 | S first | 7.536 | 0.409 | -0.508 to 1.771 | 0 of 20 |  |
| cl4 | IO first | 5.371 | 0.066 | -0.958 to 0.983 | 0 of 20 |  |
| cl4 | S first | 5.688 | 0.074 | -0.412 to 0.715 | 0 of 20 |  |
| cl5 | IO first | 6.288 | 0.153 | -0.209 to 0.700 | 0 of 20 |  |
| cl5 | S first | 7.223 | 0.135 | -0.370 to 1.627 | 0 of 20 |  |
| cl6 | IO first | 5.567 | 0.171 | -0.262 to 1.007 | 0 of 20 |  |
| cl6 | S first | 6.087 | 0.346 | 0.043 to 0.892 | 0 of 20 |  |
| cl7 | IO first | 3.714 | 0.267 | -0.373 to 1.326 | 0 of 20 |  |
| cl7 | S first | 5.963 | 0.273 | -0.262 to 0.783 | 0 of 20 |  |
| cl8 | IO first | 5.417 | -0.102 | -0.784 to 0.340 | 0 of 20 |  |
| cl8 | S first | 5.852 | 0.000 | -0.502 to 0.366 | 0 of 20 |  |
| kept cells, mean |  | 5.670 | 0.189 |  |  |  |

Source: `full_main.json` (sha256 `0500c34953c2fd5fbdbd0d45217ae5031274734f37a66356618b0cb23c257dd3`)

## (f) Similarity of the selected heads

Always draw 1 against draw 2. The same-wording value is the reference for the value between wordings. Descriptive.

| Model | Measure | Between wordings | Same wording | Difference | 95% jackknife interval of the difference | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| gpt2 | top-5 overlap (Jaccard) | 0.795 | 0.978 | -0.183 | -0.347 to -0.020 |  |
| gpt2 | rank correlation of head scores (Spearman) | 0.786 | 0.942 | -0.157 | -0.225 to -0.088 |  |
| pythia-160m | top-5 overlap (Jaccard) | 0.841 | 0.978 | -0.137 | -0.296 to 0.022 |  |
| pythia-160m | rank correlation of head scores (Spearman) | 0.644 | 0.843 | -0.199 | -0.270 to -0.129 |  |

Source: `full_main.json` (sha256 `0500c34953c2fd5fbdbd0d45217ae5031274734f37a66356618b0cb23c257dd3`)

## (g) Noise reference

Damage from a wording's own heads, selected on draw 1 against draw 2, donor replacement. A difference of exactly 0 with identical heads in every kept cell means that the second selection gave no noise at that k. Relative values are divided by the mean damage.

| Model | k | Kept cells with identical heads in both draws | Mean damage | Mean absolute difference between draws | Relative to mean damage | SD of one draw | Relative to mean damage | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gpt2 | 3 | 27 of 31 | 2.697 | 0.013 | 0.005 | 0.026 | 0.010 |  |
| gpt2 | 5 | 29 of 31 | 3.412 | 0.012 | 0.003 | 0.043 | 0.013 |  |
| gpt2 | 10 | 13 of 31 | 3.986 | 0.107 | 0.027 | 0.125 | 0.031 |  |
| pythia-160m | 3 | 25 of 31 | 4.510 | 0.173 | 0.038 | 0.312 | 0.069 |  |
| pythia-160m | 5 | 29 of 31 | 5.670 | 0.024 | 0.004 | 0.070 | 0.012 |  |
| pythia-160m | 10 | 13 of 31 | 6.299 | 0.079 | 0.013 | 0.099 | 0.016 |  |

Source: `full_main.json` (sha256 `0500c34953c2fd5fbdbd0d45217ae5031274734f37a66356618b0cb23c257dd3`)

## Figures

- fig_te.png
- fig_te.pdf
- fig_random.png
- fig_random.pdf
- fig_directions_gpt2.png
- fig_directions_gpt2.pdf
- fig_directions_pythia-160m.png
- fig_directions_pythia-160m.pdf

Source: `full_main.json` (sha256 `0500c34953c2fd5fbdbd0d45217ae5031274734f37a66356618b0cb23c257dd3`)
