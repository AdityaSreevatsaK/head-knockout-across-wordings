# The result tables of the paper

Written by `make_tables.py`. TE is transfer efficiency, with its 95% jackknife interval in brackets.

## Table 2. TE for the three set sizes, main run

|  | GPT-2 small | Pythia-160M |
| --- | --- | --- |
| TE, 5 heads (planned) | 0.963 (0.917 to 1.011) | 0.983 (0.949 to 1.018) |
| Decision for 5 heads (planned) | above 0.90 | above 0.90 |
| TE, 3 heads | 0.940 (0.878 to 1.007) | 0.955 (0.910 to 1.001) |
| TE, 10 heads | 0.991 (0.978 to 1.004) | 0.978 (0.968 to 0.989) |
| Damage, other wordings' heads | 3.286 | 5.572 |
| Damage, own heads | 3.412 | 5.670 |
| TE, pairs with a clause-level wording | 0.955 | 0.983 |
| Lowest single direction | cl6 to cl8 | lex7 to cl8 |
| Its TE | 0.698 | 0.759 |
| Target's own damage | 2.515 | 5.635 |
| Top-5 overlap between wordings | 0.795 | 0.841 |
| Top-5 overlap within a wording | 0.978 | 0.978 |

## Table 3. The wording cl8, main run (exploratory)

|  | GPT-2 small | Pythia-160M |
| --- | --- | --- |
| TE of the heads chosen on cl8, tested on the other wordings | 0.790 | 0.972 |
| TE of the other wordings' heads, tested on cl8 | 0.793 | 0.783 |
| Directions with TE below 0.90, of 240 | 32 | 16 |
| Of these, directions that involve cl8 | 29 | 15 |
| TE with cl8 left out | 0.984 | 0.999 |
| TE with any one other wording left out, range | 0.960 to 0.964 | 0.980 to 0.983 |

## Table 4. TE by number of shared heads (exploratory)

| Heads shared, of 5 | GPT-2 small, pairs | GPT-2 small, TE | Pythia-160M, pairs | Pythia-160M, TE |
| --- | --- | --- | --- | --- |
| 2 | 64 | 0.785 | 56 | 0.789 |
| 3 | 64 | 0.814 | 44 | 0.946 |
| 4 | 294 | 0.958 | 228 | 0.993 |
| 5 | 478 | 1.000 | 572 | 1.000 |

## Table 5. Other descriptive analyses, main run

|  | GPT-2 small | Pythia-160M |
| --- | --- | --- |
| 3 heads, mean ablation for knocking out only | 0.940 (0.878 to 1.007) | 0.951 (0.904 to 1.001) |
| 5 heads, mean ablation for knocking out only | 0.963 (0.917 to 1.011) | 0.981 (0.946 to 1.017) |
| 10 heads, mean ablation for knocking out only | 0.991 (0.975 to 1.006) | 0.977 (0.965 to 0.989) |
| TE within lexical wordings | 0.997 | 0.998 |
| TE within clause-level wordings | 0.930 | 0.964 |
| TE, lexical to clause-level | 0.962 | 0.977 |
| TE, clause-level to lexical | 0.964 | 0.997 |
| TE without cl4 | 0.963 (0.912 to 1.016) | 0.981 (0.946 to 1.018) |
| TE across name order, same wording | 0.832 (0.802 to 0.864) | 0.989 (0.970 to 1.007) |

## Table 6. Second run beside the main run

| Model | Heads | Damage, other wordings' heads | Damage, own heads | TE, second run | TE, main run |
| --- | --- | --- | --- | --- | --- |
| GPT-2 small | 3 | 2.489 | 2.649 | 0.940 (0.877 to 1.007) | 0.940 (0.878 to 1.007) |
| GPT-2 small | 5 | 3.204 | 3.331 | 0.962 (0.912 to 1.015) | 0.963 (0.917 to 1.011) |
| GPT-2 small | 10 | 3.767 | 3.809 | 0.989 (0.973 to 1.005) | 0.991 (0.978 to 1.004) |
| Pythia-160M | 3 | 4.183 | 4.404 | 0.950 (0.906 to 0.996) | 0.955 (0.910 to 1.001) |
| Pythia-160M | 5 | 5.535 | 5.668 | 0.977 (0.944 to 1.010) | 0.983 (0.949 to 1.018) |
| Pythia-160M | 10 | 6.122 | 6.286 | 0.974 (0.958 to 0.990) | 0.978 (0.968 to 0.989) |

## Table 9. Damage from a wording's own heads, draw 1 against draw 2

| Model | Heads | Kept cells with identical heads | Mean own-heads damage | Mean absolute difference | Relative to mean damage | SD of one draw | Relative to mean damage |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GPT-2 small | 3 | 27 of 31 | 2.697 | 0.013 | 0.005 | 0.026 | 0.010 |
| GPT-2 small | 5 | 29 of 31 | 3.412 | 0.012 | 0.003 | 0.043 | 0.013 |
| GPT-2 small | 10 | 13 of 31 | 3.986 | 0.107 | 0.027 | 0.125 | 0.031 |
| Pythia-160M | 3 | 25 of 31 | 4.510 | 0.173 | 0.038 | 0.312 | 0.069 |
| Pythia-160M | 5 | 29 of 31 | 5.670 | 0.024 | 0.004 | 0.070 | 0.012 |
| Pythia-160M | 10 | 13 of 31 | 6.299 | 0.079 | 0.013 | 0.099 | 0.016 |

## Table 10. Checks on the main result

|  | GPT-2 small | Pythia-160M |
| --- | --- | --- |
| TE, bootstrap interval | 0.915 to 0.992 | 0.947 to 1.002 |
| TE without exclusions | 0.963 (0.918 to 1.010) | 0.983 (0.951 to 1.017) |
| TE from draw 1 only | 0.962 | 0.983 |
| TE from draw 2 only | 0.964 | 0.982 |
| Cells with zero or negative own-heads damage | 0 | 0 |

## Table 11. Similarity of head sets and scores

| Model | Measure | Between wordings | Same wording, two draws | Difference | 95% interval of the difference |
| --- | --- | --- | --- | --- | --- |
| GPT-2 small | Overlap of top 5 (Jaccard) | 0.795 | 0.978 | -0.183 | -0.347 to -0.020 |
| GPT-2 small | Rank correlation of head scores | 0.786 | 0.942 | -0.157 | -0.225 to -0.088 |
| Pythia-160M | Overlap of top 5 (Jaccard) | 0.841 | 0.978 | -0.137 | -0.296 to 0.022 |
| Pythia-160M | Rank correlation of head scores | 0.644 | 0.843 | -0.199 | -0.270 to -0.129 |

## Table 12. Performance without knockout

| Wording | Name order | GPT-2 small, accuracy | GPT-2 small, logit difference | GPT-2 small, kept | Pythia-160M, accuracy | Pythia-160M, logit difference | Pythia-160M, kept |
| --- | --- | --- | --- | --- | --- | --- | --- |
| lex1 | IO first | 1.000 | 4.352 | yes | 0.980 | 3.823 | yes |
| lex1 | S first | 1.000 | 4.576 | yes | 1.000 | 7.311 | yes |
| lex2 | IO first | 1.000 | 3.935 | yes | 1.000 | 4.954 | yes |
| lex2 | S first | 0.990 | 4.211 | yes | 1.000 | 6.847 | yes |
| lex3 | IO first | 0.990 | 3.479 | yes | 0.940 | 3.021 | yes |
| lex3 | S first | 0.980 | 3.965 | yes | 1.000 | 6.503 | yes |
| lex4 | IO first | 0.990 | 3.371 | yes | 0.970 | 2.986 | yes |
| lex4 | S first | 0.990 | 3.651 | yes | 1.000 | 6.915 | yes |
| lex5 | IO first | 0.920 | 2.717 | yes | 0.850 | 2.350 | yes |
| lex5 | S first | 0.970 | 4.469 | yes | 1.000 | 6.920 | yes |
| lex6 | IO first | 1.000 | 3.151 | yes | 0.900 | 2.489 | yes |
| lex6 | S first | 0.990 | 3.979 | yes | 1.000 | 5.411 | yes |
| lex7 | IO first | 0.980 | 3.461 | yes | 0.970 | 3.320 | yes |
| lex7 | S first | 0.980 | 4.475 | yes | 0.990 | 6.874 | yes |
| lex8 | IO first | 0.780 | 1.187 | no | 0.760 | 1.561 | no |
| lex8 | S first | 0.880 | 1.625 | yes | 0.950 | 3.824 | yes |
| cl1 | IO first | 1.000 | 4.533 | yes | 1.000 | 5.748 | yes |
| cl1 | S first | 0.980 | 2.446 | yes | 1.000 | 5.929 | yes |
| cl2 | IO first | 1.000 | 4.554 | yes | 1.000 | 4.381 | yes |
| cl2 | S first | 0.970 | 2.459 | yes | 1.000 | 5.091 | yes |
| cl3 | IO first | 1.000 | 3.959 | yes | 1.000 | 5.225 | yes |
| cl3 | S first | 0.990 | 3.051 | yes | 1.000 | 6.602 | yes |
| cl4 | IO first | 1.000 | 4.155 | yes | 1.000 | 4.436 | yes |
| cl4 | S first | 1.000 | 3.791 | yes | 1.000 | 6.214 | yes |
| cl5 | IO first | 0.990 | 3.906 | yes | 0.990 | 5.329 | yes |
| cl5 | S first | 0.990 | 3.687 | yes | 1.000 | 6.602 | yes |
| cl6 | IO first | 0.980 | 2.803 | yes | 0.970 | 4.709 | yes |
| cl6 | S first | 0.970 | 2.732 | yes | 1.000 | 5.928 | yes |
| cl7 | IO first | 1.000 | 2.831 | yes | 0.850 | 1.748 | yes |
| cl7 | S first | 0.980 | 3.264 | yes | 1.000 | 6.252 | yes |
| cl8 | IO first | 0.990 | 3.143 | yes | 0.920 | 2.292 | yes |
| cl8 | S first | 0.990 | 2.650 | yes | 1.000 | 5.911 | yes |

## Table 13. Damage from 5 own heads

| Wording | GPT-2 small | GPT-2 small, S first only | Pythia-160M | Pythia-160M, S first only |
| --- | --- | --- | --- | --- |
| lex1 | 4.21 | 5.23 | 6.02 | 6.48 |
| lex2 | 3.98 | 5.03 | 5.95 | 6.13 |
| lex3 | 3.57 | 4.52 | 5.25 | 6.05 |
| lex4 | 3.25 | 4.01 | 5.58 | 6.18 |
| lex5 | 3.60 | 4.58 | 5.22 | 5.75 |
| lex6 | 3.36 | 4.30 | 5.56 | 6.77 |
| lex7 | 3.86 | 4.89 | 5.37 | 5.92 |
| lex8 | 2.24 | 2.24 | 3.68 | 3.68 |
| cl1 | 3.23 | 3.70 | 6.70 | 6.72 |
| cl2 | 3.40 | 4.01 | 4.69 | 4.95 |
| cl3 | 3.58 | 4.29 | 7.11 | 7.54 |
| cl4 | 3.80 | 4.69 | 5.53 | 5.69 |
| cl5 | 3.59 | 4.67 | 6.76 | 7.22 |
| cl6 | 2.81 | 3.63 | 5.83 | 6.09 |
| cl7 | 3.03 | 4.11 | 4.84 | 5.96 |
| cl8 | 2.51 | 2.05 | 5.63 | 5.85 |

## Table 14. Second run beside the main run, 5 heads

|  | GPT-2 small, second run | GPT-2 small, main run | Pythia-160M, second run | Pythia-160M, main run |
| --- | --- | --- | --- | --- |
| TE, pairs with a clause-level wording | 0.952 | 0.955 | 0.977 | 0.983 |
| Lowest single direction | cl8 to cl7 | cl6 to cl8 | lex7 to cl8 | lex7 to cl8 |
| Its TE | 0.686 | 0.698 | 0.759 | 0.759 |
| Target's own damage | 3.027 | 2.515 | 5.472 | 5.635 |
| TE, bootstrap interval | 0.911 to 0.994 | 0.915 to 0.992 | 0.942 to 0.996 | 0.947 to 1.002 |
| TE without exclusions | 0.963 | 0.963 | 0.977 | 0.983 |
| TE from draw 1 only | 0.960 | 0.962 | 0.977 | 0.983 |
| TE from draw 2 only | 0.964 | 0.964 | 0.976 | 0.982 |
| Cells with zero or negative own-heads damage | 0 | 0 | 0 | 0 |
| Damage, random sets | 0.048 | 0.116 | 0.120 | 0.189 |
| Kept cells with identical heads in both draws | 28 of 31 | 29 of 31 | 28 of 31 | 29 of 31 |
| Mean absolute difference between draws | 0.020 | 0.012 | 0.012 | 0.024 |
| SD of one draw | 0.050 | 0.043 | 0.041 | 0.070 |
| Top-5 overlap between wordings | 0.797 | 0.795 | 0.832 | 0.841 |
| Top-5 overlap within a wording | 0.968 | 0.978 | 0.968 | 0.978 |
| TE within lexical wordings | 1.000 | 0.997 | 0.993 | 0.998 |
| TE within clause-level wordings | 0.927 | 0.930 | 0.957 | 0.964 |
| TE, lexical to clause-level | 0.968 | 0.962 | 0.968 | 0.977 |
| TE, clause-level to lexical | 0.955 | 0.964 | 0.993 | 0.997 |
| TE without cl4 | 0.962 | 0.963 | 0.976 | 0.981 |
| TE across name order, same wording | 0.827 | 0.832 | 0.985 | 0.989 |
| In the text: interval of TE across name order | 0.795 to 0.861 | 0.802 to 0.864 | 0.969 to 1.001 | 0.970 to 1.007 |
| In the text: interval of the overlap difference | -0.316 to -0.025 | -0.347 to -0.020 | -0.235 to -0.036 | -0.296 to 0.022 |

## Table 15. The wording cl8 in both runs (exploratory)

|  | GPT-2 small, second run | GPT-2 small, main run | Pythia-160M, second run | Pythia-160M, main run |
| --- | --- | --- | --- | --- |
| TE of the heads chosen on cl8, tested on the other wordings | 0.733 | 0.790 | 0.944 | 0.972 |
| TE of the other wordings' heads, tested on cl8 | 0.822 | 0.793 | 0.797 | 0.783 |
| Directions with TE below 0.90, of 240 | 30 | 32 | 18 | 16 |
| Of these, directions that involve cl8 | 27 | 29 | 18 | 15 |
| TE with cl8 left out | 0.986 | 0.984 | 0.992 | 0.999 |
