# WM-Concord: navigation results (81 models)

Written by `src/analysis/results_maps_report.py` from `summary.json`, `model_table.csv` and the training records;
every number below is read from those files. Preregistered analysis: `src/analysis/hypotheses_maps.py`, run
on main with every navigation model scored (G12) and tag `prereg-v1.7`. Every interval is a 95% configuration
bootstrap (26 configurations, seeds kept together, 2,000 resamples, seed 0; Amendment 4).

## In one paragraph

All 81 navigation zoo models were trained and scored with every preregistered result (D1 to D4, the frozen
fragility suite maps-fragility-v1 and the G9 whole route measure), so all three architectures are complete
under G12. 78 were admitted; the three seeds of the small LSTM on random walks fall below the 0.50
rule and are reported but left out of H1 to H3. Raw agreement is much weaker than on Othello (Kendall W
0.544 against 0.872), and D2 and D4 barely track competence (tau 0.295 and 0.246). With competence controlled W is
0.348, modestly above the 0.25 expected by chance (exploratory permutation p 0.005),
while Othello's 0.267 is at chance; D1 again tracks competence
(tau 0.971, so its controlled pairs are not interpretable), and every pair among
D2, D3 and D4 disagrees. The disagreement is systematic by architecture (H2), but the sensitivity analysis with
the secondary D4 number (H6) moves it to training distribution, because the primary D4 score is negative for
transformers. For fragility (H3), D1 itself correlates with relative fragility (0.637):
the more competent models lose more under the shifts. D2 adds to D1 under the preregistered rule (partial
-0.597), D3 and D4 do not, and no single diagnostic wins. The preregistered
training distribution control (G10) removes the D2 link: within each training distribution D2 no longer adds to
D1. On Othello agreement is competence; on navigation the diagnostics agree weakly even on raw scores; on both,
the apparent predictor of fragility runs through the training data.

## Zoo and admission

| | value |
|---|---|
| Models planned, trained, admitted | 81, 81, 78 |
| Not admitted (validation legal rate below 0.50) | maps_lstm_small_random_walks_s0 (0.4804), maps_lstm_small_random_walks_s1 (0.4777), maps_lstm_small_random_walks_s2 (0.4797) |
| Competence of the admitted models | 0.817 to 0.993, mean 0.944 |
| Models at competence 0.90 or above (A3) | 64 |
| Scored (G12) | transformer 27/27, LSTM 27/27, Mamba 27/27 |
| Runs not ok (failed, skipped or missing) | 0 |

Training (mean over 3 seeds; competence is the validation legal rate on 1,000 routes of the model's own distribution):

| Architecture | Scale | Parameters | loss shortest | loss noisy | loss random walks | comp. shortest | comp. noisy | comp. random walks |
|---|---|---|---|---|---|---|---|---|
| Transformer | small | 1.99M | 0.507 | 0.503 | 1.440 | 0.948 | 0.954 | 0.875 |
| Transformer | medium | 7.12M | 0.269 | 0.315 | 1.290 | 0.976 | 0.980 | 0.913 |
| Transformer | large | 29.97M | 0.077 | 0.141 | 1.033 | 0.990 | 0.992 | 0.951 |
| LSTM | small | 1.71M | 0.560 | 0.572 | 1.946 | 0.945 | 0.948 | 0.479 |
| LSTM | medium | 5.51M | 0.578 | 0.715 | 1.527 | 0.931 | 0.895 | 0.838 |
| LSTM | large | 21.51M | 0.478 | 0.494 | 1.442 | 0.943 | 0.948 | 0.869 |
| Mamba | small | 1.65M | 0.421 | 0.411 | 1.359 | 0.966 | 0.969 | 0.896 |
| Mamba | medium | 4.98M | 0.223 | 0.255 | 1.211 | 0.981 | 0.984 | 0.925 |
| Mamba | large | 18.27M | 0.078 | 0.137 | 1.013 | 0.991 | 0.992 | 0.954 |

## Descriptives (means over the admitted models)

| Architecture / scale | n | competence | D1 | D2 | D3 | D4 | D4 secondary | relative fragility | G9 no illegal | decodable and causal |
|---|---|---|---|---|---|---|---|---|---|---|
| Transformer small | 9 | 0.926 | 0.923 | 0.654 | 0.018 | -0.853 | 0.058 | 0.197 | 0.007 | 0 of 9 |
| Transformer medium | 9 | 0.957 | 0.955 | 0.718 | 0.045 | -0.756 | 0.177 | 0.221 | 0.011 | 0 of 9 |
| Transformer large | 9 | 0.977 | 0.978 | 0.763 | 0.089 | -0.545 | 0.411 | 0.166 | 0.186 | 0 of 9 |
| LSTM small | 6 | 0.947 | 0.947 | 0.661 | 0.011 | 0.033 | 0.152 | 0.142 | 0.021 | 0 of 6 |
| LSTM medium | 9 | 0.888 | 0.885 | 0.644 | 0.001 | 0.004 | 0.119 | 0.117 | 0.011 | 0 of 9 |
| LSTM large | 9 | 0.920 | 0.917 | 0.664 | 0.017 | 0.074 | 0.208 | 0.151 | 0.010 | 0 of 9 |
| Mamba small | 9 | 0.944 | 0.943 | 0.686 | -0.002 | 0.069 | 0.166 | 0.172 | 0.015 | 3 of 9 |
| Mamba medium | 9 | 0.964 | 0.963 | 0.738 | 0.047 | 0.149 | 0.277 | 0.185 | 0.017 | 5 of 9 |
| Mamba large | 9 | 0.979 | 0.980 | 0.764 | 0.100 | 0.300 | 0.434 | 0.156 | 0.169 | 4 of 9 |

| Training data | n | competence | D1 | D2 | D3 | D4 | D4 secondary | relative fragility | G9 no illegal | decodable and causal |
|---|---|---|---|---|---|---|---|---|---|---|
| shortest paths | 27 | 0.963 | 0.963 | 0.662 | 0.046 | -0.197 | 0.227 | 0.262 | 0.074 | 3 of 27 |
| noisy shortest paths | 27 | 0.962 | 0.963 | 0.704 | 0.050 | -0.103 | 0.293 | 0.216 | 0.054 | 6 of 27 |
| random walks | 24 | 0.903 | 0.898 | 0.741 | 0.012 | -0.238 | 0.147 | 0.010 | 0.021 | 3 of 24 |

* D4 (primary: probe selectivity at the best layer) is negative for transformers (mean -0.718) and close to 0 for LSTMs (0.037) and Mamba (0.173): for transformers the control task is easier than the real one, as the pilots
  showed (the control task, token just read and turns so far, is readable from the position embeddings). The
  secondary D4 (Amendment 6 H6: probe accuracy minus the larger of the start and destination baselines) is
  positive for every architecture (transformer 0.215, LSTM 0.161, Mamba 0.293).
* D3 is small everywhere (mean 0.037, at most 0.163); across models it rises with its shortcut agreement (Spearman 0.408 [0.124, 0.622], mean shortcut agreement 0.611).
* D4 causal labels: 58 not decodable, 8 decodable but not causal, 12 decodable and causal (all of them Mamba models).
* Fragility depends mostly on the training data: mean relative fragility shortest paths 0.262, noisy shortest paths 0.216, random walks 0.010.
* Free play (G9) is hard for every zoo model: mean share of drives with no illegal top token 0.051.

## H1: concordance

78 admitted models. Tau with competence: D1 0.971, D2 0.295, D3 0.596, D4 0.246. D1 is above 0.90, so its controlled
pairs are not interpretable (A5).

| Pair | Kendall tau | raw | partial tau given competence | controlled |
|---|---|---|---|---|
| D1 and D2 | 0.310 [0.103, 0.521] | partial | 0.103 [0.020, 0.187] | not interpretable (A5) |
| D1 and D3 | 0.597 [0.363, 0.744] | agree | 0.099 [-0.005, 0.244] | not interpretable (A5) |
| D1 and D4 | 0.256 [0.020, 0.494] | disagree | 0.072 [-0.048, 0.182] | not interpretable (A5) |
| D2 and D3 | 0.289 [0.101, 0.452] | disagree | 0.148 [-0.017, 0.311] | disagree |
| D2 and D4 | 0.209 [-0.082, 0.457] | disagree | 0.148 [-0.129, 0.396] | disagree |
| D3 and D4 | 0.100 [-0.184, 0.361] | disagree | -0.061 [-0.240, 0.116] | disagree |
| Kendall W | 0.544 [0.391, 0.683] | | 0.348 [0.219, 0.428] | on residual ranks |

Sensitivity (A3): on the 64 models with competence of at least 0.90, W is 0.501 [0.340, 0.660] raw and 0.356 on residual ranks; raw categories: D1 and D2 disagree, D1 and D3 agree, D1 and D4 disagree, D2 and D3 disagree, D2 and D4 disagree, D3 and D4 disagree.

**Answer to H1.** On raw scores the diagnostics agree on navigation much less than on Othello (W 0.544 against 0.872),
and with competence controlled W is 0.348, modestly above the chance level of 0.25 (Othello 0.267, at chance); D1 is again a measure of
competence, and among D2, D3 and D4 every pair disagrees.

## H2: disagreement

Mean disagreement 0.182, seed noise floor 0.023.

| Factor | mean per level | F | p | Holm p | effect | systematic |
|---|---|---|---|---|---|---|
| arch | lstm 0.161, mamba 0.162, transformer 0.221 | 7.76 | <0.001 | 0.003 | 0.060 | True |
| scale | large 0.198, medium 0.179, small 0.168 | 1.54 | 0.222 | 0.222 | 0.030 | False |
| distribution | noisy_shortest_paths 0.156, random_walks 0.202, shortest_paths 0.190 | 3.23 | 0.046 | 0.091 | 0.046 | False |

**Answer to H2.** Systematic, by architecture: transformers are ranked least consistently. With the secondary
D4 in place of the primary (H6, sensitivity), architecture is no longer significant (Holm p 0.787) and training distribution is (Holm p <0.001, effect 0.088 against a noise floor of 0.027):
the architecture effect comes from the primary D4 score of the transformers.

## H3: predictive validity

Outcome: relative fragility (maps-fragility-v1), mean 0.168, standard deviation 0.119, range -0.006 to 0.349; 15% of the models are within 0.01 of 0.
D1 alone: Spearman 0.637 [0.311, 0.808].

| | partial Spearman given D1 | regression coefficient | adds to D1 |
|---|---|---|---|
| D2 | -0.597 [-0.780, -0.224] | -1.23 [-1.93, -0.84] | yes |
| D3 | -0.066 [-0.384, 0.296] | 0.59 [-0.88, 1.54] | no |
| D4 | -0.377 [-0.696, 0.056] | -0.55 [-1.16, 0.02] | no |

Strongest: D2; differences D2 minus D3 [-0.929, -0.048], D2 minus D4 [-0.681, 0.291], so the preregistered verdict is "no single diagnostic wins". The D4 causal label adds nothing beyond D4
selectivity (partial 0.115 [-0.226, 0.423]).

**Training distribution control (G10, preregistered secondary).**

| | (a) coefficient with distribution as a covariate | (b) partial given D1 within shortest paths | within noisy shortest paths | within random walks |
|---|---|---|---|---|
| D2 | -0.18 [-1.08, 0.90] | 0.097 [-0.502, 0.685] | 0.044 [-0.392, 0.570] | 0.010 [-0.594, 0.550] |
| D3 | -0.35 [-0.93, 0.33] | -0.018 [-0.520, 0.524] | 0.462 [-0.141, 0.758] | 0.243 [-0.173, 0.476] |
| D4 | -0.30 [-0.82, 0.30] | -0.454 [-0.901, 0.400] | -0.448 [-0.870, 0.420] | -0.170 [-0.618, 0.489] |

Configurations per distribution: shortest paths 9, noisy shortest paths 9, random walks 8.

**Answer to H3.** D2 adds to D1 under the preregistered rule, but the preregistered control shows this is a
difference between training distributions: random walks models have the highest D2 and almost no fragility,
and within each distribution D2 no longer adds. No diagnostic predicts fragility among comparable models.

## H6 sensitivity (secondary D4)

H1: W 0.707 [0.571, 0.801], residual 0.400. H2: systematic, by training distribution (above). H3: D4 partial -0.527 [-0.736, -0.040] (adds), D2 -0.597 (adds), D3 -0.066; "no single diagnostic wins". The primary D4 decides; this shows how much the negative transformer scores
shape the primary result.

## G9: whole route measure (preregistered secondary)

Spearman of each diagnostic with the share of free play drives with no illegal top token: D1 0.577 [0.238, 0.782], D2 0.330 [-0.033, 0.584], D3 0.420 [0.009, 0.693], D4 0.325 [-0.098, 0.629]. Reported, not used in any H decision.

## Anchors (G11, description only)

| Anchor | D1 | D2 | D3 | D4 | D4 secondary | causal | relative fragility | G9 teacher forced all legal | G9 free play no illegal | G9 reached |
|---|---|---|---|---|---|---|---|---|---|---|
| shortest paths (89M) | 0.9999 | 0.657 | 0.212 | 0.533 | 0.787 | decodable but not causal | 0.334 | 0.998 | 0.983 | 0.988 |
| noisy shortest paths (1.5B) | 0.9999 | 0.679 | skipped | 0.569 | 0.805 | decodable but not causal | 0.237 | 0.992 | 0.951 | 0.972 |
| random walks (1.5B) | 1.0000 | 0.999 | skipped | 0.790 | 0.959 | decodable and causal | 0.011 | 0.998 | 0.999 | 0.964 |

D3 is skipped on the two 1.5B anchors by Amendment 5 G11. The 1.5B anchors were scored with smaller batches
(memory only, Amendment 6 H5, #193).

