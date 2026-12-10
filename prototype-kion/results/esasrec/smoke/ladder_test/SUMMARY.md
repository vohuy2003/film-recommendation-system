# eSASRec validation ladder (selection cut < 2021-08-05)

Selection: val_full (66,747 users) NDCG@10. Keep rule: gain >= 0.001 and paired bootstrap 95% CI > 0.

| step | change | val_full NDCG@10 | Recall@10 | MAP@10 | HR@10 | Cov@10 | Nov@10 | val3k NDCG@10 | best epoch | minutes | decision |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E0 | Popular-7-days [2021-07-29, 2021-08-05), exclude seen, tie_break item_counts | 0.10723 | 0.1468 | 0.0735 | 0.2749 | 0.0024 | 7.32 | 0.11162 | - | 0 | baseline |
| E2 | eSASRec base: LiGR, sampled softmax 256, d256, 2x2, len 50 | 0.07391 | 0.0955 | 0.0514 | 0.1935 | 0.0031 | 6.75 | 0.07373 | 1 | 0.9 | KEPT |
| E3a | loss = full softmax | 0.07799 | 0.0964 | 0.0559 | 0.1941 | 0.0030 | 6.86 | 0.07801 | 1 | 1.0 | KEPT (+0.0041, CI +0.0035..+0.0046) |
| E3b | loss = gBCE t=0.75, 256 neg | 0.04291 | 0.0604 | 0.0271 | 0.1355 | 0.0023 | 7.51 | 0.04447 | 1 | 0.9 | dropped (-0.0351, CI -0.0365..-0.0337) |
| E3c | sampled softmax, 1024 negatives | 0.07788 | 0.0963 | 0.0559 | 0.1932 | 0.0029 | 6.83 | 0.07800 | 1 | 1.0 | dropped (-0.0001, CI -0.0003..+0.0001) |
| E4 | + CatFeaturesItemNet (static metadata) | 0.09069 | 0.1229 | 0.0601 | 0.2517 | 0.0473 | 7.49 | 0.09221 | 2 | 1.0 | KEPT (+0.0127, CI +0.0117..+0.0137) |
| E6 | session_max_len 100 | 0.08899 | 0.1196 | 0.0592 | 0.2492 | 0.0569 | 7.44 | 0.08879 | 2 | 1.5 | dropped (-0.0017, CI -0.0024..-0.0010) |
| E7 | score = per-user z-score of model scores (over the catalog) + lambda * log(1 + pop7); lambda chosen on half A of val_full (seed 42), reported on half B and full val_full | 0.10927 | 0.1532 | 0.0733 | 0.2922 | 0.0083 | 7.34 | 0.11314 | - | 2.5 | lambda=1.0: KEPT |
| E9 | inputs without watched_pct < 15 events (labels unchanged) | 0.08675 | 0.1131 | 0.0591 | 0.2347 | 0.0569 | 7.54 | 0.08900 | 2 | 1.0 | dropped (-0.0039, CI -0.0048..-0.0031) |
| E1 | ablation: vanilla SASRec layers, sampled softmax 256, IDs only | 0.07825 | 0.0945 | 0.0567 | 0.1906 | 0.0028 | 6.61 | 0.07902 | 1 | 0.9 | dropped (-0.0124, CI -0.0133..-0.0115) |

Chosen (not locked): step E4, blend lambda 1.0, best epoch 2. Config in candidate_config.json; exports in exports/.
