# eSASRec validation ladder (selection cut < 2021-08-05)

Selection: val_full (66,747 users) NDCG@10. Keep rule: gain >= 0.001 and paired bootstrap 95% CI > 0.

| step | change | val_full NDCG@10 | Recall@10 | MAP@10 | HR@10 | Cov@10 | Nov@10 | val3k NDCG@10 | best epoch | minutes | decision |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E0 | Popular-7-days [2021-07-29, 2021-08-05), exclude seen, tie_break item_counts | 0.10723 | 0.1468 | 0.0735 | 0.2749 | 0.0024 | 7.32 | 0.11162 | - | 0 | baseline |
| E2 | eSASRec base: LiGR, sampled softmax 256, d256, 2x2, len 50 | 0.12492 | 0.1732 | 0.0831 | 0.3356 | 0.1822 | 8.67 | 0.12882 | 4 | 147.8 | KEPT |
| E3a | loss = full softmax | 0.12520 | 0.1723 | 0.0837 | 0.3356 | 0.2292 | 8.83 | 0.12945 | 9 | 390.9 | dropped (+0.0003, CI -0.0006..+0.0011) |
| E3b | loss = gBCE t=0.75, 256 neg | 0.12558 | 0.1732 | 0.0839 | 0.3362 | 0.2114 | 8.69 | 0.13154 | 7 | 105.8 | dropped (+0.0007, CI -0.0002..+0.0015) |
| E3c | sampled softmax, 1024 negatives | 0.12606 | 0.1740 | 0.0841 | 0.3384 | 0.2007 | 8.65 | 0.13011 | 6 | 139.2 | KEPT (+0.0011, CI +0.0003..+0.0020) |
| E4 | + CatFeaturesItemNet (static metadata) | 0.12496 | 0.1731 | 0.0832 | 0.3373 | 0.2066 | 8.62 | 0.12645 | 5 | 134.8 | dropped (-0.0011, CI -0.0019..-0.0003) |
| E6 | session_max_len 100 | 0.12568 | 0.1734 | 0.0837 | 0.3379 | 0.1890 | 8.52 | 0.13025 | 4 | 209.7 | dropped (-0.0004, CI -0.0012..+0.0004) |
| E7 | score = per-user z-score of model scores (over the catalog) + lambda * log(1 + pop7); lambda chosen on half A of val_full (seed 42), reported on half B and full val_full | 0.12945 | 0.1799 | 0.0863 | 0.3463 | 0.1500 | 8.19 | 0.13332 | - | 2.4 | lambda=0.1: KEPT |
| E9 | inputs without watched_pct < 15 events (labels unchanged) | 0.12007 | 0.1650 | 0.0800 | 0.3239 | 0.2192 | 8.64 | 0.11961 | 8 | 135.9 | dropped (-0.0060, CI -0.0070..-0.0050) |
| E1 | ablation: vanilla SASRec layers, sampled softmax 256, IDs only | 0.10033 | 0.1445 | 0.0647 | 0.2872 | 0.0214 | 7.49 | 0.10163 | 1 | 45.5 | dropped (-0.0257, CI -0.0270..-0.0245) |

Chosen (not locked): step E3c, blend lambda 0.1, best epoch 6. Config in candidate_config.json; exports in exports/.
