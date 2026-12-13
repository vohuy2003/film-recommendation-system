# eSASRec final (train+val < 2021-08-15, 5 seeds) on test

Config: ladder step E4, epochs 2, blend lambda 1.0.

| model | cohort | NDCG@10 | Recall@10 | MAP@10 | HR@10 | Cov@10 | Nov@10 |
|---|---|---|---|---|---|---|---|
| eSASRec (mean ± sd, 5 seeds) | test3k | 0.10324 ± 0.00141 | 0.1483 | 0.0712 | 0.2683 | 0.0040 | 7.42 |
| eSASRec (mean ± sd, 5 seeds) | test_full | 0.09699 ± 0.00071 | 0.1363 | 0.0652 | 0.2608 | 0.0062 | 7.39 |
| pop7_test3k | | 0.10638 | 0.1515 | 0.0735 | 0.2753 | 0.0020 | 8.00 |
| pop7_test_full | | 0.10480 | 0.1537 | 0.0694 | 0.2829 | 0.0026 | 7.97 |
| mult_vae_trainval_test3k | | 0.10053 | 0.1412 | 0.0675 | 0.2730 | 0.1233 | 8.22 |

Paired bootstrap (per-user NDCG@10, eSASRec seed mean minus baseline):
- vs_mult_vae_trainval_test3k: +0.00271, 95% CI -0.00378..+0.00890
- vs_pop7_test3k: -0.00314, 95% CI -0.00538..-0.00089
- vs_pop7_test_full: -0.00780, 95% CI -0.00834..-0.00727
