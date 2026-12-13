# eSASRec final (train+val < 2021-08-15, 5 seeds) on test

Config: ladder step E3c, epochs 6, blend lambda 0.1.

| model | cohort | NDCG@10 | Recall@10 | MAP@10 | HR@10 | Cov@10 | Nov@10 |
|---|---|---|---|---|---|---|---|
| eSASRec (mean ± sd, 5 seeds) | test3k | 0.12535 ± 0.00162 | 0.1765 | 0.0850 | 0.3363 | 0.0792 | 8.45 |
| eSASRec (mean ± sd, 5 seeds) | test_full | 0.12258 ± 0.00112 | 0.1727 | 0.0813 | 0.3309 | 0.1643 | 8.37 |
| pop7_test3k | | 0.10638 | 0.1515 | 0.0735 | 0.2753 | 0.0020 | 8.00 |
| pop7_test_full | | 0.10480 | 0.1537 | 0.0694 | 0.2829 | 0.0026 | 7.97 |
| mult_vae_trainval_test3k | | 0.10053 | 0.1412 | 0.0675 | 0.2730 | 0.1233 | 8.22 |

Paired bootstrap (per-user NDCG@10, eSASRec seed mean minus baseline):
- vs_mult_vae_trainval_test3k: +0.02482, 95% CI +0.01861..+0.03092
- vs_pop7_test3k: +0.01897, 95% CI +0.01385..+0.02426
- vs_pop7_test_full: +0.01778, 95% CI +0.01666..+0.01887
