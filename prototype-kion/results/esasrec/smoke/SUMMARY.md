# eSASRec step 1: setup + smoke (2026-12-10)

Environment: `.venv-rectools` (Python 3.13.16, torch 2.11.0+cu128, rectools 0.19.0, pytorch-lightning 2.5.2,
numpy 2.5.5, pandas 2.3.3; `prototype-kion/requirements-rectools.txt`). GPU: RTX 3050 Ti Laptop, 4 GB.
`.venv-cuda` is untouched. Its `mult_vae_trainval.py check` still reproduces Mult-VAE test exactly
(recall@10 0.128735, NDCG@10 0.090745).

## Data (`sequence_data.py`, films only)
| cut | events | users | films (= Mult-VAE catalog) |
|---|---|---|---|
| < 2021-08-05 (selection) | 3,341,444 | 645,560 | 11,531 |
| < 2021-08-15 (final) | 3,762,316 | 705,827 | 11,718 |

- The train (user, film) pairs are identical to Mult-VAE's.
- The val3k cohort (3,000 users, 10,431 positives) is identical to `read_kion`.
- The val_full cohort has 66,747 users and 220,684 positives.
- pop7 covers [07-29, 08-05): 285,910 events over 5,815 films.
- Sequence order is a stable sort by (date, original csv row), plus k-second offsets. The maximum offset is 1,024 s, and every event stays on its own day.

## Smoke results (selection cut, val = [08-05, 08-15))
| run | steps | s/epoch | ms/step | peak VRAM reserved | val3k NDCG@10 | val_full NDCG@10 |
|---|---|---|---|---|---|---|
| eSASRec, sampled softmax 256 neg, 1 full epoch | 3,139 | **451** | 144 | 1,524 MiB | **0.1265** (R 0.1769) | **0.1203** (R 0.1669) |
| full softmax (300 steps) | 300 | (~435 est.) | 139 | 1,990 MiB | – | – |
| stock RecTools similarity (200-step probe) | 200 | (~2,200 est.) | 700 | 5,452 MiB (spills) | 0.08632 | – |
| matmul_gather similarity (same probe) | 200 | – | 103 | 1,524 MiB | 0.08632 (identical) | – |

Scoring times: val3k takes 1.4 s and val_full takes 28 s (66,747 users).

References from the same scorer:

- Mult-VAE (best, epoch 8): val3k NDCG@10 0.10631. This rescores exactly from its saved top-10.
- Pop-7-days: val3k 0.1116, val_full 0.1072.

## What works
- `check`: imports, CUDA, and the sampled_softmax / gBCE / softmax losses all train with `use_deterministic_algorithms(True)`.
- Per-epoch checkpoints: weights, optimizer and RNG state. A run stopped after epoch 1 and resumed gives final weights bitwise identical to the uninterrupted 3-epoch run, and the same val NDCG at every epoch.
- Interrupt and stop paths, using Ctrl+Break, which goes through the same handler as Ctrl+C (`signal_test.json`):
  - One interrupt: the current epoch finishes, the run saves and exits with code 0. Running again resumes from epoch 1 and completes.
  - Two interrupts: the process exits immediately with code 130.
  - `--stop-at`: the run stopped at an epoch boundary 12 s before the deadline.
- Leakage audit is clean (`leakage_audit.json`):
  - All 905,340 scoring inputs for val_full were checked against the full log, and the latest is 2021-08-04.
  - Labels and seen films overlap 0.
  - The preparator and dataset max datetime is 2021-08-04 00:10:42.
  - Rescoring the saved 1-epoch checkpoint on CPU reproduces 0.12650.

## Deviations / problems
1. **Similarity module.** RecTools gathers `item_embs[candidates]`, which is [128, 50, 257, 256] floats, about 1.7 GB plus its gradient. On a 4 GB card this spills to shared memory and runs at 700 ms/step. `matmul_gather` computes the same logits as `gather(session @ items.T)`:
   - In float64, values and gradients equal the stock module (checked in `check`).
   - On the probe, the loss and NDCG were identical.
   - This is the default; `--similarity rectools` restores the stock module.
2. **Catalog.** RecTools builds the item map only from the training window (users with 2 or more films, last 51 events). That left 489 films without an embedding. A preparator subclass appends them, so all 11,531 are scored. These films are trained only as negatives.
3. **Training loop.** The optimisation loop is ours, not Lightning's. The network, preparator, sampler, init and loss are all RecTools'.
4. **Speed.** ms/step drifted from 103 (cold) to 144 (sustained), probably laptop thermal throttling. Plan on 144.
5. **`status`.** It cannot tell a hard-killed run from a running one (`ctrlc_double` shows "running").

## Overnight estimate
- Selection cut: about 7.6 min per epoch including val3k. Add 0.5 min if val_full is scored every epoch. That is about 7.5 epochs/hour.
- Final cut (< 08-15): about 9 % more users, so roughly 8.3 min per epoch.
- Full softmax costs about the same per step as sampled softmax here, using 2.0 GB.
