"""Step 3: final eSASRec runs on train+validation (all film events < 2021-08-15) and test scoring.

Spec (approved by Teddy, 2026-12-11):
  * config = results/esasrec/ladder/candidate_config.json; fixed epochs = ladder best_epoch
    (no test-based selection); blend lambda as chosen on validation (0 = no blend).
  * seeds 42, 43, 44, 45, 46; catalog = all films with events < 2021-08-15 (11,718).
  * test cohorts, both scored with the same code (ranking_core.rank_items + esasrec.extended_metrics):
      test3k    = the original read_kion test cohort (3,000 users)
      test_full = every user with >= 3 train films (< 08-15) and a test film in the catalog
    labels = "expanded": all films watched >= 2021-08-15 that are in the catalog and not in history.
  * baselines with the same scorer: Pop7 over [2021-08-08, 2021-08-15); Mult-VAE train+val
    (results/mult_vae/kion_trainval_gpu/test_top10.npz) rescored on test3k only (it has no test_full).
  * exports per seed: test3k and test_full top-100 (ids, scores), test3k full score matrix (seen = -inf).

Resumable (per-epoch checkpoints per seed). Graceful stop: create results/esasrec/ladder/STOP (same file
as the ladder) or Ctrl+C once.

    python -B prototype-kion/esasrec_final.py run [--wait-for-ladder]
    python -B prototype-kion/esasrec_final.py check     (builds cohorts, scores baselines; no training)
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import datetime as dt
import json
import subprocess
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import esasrec as E  # noqa: E402

LADDER = Path(os.environ.get("ESASREC_LADDER_DIR", E.RESULTS / "ladder")).resolve()
FINAL = Path(os.environ.get("ESASREC_FINAL_DIR", E.RESULTS / "final")).resolve()
assert LADDER.is_relative_to(E.RESULTS.resolve()) and FINAL.is_relative_to(E.RESULTS.resolve())
STOP = LADDER / "STOP"
SEEDS = (42, 43, 44, 45, 46)
DEBUG_STEPS = os.environ.get("ESASREC_FINAL_DEBUG_STEPS")      # code-path test only
if DEBUG_STEPS:
    SEEDS = (42, 43)
MULT_VAE_TRAINVAL = HERE / "results" / "mult_vae" / "kion_trainval_gpu" / "test_top10.npz"


def log(message: str) -> None:
    line = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S} {message}"
    print(line, flush=True)
    FINAL.mkdir(parents=True, exist_ok=True)
    with (FINAL / "final.log").open("a", encoding="utf-8") as target:
        target.write(line + "\n")


def build_test_cohorts(data, frame: pd.DataFrame) -> dict:
    """test3k (original cohort) and test_full on the < 08-15 TrainData, expanded labels."""
    from lightgcn_data import EvalSplit, TEST_START, read_kion
    from mult_vae import DATA
    from mult_vae_trainval import old_test_labels
    import sequence_data

    train = data.train
    test_frame = frame.loc[frame.last_watch_dt.ge(TEST_START), ["user_id", "item_id", "watched_pct"]]
    # test_full: prepare_split without sampling (>= 3 train films, a test film in the catalog)
    full = sequence_data.full_cohort(train, test_frame)
    # test3k: original read_kion test users; expanded labels = all catalog test films not in history
    old_train, splits, _ = read_kion(DATA)
    users, _ = old_test_labels(old_train, splits["test"])
    rows = np.searchsorted(train.user_ids, users)
    assert np.array_equal(train.user_ids[rows], users), "test3k user missing from train+val"
    in_catalog = test_frame.loc[test_frame.item_id.isin(train.item_ids)]
    by_user = in_catalog.groupby("user_id").item_id.apply(lambda s: set(np.searchsorted(train.item_ids, s.to_numpy())))
    watch = [by_user.get(int(u), set()) for u in users]
    test3k = EvalSplit(rows, watch, [set() for _ in rows], int(sum(map(len, watch))))
    return {"test3k": test3k, "test_full": full}


class Final:
    def __init__(self):
        FINAL.mkdir(parents=True, exist_ok=True)
        candidate_path = LADDER / "candidate_config.json"
        self.candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
        base = E.JobConfig(**self.candidate["config"])
        self.lam = float(self.candidate.get("blend_lambda") or 0.0)
        self.epochs = int(self.candidate["best_epoch"])
        self.config = replace(base, cutoff="final", epochs=self.epochs, patience=None, validate=False,
                              log_cohorts="", select_cohort="val3k")
        self.control = E.StopControl(stop_file=STOP)
        self.device = torch.device(os.environ.get("ESASREC_FINAL_DEVICE", "cuda"))
        if DEBUG_STEPS:
            self.config = replace(self.config, epochs=1, max_steps_per_epoch=int(DEBUG_STEPS))
        self.results_path = FINAL / "results.json"
        self.results = (json.loads(self.results_path.read_text(encoding="utf-8")) if self.results_path.exists()
                        else {"spec": __doc__.split("\n\n")[1], "candidate": self.candidate,
                              "final_config": asdict(self.config), "seeds": {}})

    def save(self):
        self.results["updated"] = dt.datetime.now().isoformat(timespec="seconds")
        E.write_json(self.results_path, self.results)

    def prepare(self):
        import sequence_data
        log("loading < 2021-08-15 data and test cohorts")
        frame = sequence_data.read_films()
        self.prepared = E.Prepared("final", frame, item_features=self.config.item_features,
                                   min_watched_pct=self.config.min_watched_pct)
        data = self.prepared.data
        data.cohorts.update(build_test_cohorts(data, frame))
        self.log_pop = np.log1p(data.pop7.astype(np.float64))
        counts = {name: {"users": len(s.user_rows), "label_positives_before_seen_filter": int(sum(map(len, s.watch)))}
                  for name, s in data.cohorts.items()}
        self.results["data"] = {**data.counts, "cohorts": counts}
        log(f"data: {data.counts['train_events']} events, {data.counts['train_items']} films, cohorts {counts}")

    def transform(self):
        if not self.lam:
            return None
        log_pop = self.log_pop
        lam = self.lam
        from esasrec_ladder import zscore
        return lambda scores, rows: zscore(scores) + lam * log_pop

    def baselines(self):
        if "baselines" in self.results:
            return
        data, train = self.prepared.data, self.prepared.data.train
        out = FINAL / "baselines"
        out.mkdir(exist_ok=True)
        baselines, arrays = {}, {}
        for cohort in ("test3k", "test_full"):
            split = data.cohorts[cohort]
            scores = np.broadcast_to(data.pop7.astype(np.float64), (len(split.user_rows), len(train.item_ids)))
            metrics = E.extended_metrics(train, split, E.rank_rows(train, split.user_rows, scores))
            arrays[f"pop7_{cohort}_ndcg"] = metrics.pop("per_user_ndcg")
            baselines[f"pop7_{cohort}"] = metrics
        with np.load(MULT_VAE_TRAINVAL) as saved:
            split = data.cohorts["test3k"]
            assert np.array_equal(saved["user_ids"], train.user_ids[split.user_rows])
            metrics = E.extended_metrics(train, split, saved["recommendations"])
        arrays["mult_vae_trainval_test3k_ndcg"] = metrics.pop("per_user_ndcg")
        baselines["mult_vae_trainval_test3k"] = metrics
        np.savez(out / "per_user_ndcg.npz", **arrays)
        self.results["baselines"] = baselines
        self.save()
        log("baselines: " + ", ".join(f"{k} NDCG@10 {v['ndcg_at_10']:.5f}" for k, v in baselines.items()))

    def seed(self, seed: int) -> bool:
        key = str(seed)
        if self.results["seeds"].get(key, {}).get("status") == "complete":
            return True
        if self.control.requested or self.control.stop_file_present():
            return False
        config = replace(self.config, seed=seed)
        folder = FINAL / f"seed_{seed}"
        log(f"seed {seed}: train {config.epochs} epochs on < 2021-08-15")
        state = E.run_job(f"final_s{seed}", config, self.prepared, folder, self.control, None, self.device)
        model = state.pop("_model")
        if state["status"] != "complete":
            log(f"seed {seed}: stopped ({state.get('stop_reason')}); rerun to resume")
            return False
        data, train = self.prepared.data, self.prepared.data.train
        transform = self.transform()
        started = time.perf_counter()
        metrics, arrays = {}, {}
        for cohort in ("test3k", "test_full"):
            split = data.cohorts[cohort]
            ids = np.empty((len(split.user_rows), 100), dtype=np.int64)
            vals = np.empty((len(split.user_rows), 100), dtype=np.float32)
            matrix = (np.empty((len(split.user_rows), len(train.item_ids)), dtype=np.float32)
                      if cohort == "test3k" else None)
            for start, rows, scores in model.score_batches(self.prepared, split.user_rows, config.eval_batch_size):
                if transform is not None:
                    scores = transform(scores, rows)
                top = E.rank_rows(train, rows, scores, 100)
                ids[start:start + len(rows)] = top
                vals[start:start + len(rows)] = np.take_along_axis(scores, np.searchsorted(train.item_ids, top), 1)
                if matrix is not None:
                    block = scores.astype(np.float32)
                    for i, row in enumerate(rows):
                        block[i, train.item_rows[train.user_indptr[row]:train.user_indptr[row + 1]]] = -np.inf
                    matrix[start:start + len(rows)] = block
            result = E.extended_metrics(train, split, ids[:, :E.K])
            arrays[f"{cohort}_ndcg"] = result.pop("per_user_ndcg")
            arrays[f"{cohort}_user_ids"] = train.user_ids[split.user_rows]
            metrics[cohort] = result
            meta = json.dumps({"seed": seed, "blend_lambda": self.lam, "epochs": config.epochs})
            np.savez(folder / f"{cohort}_top100.npz", user_ids=train.user_ids[split.user_rows], top100_ids=ids,
                     top100_scores=vals, meta=meta)
            if matrix is not None:
                np.savez(folder / "test3k_scores.npz", user_ids=train.user_ids[split.user_rows],
                         item_ids=train.item_ids, scores=matrix, meta=meta)
        np.savez(folder / "per_user_ndcg.npz", **arrays)
        history = state["history"]
        self.results["seeds"][key] = {
            "status": "complete", "epochs": config.epochs, "test": metrics,
            "train_minutes": round(sum(h["fit_seconds"] for h in history) / 60, 1),
            "score_seconds": round(time.perf_counter() - started, 1)}
        self.save()
        log(f"seed {seed}: test3k NDCG@10 {metrics['test3k']['ndcg_at_10']:.5f} | "
            f"test_full NDCG@10 {metrics['test_full']['ndcg_at_10']:.5f}")
        del model
        torch.cuda.empty_cache()
        return True

    def summarize(self):
        seeds = [self.results["seeds"][str(s)] for s in SEEDS]
        names = ("ndcg_at_10", "recall_at_10_old", "recall_at_10_min_k", "precision_at_10", "map_at_10",
                 "hit_rate_at_10", "coverage_at_10", "novelty_at_10")
        summary = {}
        for cohort in ("test3k", "test_full"):
            summary[cohort] = {n: {"mean": float(np.mean([s["test"][cohort][n] for s in seeds])),
                                   "sd": float(np.std([s["test"][cohort][n] for s in seeds], ddof=1))}
                               for n in names}
        # paired comparisons on the per-user NDCG averaged over seeds
        from benchmark_models import paired_interval
        per_seed = {c: np.mean([np.load(FINAL / f"seed_{s}" / "per_user_ndcg.npz")[f"{c}_ndcg"] for s in SEEDS], axis=0)
                    for c in ("test3k", "test_full")}
        with np.load(FINAL / "baselines" / "per_user_ndcg.npz") as base:
            comparisons = {
                "vs_mult_vae_trainval_test3k": paired_interval(per_seed["test3k"], base["mult_vae_trainval_test3k_ndcg"]),
                "vs_pop7_test3k": paired_interval(per_seed["test3k"], base["pop7_test3k_ndcg"]),
                "vs_pop7_test_full": paired_interval(per_seed["test_full"], base["pop7_test_full_ndcg"]),
            }
        self.results["summary"] = {"seeds": list(SEEDS), "metrics_mean_sd": summary, "paired_ndcg": comparisons,
                                   "note": "Mult-VAE has test3k only; test_full comparison needs a Mult-VAE retrain."}
        self.results["finished"] = dt.datetime.now().isoformat(timespec="seconds")
        self.save()
        b = self.results["baselines"]
        lines = [f"# eSASRec final (train+val < 2021-08-15, {len(SEEDS)} seeds) on test", "",
                 f"Config: ladder step {self.candidate['step']}, epochs {self.epochs}, blend lambda {self.lam}.", "",
                 "| model | cohort | NDCG@10 | Recall@10 | MAP@10 | HR@10 | Cov@10 | Nov@10 |", "|---|---|---|---|---|---|---|---|"]
        for cohort in ("test3k", "test_full"):
            m = summary[cohort]
            lines.append(f"| eSASRec (mean ± sd, {len(SEEDS)} seeds) | {cohort} | {m['ndcg_at_10']['mean']:.5f} ± {m['ndcg_at_10']['sd']:.5f} "
                         f"| {m['recall_at_10_old']['mean']:.4f} | {m['map_at_10']['mean']:.4f} | "
                         f"{m['hit_rate_at_10']['mean']:.4f} | {m['coverage_at_10']['mean']:.4f} | {m['novelty_at_10']['mean']:.2f} |")
        for name, m in b.items():
            lines.append(f"| {name} | | {m['ndcg_at_10']:.5f} | {m['recall_at_10_old']:.4f} | {m['map_at_10']:.4f} | "
                         f"{m['hit_rate_at_10']:.4f} | {m['coverage_at_10']:.4f} | {m['novelty_at_10']:.2f} |")
        lines += ["", "Paired bootstrap (per-user NDCG@10, eSASRec seed mean minus baseline):"]
        lines += [f"- {k}: {v['difference']:+.5f}, 95% CI {v['ci_95'][0]:+.5f}..{v['ci_95'][1]:+.5f}"
                  for k, v in comparisons.items()]
        (FINAL / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        log("final finished: results.json and SUMMARY.md written")

    def run(self):
        self.prepare()
        self.baselines()
        for seed in SEEDS:
            if not self.seed(seed):
                return
        self.summarize()


def ladder_running() -> bool:
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
                          "Where-Object { $_.CommandLine -like '*esasrec_ladder.py*run*' } | Measure-Object | "
                          "Select-Object -ExpandProperty Count"], capture_output=True, text=True)
    return out.stdout.strip() not in ("", "0")


def wait_for_ladder() -> bool:
    decisions = LADDER / "decisions.json"
    while True:
        if decisions.exists() and json.loads(decisions.read_text(encoding="utf-8")).get("finished"):
            return True
        if STOP.exists() or not ladder_running():
            log("ladder not finished and not running (stopped?) - final runs not started")
            return False
        time.sleep(60)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("run", "check"))
    parser.add_argument("--wait-for-ladder", action="store_true")
    args = parser.parse_args()
    E.quiet_lightning()
    E.set_determinism(42)
    if args.stage == "run" and args.wait_for_ladder:
        log("waiting for the ladder to finish")
        if not wait_for_ladder():
            return
    final = Final()
    if args.stage == "check":
        final.prepare()
        final.baselines()
        print(json.dumps({"data": final.results["data"], "baselines": {k: {m: v[m] for m in ("users", "ndcg_at_10")}
                                                                       for k, v in final.results["baselines"].items()}},
                         indent=2, default=str))
        return
    final.run()


if __name__ == "__main__":
    main()
