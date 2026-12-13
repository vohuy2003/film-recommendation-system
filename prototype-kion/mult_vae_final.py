"""Mult-VAE final stage: retrain on train+val, score test ONCE, compare tuned vs old config.

Stages
  test      read results/mult_vae_tuning/final_config.json (frozen + hashed), retrain on train+val (< 2021-08-15) for the
            frozen epoch count, seeds 42..46, no per-epoch test scoring, then score test3k and test_full once
            (expanded = main label, plus "same"). Output: results/mult_vae/kion_tuned_trainval_seed_<seed>/
  baseline  retrain the OLD config (8 epochs, as mult_vae_trainval.py) for seeds 43..46 into
            results/mult_vae/kion_trainval_seed_<seed>/, and re-score the existing seed-42 checkpoint
            (results/mult_vae/kion_trainval_gpu/final.pt, read only) into kion_trainval_seed_42_rescored/
  compare   5-seed mean +- std, Wilcoxon signed-rank and paired bootstrap 95% CI (tuned vs old) on per-user NDCG@10
            -> results/mult_vae_tuning/comparison.json and prototype-kion/GHI_CHU_DO_MULT_VAE.md

Every stage refuses to overwrite: a seed folder that already holds test_metrics.json aborts the run. If a run dies
mid-training, delete that (partial) seed folder and start again. `--toy` uses synthetic data (smoke test).

    python -B mult_vae_final.py test --device cuda
    python -B mult_vae_final.py baseline --device cuda
    python -B mult_vae_final.py compare
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

import mult_vae_eval as ev
from lightgcn_data import K
from mult_vae import (DATA, RESULTS, MultVAE, beta_at, dense_batch, environment, file_hash, fit_batch, load_weights,
                      memory, toy_data, toy_split, write_json)
from mult_vae_tune import EVAL_BATCH, OLD_PARAMS, TUNING, free_ram_mib, make_config, readme_scores

HERE = Path(__file__).resolve().parent
SEEDS_TUNED = (42, 43, 44, 45, 46)
SEEDS_BASELINE_NEW = (43, 44, 45, 46)
BASELINE_EPOCHS = 8
OLD_RUN = RESULTS / "kion_trainval_gpu"
TEST_LOG = "test_log.json"
COHORTS = ("test3k", "test_full")
LABELS = (("expanded", "main"), ("same", "same"))
PER_USER = ("ndcg", "recall", "recall_old", "precision", "map", "hit_rate")


# ----------------------------------------------------------------------------- helpers
def append_log(log_dir: Path, entry: dict):
    path = log_dir / TEST_LOG
    entries = json.loads(path.read_text(encoding="utf-8"))["entries"] if path.exists() else []
    entries.append({"time": dt.datetime.now().isoformat(timespec="seconds"), **entry})
    write_json(path, {"note": "every time the test window is opened, in order", "entries": entries})


def load_final(args) -> dict:
    path = args.tuning / "final_config.json"
    if not path.exists():
        raise FileNotFoundError("final_config.json is missing: finish confirm and freeze before opening test.")
    final = json.loads(path.read_text(encoding="utf-8"))
    log = json.loads((args.tuning / "freeze_log.json").read_text(encoding="utf-8"))
    if file_hash(path) != log["final_config_file_sha256"]:
        raise ValueError("final_config.json differs from the hash recorded when it was frozen.")
    body = {k: v for k, v in final.items() if k != "config_sha256"}
    if hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest() != final["config_sha256"]:
        raise ValueError("final_config.json content hash mismatch.")
    return final


def toy_test_context():
    train = toy_data(300, 200, 6)
    full = ev.make_cohort("test_full", train, toy_split(train, np.arange(300), 1))
    full.labels["same"] = full.labels["main"].restrict(np.arange(len(train.item_ids)) % 5 != 0)
    t3k = ev.subset(full, ev.sample_user_ids(full.user_ids, 100), "test3k")
    return train, {"test_full": full, "test3k": t3k}


def run_name_tuned(seed):
    return RESULTS / f"kion_tuned_trainval_seed_{seed}"


def run_name_baseline(seed):
    return RESULTS / f"kion_trainval_seed_{seed}"


def fit_fixed(train, params, seed, epochs, device, folder: Path, ctl_stop):
    """Plain fixed-epoch training (same RNG recipe as mult_vae_trainval.py); never looks at test data."""
    config = make_config(params, seed, len(train.user_ids), max_epochs=epochs)
    torch.manual_seed(seed)
    generator = np.random.default_rng(seed)
    model = MultVAE(len(train.item_ids), config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=params["weight_decay"],
                                 foreach=False)
    update, history = 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        started = time.perf_counter()
        order = generator.permutation(len(train.user_ids))
        totals = torch.zeros(3, device=device)
        for offset in range(0, len(order), config.batch_size):
            users = order[offset:offset + config.batch_size]
            beta = beta_at(update, config.beta_cap, config.warmup_steps)
            totals += fit_batch(model, optimizer, dense_batch(train, users, device), beta) * len(users)
            update += 1
        losses = (totals / len(order)).cpu().tolist()
        if not np.isfinite(losses).all():
            raise FloatingPointError(f"non-finite loss, epoch {epoch}")
        history.append({"epoch": epoch, "optimizer_steps": update, "beta": beta, "loss": losses[0],
                        "reconstruction": losses[1], "kl": losses[2], "fit_seconds": time.perf_counter() - started})
        print(f"  seed {seed} epoch {epoch}/{epochs} loss {losses[0]:.3f} fit {history[-1]['fit_seconds']:.1f}s "
              f"free RAM {free_ram_mib():.0f} MiB", flush=True)
        if free_ram_mib() < ctl_stop:
            raise MemoryError(f"available RAM below {ctl_stop:.0f} MiB; delete {folder} and re-run when memory is free.")
    return config, model, history


def score_and_export(train, cohorts, model, device, folder: Path, final_sha: str | None, tag: str):
    """Score test3k and test_full once with `model`; per-user arrays, metrics.json, npz exports."""
    metrics, per_user_arrays, hashes = {}, {}, {}
    scored = {}
    for name in COHORTS:
        cohort = cohorts[name]
        started = time.perf_counter()
        sink = None
        temp = folder / f"_scores_{name}.npy"
        if name == "test3k":
            sink = ev.scores_memmap(temp, len(cohort.user_rows), len(train.item_ids))
        rows, values, sink, ties = ev.score_cohort([model], train, cohort.user_rows, device, EVAL_BATCH, scores_sink=sink)
        scored[name] = (rows, values)
        metrics[name] = {"scoring_seconds": time.perf_counter() - started, "tie_fallbacks": ties}
        for label_name, key in LABELS:
            per_user = ev.user_metrics(rows, cohort.labels[key], len(train.item_ids))
            metrics[name][label_name] = ev.aggregate(per_user, rows, train.item_counts)
            for metric in PER_USER:
                per_user_arrays[f"{name}__{label_name}__{metric}"] = per_user[metric].astype(np.float32)
        hashes[f"{name}.npz"] = ev.export_npz(folder / f"{name}_top100{'_scores' if sink is not None else ''}.npz", train,
                                              cohort.user_rows, rows, values, sink)
        if sink is not None:
            del sink
            temp.unlink()
    np.savez(folder / "per_user_metrics.npz", test3k_user_ids=cohorts["test3k"].user_ids,
             test_full_user_ids=cohorts["test_full"].user_ids, **per_user_arrays)
    hashes["per_user_metrics.npz"] = file_hash(folder / "per_user_metrics.npz")
    return metrics, hashes


def run_one(args, train, cohorts, params, seed, epochs, folder: Path, kind: str, final: dict | None, device,
            checkpoint: Path | None = None):
    if (folder / "test_metrics.json").exists():
        raise FileExistsError(f"{folder} already holds test results; refusing to overwrite.")
    folder.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    if checkpoint is None:
        config, model, history = fit_fixed(train, params, seed, epochs, device, folder, args.min_free_mib)
        weights = folder / "final.pt"
        torch.save(model.state_dict(), weights)
    else:                                     # existing checkpoint, read only
        config = make_config(params, seed, len(train.user_ids), max_epochs=epochs)
        model = load_weights(checkpoint, len(train.item_ids), config, device)
        weights, history = checkpoint, []
    train_seconds = time.perf_counter() - started
    append_log(args.tuning, {"stage": kind, "seed": seed, "action": "test opened", "folder": str(folder.name)})
    metrics, hashes = score_and_export(train, cohorts, model, device, folder, None, kind)
    readme_scores(folder / "README_scores.json",
                  {"phase": "test", "kind": kind, "seed": seed, "params": params, "epochs": epochs,
                   "final_config_sha256": final["config_sha256"] if final else None,
                   "files": {"test3k_top100_scores.npz": "user_ids,item_ids,top100_ids,top100_scores,scores (full, seen=-inf)",
                             "test_full_top100.npz": "user_ids,item_ids,top100_ids,top100_scores",
                             "per_user_metrics.npz": "<cohort>__<label>__<metric> arrays (NaN = no labels)"},
                  "test_full_users": len(cohorts["test_full"].user_ids), "test3k_users": len(cohorts["test3k"].user_ids)})
    report = {"kind": kind, "seed": seed, "params": params, "epochs": epochs, "config": asdict(config),
              "final_config_sha256": final["config_sha256"] if final else None,
              "checkpoint_sha256": file_hash(weights), "files_sha256": hashes,
              "test_full_sha256": ev.cohort_sha(train, cohorts["test_full"].user_rows),
              "test3k_sha256": ev.cohort_sha(train, cohorts["test3k"].user_rows),
              "catalog_sha256": hashlib.sha256(train.item_ids.astype("<i8").tobytes()).hexdigest(),
              "history": history, "train_seconds": train_seconds, "metrics": metrics, "memory": memory(device),
              "environment": environment(device)}
    write_json(folder / "test_metrics.json", report)
    e = metrics["test_full"]["expanded"]
    print(f"{folder.name}: test_full expanded NDCG@10 {e['ndcg_at_10']:.5f} Recall@10 {e['recall_at_10']:.5f} | "
          f"test3k expanded NDCG@10 {metrics['test3k']['expanded']['ndcg_at_10']:.5f}", flush=True)


def load_test(args, device):
    if args.toy:
        return toy_test_context()
    train, cohorts = ev.build_test_context()
    print(f"Test context ready: train+val users {len(train.user_ids)}, items {len(train.item_ids)}, "
          f"test_full {len(cohorts['test_full'].user_ids)}, test3k {len(cohorts['test3k'].user_ids)}", flush=True)
    return train, cohorts


# ----------------------------------------------------------------------------- stages
def stage_test(args, device):
    final = load_final(args)
    seeds = [s for s in SEEDS_TUNED if args.only_seed is None or s == args.only_seed]
    existing = [s for s in seeds if run_name_tuned(s).exists()]
    if existing:
        raise FileExistsError(f"Output folders exist already: {[run_name_tuned(s).name for s in existing]}")
    train, cohorts = load_test(args, device)
    for seed in seeds:
        if free_ram_mib() < args.min_free_mib:
            print(f"LOW MEMORY ({free_ram_mib():.0f} MiB): stopping before seed {seed}; re-run with --only-seed {seed}.",
                  flush=True)
            return
        print(f"=== tuned config, seed {seed}, {final['final_epochs']} epochs", flush=True)
        run_one(args, train, cohorts, final["params"], seed, final["final_epochs"], run_name_tuned(seed), "tuned", final,
                device)


def stage_baseline(args, device):
    train, cohorts = load_test(args, device)
    jobs = []
    if not args.toy:
        meta = json.loads((OLD_RUN / "test_metrics.json").read_text(encoding="utf-8"))
        if file_hash(OLD_RUN / "final.pt") != meta["checkpoint_sha256"]:
            raise ValueError("kion_trainval_gpu/final.pt does not match its recorded hash.")
    jobs.append((42, run_name_baseline(42).with_name("kion_trainval_seed_42_rescored"), OLD_RUN / "final.pt"))
    for seed in SEEDS_BASELINE_NEW:
        jobs.append((seed, run_name_baseline(seed), None))
    if args.toy:
        jobs[0] = (42, jobs[0][1], None)
    for seed, folder, checkpoint in jobs:
        if args.only_seed is not None and seed != args.only_seed:
            continue
        if free_ram_mib() < args.min_free_mib:
            print(f"LOW MEMORY: stopping before seed {seed}; re-run (finished seeds raise 'exists' -> use --only-seed).",
                  flush=True)
            return
        if folder.exists():
            print(f"skip {folder.name}: exists", flush=True)
            continue
        print(f"=== old config, seed {seed}" + (" (rescoring existing final.pt)" if checkpoint else ""), flush=True)
        run_one(args, train, cohorts, OLD_PARAMS, seed, BASELINE_EPOCHS, folder, "baseline", None, device, checkpoint)


def wilcoxon_signed_rank(diff: np.ndarray) -> dict:
    """Two-sided Wilcoxon signed-rank test (zero differences dropped), normal approximation with tie correction."""
    import math

    d = diff[diff != 0]
    n = len(d)
    magnitudes = np.abs(d)
    _, inverse, counts = np.unique(magnitudes, return_inverse=True, return_counts=True)
    upper = np.cumsum(counts)
    ranks = ((upper - counts + 1 + upper) / 2.0)[inverse]
    w_plus, w_minus = float(ranks[d > 0].sum()), float(ranks[d < 0].sum())
    mean = n * (n + 1) / 4.0
    var = n * (n + 1) * (2 * n + 1) / 24.0 - (counts ** 3 - counts).sum() / 48.0
    z = (w_plus - mean) / math.sqrt(var)
    return {"statistic": min(w_plus, w_minus), "z": z, "p": math.erfc(abs(z) / math.sqrt(2.0)), "n": int(n)}


def _load_runs(folders):
    out = []
    for folder in folders:
        report = json.loads((folder / "test_metrics.json").read_text(encoding="utf-8"))
        with np.load(folder / "per_user_metrics.npz") as arrays:
            out.append((report, {k: arrays[k] for k in arrays.files}))
    return out


def stage_compare(args):
    from benchmark_models import paired_interval

    tuned_dirs = [run_name_tuned(s) for s in SEEDS_TUNED]
    base_dirs = [RESULTS / "kion_trainval_seed_42_rescored"] + [run_name_baseline(s) for s in SEEDS_BASELINE_NEW]
    if args.toy:
        tuned_dirs, base_dirs = [d for d in tuned_dirs if d.exists()], [d for d in base_dirs if d.exists()]
    tuned, base = _load_runs(tuned_dirs), _load_runs(base_dirs)
    result = {"tuned_folders": [d.name for d in tuned_dirs], "baseline_folders": [d.name for d in base_dirs],
              "tuned_params": tuned[0][0]["params"], "tuned_epochs": tuned[0][0]["epochs"],
              "baseline_params": OLD_PARAMS, "baseline_epochs": BASELINE_EPOCHS, "cohorts": {}}
    for cohort in COHORTS:
        for label, _ in LABELS:
            block = {}
            for name, runs in (("tuned", tuned), ("baseline", base)):
                table = {}
                for metric in [*(f"{m}_at_10" for m in PER_USER), "coverage_at_10", "novelty_at_10"]:
                    values = [r[0]["metrics"][cohort][label][metric] for r in runs]
                    table[metric] = {"mean": statistics.mean(values),
                                     "std": statistics.stdev(values) if len(values) > 1 else 0.0, "by_seed": values}
                block[name] = table
            mean_ndcg = {name: np.nanmean([r[1][f"{cohort}__{label}__ndcg"].astype(np.float64) for r in runs], axis=0)
                         for name, runs in (("tuned", tuned), ("baseline", base))}
            valid = np.isfinite(mean_ndcg["tuned"]) & np.isfinite(mean_ndcg["baseline"])
            diff = mean_ndcg["tuned"][valid] - mean_ndcg["baseline"][valid]
            test = wilcoxon_signed_rank(diff) if np.any(diff != 0) else None
            block["paired_per_user_ndcg_seed_averaged"] = {
                "users": int(valid.sum()), **paired_interval(mean_ndcg["tuned"][valid], mean_ndcg["baseline"][valid]),
                "wilcoxon_statistic_min_rank_sum": test["statistic"] if test else None,
                "wilcoxon_z": test["z"] if test else None,
                "wilcoxon_p_two_sided": test["p"] if test else None,
                "wilcoxon_method": "signed-rank, zeros dropped, average ranks for ties, tie-corrected normal approximation",
                "bootstrap": "50x200 resamples of users (benchmark_models.paired_interval, seed 42)"}
            result["cohorts"][f"{cohort}/{label}"] = block
    write_json(args.tuning / "comparison.json", result)
    lines = ["# Mult-VAE: cấu hình đã tinh chỉnh so với cấu hình cũ (test, train+val)", "",
             f"Tuned: `{json.dumps(result['tuned_params'])}`, {result['tuned_epochs']} epoch; "
             f"Cũ: `{json.dumps(OLD_PARAMS)}`, {BASELINE_EPOCHS} epoch. Seed 42-46 (cũ: seed 42 chấm lại từ final.pt có sẵn).", ""]
    for key, block in result["cohorts"].items():
        paired = block["paired_per_user_ndcg_seed_averaged"]
        lines += [f"## {key} ({paired['users']:,} users)", "", "| Metric | Tuned (mean ± std) | Cũ (mean ± std) |",
                  "|---|---|---|"]
        for metric, row in block["tuned"].items():
            b = block["baseline"][metric]
            lines.append(f"| {metric} | {row['mean']:.5f} ± {row['std']:.5f} | {b['mean']:.5f} ± {b['std']:.5f} |")
        lines += ["", f"Chênh NDCG@10 theo user (trung bình 5 seed): {paired['difference']:+.5f}, "
                      f"CI 95% bootstrap [{paired['ci_95'][0]:+.5f}, {paired['ci_95'][1]:+.5f}], "
                      f"Wilcoxon p = {paired['wilcoxon_p_two_sided']}", ""]
    note = HERE / "GHI_CHU_DO_MULT_VAE.md"
    if note.exists() and not args.toy:
        raise FileExistsError(f"{note} exists; not overwriting.")
    (args.tuning / "GHI_CHU_DO_MULT_VAE.md" if args.toy else note).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("test", "baseline", "compare"))
    parser.add_argument("--tuning", type=Path, default=TUNING, help="folder holding final_config.json")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--only-seed", type=int)
    parser.add_argument("--min-free-mib", type=float, default=250.0)
    parser.add_argument("--toy", action="store_true")
    args = parser.parse_args()
    args.tuning = args.tuning.resolve()
    if not args.tuning.is_relative_to(HERE / "results"):
        parser.error("--tuning must be inside prototype-kion/results")
    return args


def main():
    args = parse_args()
    if args.toy:                                    # toy runs write nowhere near the real result folders
        global RESULTS
        RESULTS = args.tuning / "toy_results"
        RESULTS.mkdir(parents=True, exist_ok=True)
    if args.stage == "compare":
        stage_compare(args)
        return
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; use --device cpu.")
    torch.use_deterministic_algorithms(True)
    {"test": stage_test, "baseline": stage_baseline}[args.stage](args, device)


if __name__ == "__main__":
    main()
