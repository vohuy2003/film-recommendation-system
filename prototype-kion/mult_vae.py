"""Train, select, and score Mult-VAE on the existing Kion film protocol."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import io
import json
import os
import platform
import sys
import time
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from lightgcn_data import K, EvalSplit, TrainData, read_kion
from ranking_core import rank_items


HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "kion-learning" / "data_en.zip"
RESULTS = HERE / "results" / "mult_vae"
REFERENCE = HERE / "results" / "evaluation_comparison.json"
DISCOUNTS = 1.0 / np.log2(np.arange(2, K + 2))
IDEALS = np.r_[0.0, np.cumsum(DISCOUNTS)]
GROUPS = ("3+", "3-5", "6-10", "11+")


@dataclass(frozen=True)
class Config:
    hidden: int
    latent: int
    dropout: float
    batch_size: int
    eval_batch_size: int
    learning_rate: float
    beta_cap: float
    warmup_steps: int
    max_epochs: int
    patience: int
    seed: int


class MultVAE(nn.Module):
    def __init__(self, items: int, config: Config):
        super().__init__()
        self.dropout = nn.Dropout(config.dropout)
        self.encoder = nn.Sequential(nn.Linear(items, config.hidden), nn.Tanh(),
                                     nn.Linear(config.hidden, 2 * config.latent))
        self.decoder = nn.Sequential(nn.Linear(config.latent, config.hidden), nn.Tanh(),
                                     nn.Linear(config.hidden, items))
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.trunc_normal_(layer.bias, std=0.001, a=-0.002, b=0.002)

    def forward(self, history: torch.Tensor):
        encoder_input = self.dropout(F.normalize(history, p=2, dim=1))
        mean, logvar = self.encoder(encoder_input).chunk(2, dim=1)
        latent = mean
        if self.training:
            latent = mean + torch.randn_like(mean) * torch.exp(0.5 * logvar)
        return self.decoder(latent), mean, logvar


def beta_at(step: int, cap: float, warmup_steps: int) -> float:
    return cap if not warmup_steps else cap * min(1.0, step / warmup_steps)


def loss_terms(logits, mean, logvar, target):
    reconstruction = -(F.log_softmax(logits, dim=1) * target).sum(dim=1).mean()
    kl = (0.5 * (logvar.exp() + mean.square() - 1 - logvar)).sum(dim=1).mean()
    return reconstruction, kl


def seen_rows(train: TrainData, user: int) -> np.ndarray:
    return train.item_rows[train.user_indptr[user]:train.user_indptr[user + 1]]


def dense_batch(train: TrainData, users: np.ndarray, device: torch.device) -> torch.Tensor:
    batch = np.zeros((len(users), len(train.item_ids)), dtype=np.float32)
    for index, user in enumerate(users):
        batch[index, seen_rows(train, user)] = 1.0
    return torch.from_numpy(batch).to(device)


def fit_batch(model, optimizer, target, beta):
    optimizer.zero_grad(set_to_none=True)
    reconstruction, kl = loss_terms(*model(target), target)
    loss = reconstruction + beta * kl
    loss.backward()
    optimizer.step()
    return torch.stack((loss.detach(), reconstruction.detach(), kl.detach()))


@torch.inference_mode()
def top10(model, train: TrainData, split: EvalSplit, batch_size: int, device: torch.device):
    model.eval()
    recommendations = np.empty((len(split.user_rows), K), dtype=np.int64)
    for start in range(0, len(split.user_rows), batch_size):
        users = split.user_rows[start:start + batch_size]
        logits = model(dense_batch(train, users, device))[0].cpu().numpy()
        if not np.isfinite(logits).all():
            raise RuntimeError("Non-finite recommendation logits.")
        for index, (user, scores) in enumerate(zip(users, logits)):
            ranked = rank_items(train.item_ids, scores, exclude=train.item_ids[seen_rows(train, user)],
                                limit=K, tie_break=train.item_counts)
            if len(ranked) != K:
                raise ValueError(f"User {train.user_ids[user]} has fewer than {K} eligible films.")
            recommendations[start + index] = ranked
    return recommendations


def watch_metrics(train: TrainData, split: EvalSplit, recommendations: np.ndarray) -> dict:
    head_rows = np.lexsort((train.item_ids, -train.item_counts))[:100]
    head_ids = set(train.item_ids[head_rows].tolist())
    totals = {group: np.zeros(5, dtype=np.float64) for group in GROUPS}
    for user, truth, ranked in zip(split.user_rows, split.watch, recommendations, strict=True):
        positives = truth.difference(seen_rows(train, user).tolist())
        if not positives:
            continue
        positive_ids = set(train.item_ids[list(positives)].tolist())
        hits = np.isin(ranked, tuple(positive_ids))
        tail_hits = hits & np.fromiter((movie not in head_ids for movie in ranked), dtype=bool, count=K)
        ideal = IDEALS[min(K, len(positives))]
        history_size = train.user_counts[user]
        group = "3-5" if history_size <= 5 else "6-10" if history_size <= 10 else "11+"
        row = (1, hits.sum() / len(positives), hits @ DISCOUNTS / ideal,
               tail_hits.sum(), tail_hits @ DISCOUNTS / ideal)
        totals["3+"] += row
        totals[group] += row
    return {
        group: {"users": int(users), "recall_at_10": recall / users if users else None,
                "ndcg_at_10": ndcg / users if users else None, "hits_outside_train_top100": int(tail_hits),
                "ndcg_at_10_outside_train_top100": tail_ndcg / users if users else None}
        for group, (users, recall, ndcg, tail_hits, tail_ndcg) in totals.items()
    }


def file_hash(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def cohort_hash(train: TrainData, split: EvalSplit) -> str:
    ids = train.user_ids[split.user_rows].astype("<i8", copy=False)
    return hashlib.sha256(ids.tobytes()).hexdigest()


def write_json(path: Path, value: dict) -> None:
    pending = path.with_suffix(".json.tmp")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def export_top10(path: Path, train: TrainData, split: EvalSplit, recommendations: np.ndarray) -> None:
    pending = path.with_suffix(".npz.tmp")
    with pending.open("wb") as target:
        np.savez(target, user_ids=train.user_ids[split.user_rows], recommendations=recommendations)
    pending.replace(path)


def save_weights(path: Path, model: MultVAE) -> None:
    pending = path.with_suffix(".pt.tmp")
    torch.save(model.state_dict(), pending)
    pending.replace(path)


def load_weights(path: Path, items: int, config: Config, device: torch.device) -> MultVAE:
    model = MultVAE(items, config)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.to(device).eval()


def memory(device: torch.device) -> dict:
    values = {"process_peak_rss_mib": None}
    if sys.platform == "win32":
        from ctypes import wintypes

        class MemoryCounters(ctypes.Structure):
            _fields_ = [("size", wintypes.DWORD), ("page_faults", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in (
                    "peak_rss", "rss", "peak_paged_pool", "paged_pool", "peak_nonpaged_pool",
                    "nonpaged_pool", "pagefile", "peak_pagefile",
                )
            ]

        counters = MemoryCounters()
        counters.size = ctypes.sizeof(counters)
        get_process = ctypes.windll.kernel32.GetCurrentProcess
        get_process.restype = wintypes.HANDLE
        get_info = ctypes.windll.psapi.GetProcessMemoryInfo
        get_info.argtypes = [wintypes.HANDLE, ctypes.POINTER(MemoryCounters), wintypes.DWORD]
        if get_info(get_process(), ctypes.byref(counters), counters.size):
            values["process_peak_rss_mib"] = counters.peak_rss / 2**20
    elif sys.platform == "darwin" or sys.platform.startswith("linux"):
        from resource import RUSAGE_SELF, getrusage

        scale = 2**20 if sys.platform == "darwin" else 2**10
        values["process_peak_rss_mib"] = getrusage(RUSAGE_SELF).ru_maxrss / scale
    if device.type == "cuda":
        values["cuda_peak_allocated_mib"] = torch.cuda.max_memory_allocated(device) / 2**20
        values["cuda_peak_reserved_mib"] = torch.cuda.max_memory_reserved(device) / 2**20
    return values


def environment(device: torch.device) -> dict:
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "torch": str(torch.__version__), "os": platform.platform(), "device": str(device),
            "cpu": os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor(),
            "cuda_runtime": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "threads": torch.get_num_threads(), "argv": sys.argv}


def fit_trial(train, validation, config, device, folder):
    folder.mkdir()
    start = time.perf_counter()
    torch.manual_seed(config.seed)
    generator = np.random.default_rng(config.seed)
    model = MultVAE(len(train.item_ids), config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, foreach=False)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    log_path = folder / "trial.json"
    checkpoint = folder / "best.pt"
    log = {"config": asdict(config), "epochs": [], "status": "running", "best": None}
    write_json(log_path, log)
    update = 0
    stale_epochs = 0
    user_count = len(train.user_ids)
    stop = "max_epochs"
    for epoch in range(1, config.max_epochs + 1):
        model.train()
        train_start = time.perf_counter()
        order = generator.permutation(user_count)
        totals = torch.zeros(3, device=device)
        first_beta = beta_at(update, config.beta_cap, config.warmup_steps)
        for offset in range(0, user_count, config.batch_size):
            users = order[offset:offset + config.batch_size]
            beta = beta_at(update, config.beta_cap, config.warmup_steps)
            totals += fit_batch(model, optimizer, dense_batch(train, users, device), beta) * len(users)
            update += 1
        losses = (totals / user_count).cpu().tolist()
        if not np.isfinite(losses).all():
            raise RuntimeError(f"Non-finite losses in {folder.name}, epoch {epoch}.")
        fit_seconds = time.perf_counter() - train_start
        validation_start = time.perf_counter()
        ranks = top10(model, train, validation, config.eval_batch_size, device)
        metrics = watch_metrics(train, validation, ranks)
        value = metrics["3+"]["ndcg_at_10"]
        if value is None:
            raise ValueError("Validation cohort has no eligible watch labels.")
        row = {"epoch": epoch, "optimizer_steps": update, "beta_first": first_beta, "beta_last": beta,
               "loss": losses[0], "reconstruction": losses[1], "kl": losses[2],
               "fit_seconds": fit_seconds, "validation_seconds": time.perf_counter() - validation_start,
               "validation_watch": metrics, "memory": memory(device)}
        best = log["best"]
        if best is None or value > best["validation_watch"]["3+"]["ndcg_at_10"]:
            save_weights(checkpoint, model)
            log["best"] = row
            stale_epochs = 0
        elif first_beta == config.beta_cap:
            stale_epochs += 1
        log["epochs"].append(row)
        write_json(log_path, log)
        print(f"{folder.name} epoch {epoch}: val NDCG@10={value:.6f}, beta={beta:.4f}, "
              f"steps={update}, fit={fit_seconds:.1f}s", flush=True)
        if stale_epochs >= config.patience:
            stop = "validation_patience"
            break
    log.update(status="complete", stop=stop, seconds=time.perf_counter() - start,
               checkpoint_sha256=file_hash(checkpoint))
    write_json(log_path, log)
    return log["best"], checkpoint


def tune(train, validation, configs, device, output, run_info):
    start = time.perf_counter()
    write_json(output / "run.json", run_info)
    trials = [fit_trial(train, validation, config, device, output / f"trial_{index:02d}")
              for index, config in enumerate(configs, 1)]
    winner = max(range(len(trials)), key=lambda index: trials[index][0]["validation_watch"]["3+"]["ndcg_at_10"])
    best, checkpoint = trials[winner]
    config = configs[winner]
    model = load_weights(checkpoint, len(train.item_ids), config, device)
    ranks = top10(model, train, validation, config.eval_batch_size, device)
    metrics = watch_metrics(train, validation, ranks)
    if metrics != best["validation_watch"]:
        raise RuntimeError("Reloaded checkpoint did not reproduce the winning validation metrics.")
    artifact = output / "validation_top10.npz"
    export_top10(artifact, train, validation, ranks)
    selection = {"metric": "validation 3+ watch NDCG@10", "ties": "earlier epoch, then earlier trial",
                 "config": asdict(config), "trial": checkpoint.parent.name, "best_epoch": best["epoch"],
                 "optimizer_steps": best["optimizer_steps"], "beta": best["beta_last"], "validation_watch": metrics,
                 "dataset_sha256": run_info["dataset_sha256"], "validation_cohort_sha256": cohort_hash(train, validation),
                 "catalog_sha256": hashlib.sha256(train.item_ids.astype("<i8", copy=False).tobytes()).hexdigest(),
                 "checkpoint_sha256": file_hash(checkpoint), "validation_top10_sha256": file_hash(artifact),
                 "tune_seconds_after_load": time.perf_counter() - start, "memory": memory(device)}
    write_json(output / "selection.json", selection)
    return selection


def score_test(train, test, device, output, dataset_hash, data_load_seconds):
    start = time.perf_counter()
    decision = output / "selection.json"
    report_path = output / "test_metrics.json"
    if report_path.exists():
        raise FileExistsError(f"Test is already scored in {output}.")
    selection = json.loads(decision.read_text(encoding="utf-8"))
    checkpoint = output / selection["trial"] / "best.pt"
    catalog_hash = hashlib.sha256(train.item_ids.astype("<i8", copy=False).tobytes()).hexdigest()
    if (dataset_hash != selection["dataset_sha256"] or catalog_hash != selection["catalog_sha256"]
            or file_hash(checkpoint) != selection["checkpoint_sha256"]
            or file_hash(output / "validation_top10.npz") != selection["validation_top10_sha256"]):
        raise ValueError("Dataset, catalog, checkpoint or validation export differs from selection.")
    config = Config(**selection["config"])
    model = load_weights(checkpoint, len(train.item_ids), config, device)
    ranks = top10(model, train, test, config.eval_batch_size, device)
    metrics = watch_metrics(train, test, ranks)
    artifact = output / "test_top10.npz"
    export_top10(artifact, train, test, ranks)
    report = {"selection_sha256": file_hash(decision), "checkpoint_sha256": selection["checkpoint_sha256"],
              "test_cohort_sha256": cohort_hash(train, test), "test_top10_sha256": file_hash(artifact),
              "test_watch": metrics, "data_load_seconds": data_load_seconds,
              "test_seconds_after_load": time.perf_counter() - start,
              "memory": memory(device), "environment": environment(device)}
    write_json(report_path, report)
    return report


def verify_protocol(train, splits, counts):
    expected = json.loads(REFERENCE.read_text(encoding="utf-8"))
    for key in ("train_users", "train_items", "train_interactions"):
        if counts[key] != expected["counts"][key]:
            raise ValueError(f"Unexpected Kion train count for {key}: {counts[key]}.")
    for name, split in splits.items():
        reference = expected["cohorts"][name]["3+"]
        if (len(split.user_rows) != 3000 or len(split.user_rows) != reference["watch_users"]
                or cohort_hash(train, split) != reference["sampled_user_ids_sha256"]
                or sum(map(len, split.watch)) != reference["watch_positives"]
                or any(truth.intersection(seen_rows(train, user).tolist())
                       for user, truth in zip(split.user_rows, split.watch, strict=True))):
            raise ValueError(f"Kion {name} cohort, labels or history do not match the original protocol.")


def toy_data(users: int, items: int, history_size: int) -> TrainData:
    generator = np.random.default_rng(17)
    rows = np.array([np.sort(generator.choice(items, size=history_size, replace=False))
                     for _ in range(users)], dtype=np.int32).reshape(-1)
    return TrainData(np.arange(users, dtype=np.int64) * 3 + 501,
                     np.arange(items, dtype=np.int64) * 2 + 101,
                     np.repeat(np.arange(users, dtype=np.int32), history_size), rows,
                     np.full(users, history_size), np.bincount(rows, minlength=items),
                     np.arange(0, (users + 1) * history_size, history_size, dtype=np.int32))


def toy_split(train, rows, target_index):
    watch = [{int(np.setdiff1d(np.arange(len(train.item_ids)), seen_rows(train, user))[target_index])}
             for user in rows]
    return EvalSplit(rows, watch, [set() for _ in rows], len(rows))


def check_toy_dates():
    source = io.BytesIO()
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("data_en/items_en.csv", "item_id,content_type\n" + "".join(
            f"{movie},{'series' if movie == 6 else 'film'}\n" for movie in range(1, 8)
        ))
        archive.writestr("data_en/interactions.csv", "user_id,item_id,last_watch_dt,watched_pct\n"
                         "123,1,2021-08-04,10\n123,2,2021-08-04,10\n123,3,2021-08-04,10\n"
                         "234,4,2021-08-04,10\n234,5,2021-08-04,10\n234,6,2021-08-04,10\n"
                         "123,4,2021-08-05,50\n123,5,2021-08-15,60\n123,7,2021-08-14,70\n")
    train, splits, counts = read_kion(source)
    assert counts["train_interactions"] == 5 and train.item_ids.tolist() == [1, 2, 3, 4, 5]
    assert train.item_ids[seen_rows(train, 0)].tolist() == [1, 2, 3]
    assert splits["validation"].user_rows.tolist() == splits["test"].user_rows.tolist() == [0]
    assert splits["validation"].watch == [{3}] and splits["test"].watch == [{4}]


def smoke(output: Path, device: torch.device, profile_config: Config):
    check_toy_dates()
    train = toy_data(24, 120, 3)
    validation = toy_split(train, np.array([7, 0, 23, 6]), 0)
    test = toy_split(train, np.array([4, 7, 5, 23]), 1)
    configs = [Config(16, 4, dropout, 8, 2, 0.001, 0.2, 3, 2, 2, 42) for dropout in (0.5, 0.2)]
    assert [beta_at(step, 0.25, 2) for step in (0, 1, 2, 3)] == [0.0, 0.125, 0.25, 0.25]
    model = MultVAE(len(train.item_ids), configs[0]).to(device)
    model.dropout.p = 1.0
    target = dense_batch(train, validation.user_rows, device)
    original = target.clone()
    captured = []
    with model.encoder[0].register_forward_pre_hook(lambda _, inputs: captured.append(inputs[0])):
        logits, mean, logvar = model(target)
    assert not torch.count_nonzero(captured[0]).item() and torch.equal(target, original)
    exact_reconstruction = -(target * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
    torch.testing.assert_close(loss_terms(logits, mean, logvar, target)[0], exact_reconstruction)
    uniform = loss_terms(torch.zeros_like(target), torch.zeros_like(mean), torch.zeros_like(logvar), target)
    np.testing.assert_allclose([term.item() for term in uniform], [3 * np.log(120), 0.0], rtol=1e-6)
    for parameter in model.parameters():
        nn.init.zeros_(parameter)
    ranks = top10(model, train, validation, 2, device)
    np.testing.assert_array_equal(ranks, top10(model, train, validation, 3, device))
    other_labels = toy_split(train, validation.user_rows, 1)
    assert other_labels.watch != validation.watch
    np.testing.assert_array_equal(ranks, top10(model, train, other_labels, 2, device))
    for user, ranked in zip(validation.user_rows, ranks, strict=True):
        excludes = set(train.item_ids[seen_rows(train, user)])
        expected = sorted(zip(train.item_counts, train.item_ids), key=lambda pair: (-pair[0], pair[1]))
        assert ranked.tolist() == [movie for _, movie in expected if movie not in excludes][:K]
    head = set(np.lexsort((train.item_ids, -train.item_counts))[:100])
    user = int(validation.user_rows[0])
    candidates = np.setdiff1d(np.arange(len(train.item_ids)), seen_rows(train, user))
    tail_item = next(int(item) for item in candidates if item not in head)
    other_items = [int(item) for item in candidates if item != tail_item]
    already_seen = int(seen_rows(train, user)[0])
    metric_split = EvalSplit(np.array([user]), [{tail_item, other_items[-1], already_seen}], [set()], 3)
    ranked = train.item_ids[[other_items[0], tail_item, *other_items[1:9]]][None, :]
    result = watch_metrics(train, metric_split, ranked)["3+"]
    assert result["recall_at_10"] == 0.5 and result["hits_outside_train_top100"] == 1
    np.testing.assert_allclose(result["ndcg_at_10"], (1 / np.log2(3)) / (1 + 1 / np.log2(3)))
    del model
    run_info = {"dataset_sha256": "synthetic-toy", "environment": environment(device)}
    selection = tune(train, validation, configs, device, output, run_info)
    assert not (output / "test_top10.npz").exists()
    report = score_test(train, test, device, output, "synthetic-toy", 0.0)
    for name, split in (("validation", validation), ("test", test)):
        with np.load(output / f"{name}_top10.npz", allow_pickle=False) as artifact:
            assert set(artifact.files) == {"user_ids", "recommendations"}
            np.testing.assert_array_equal(artifact["user_ids"], train.user_ids[split.user_rows])
            recommendations = artifact["recommendations"]
            assert recommendations.shape == (len(split.user_rows), K)
            for user, movies in zip(split.user_rows, recommendations, strict=True):
                assert not np.isin(movies, train.item_ids[seen_rows(train, user)]).any()
    assert report["test_watch"]["3+"]["users"] == len(test.user_rows)
    print(f"Toy checks passed. Winning trial: {selection['trial']}.", flush=True)

    torch.manual_seed(profile_config.seed)
    wide_train = toy_data(3000, 11531, 5)
    wide_validation = toy_split(wide_train, np.arange(3000), 0)
    config = profile_config
    batch_size = config.batch_size
    model = MultVAE(len(wide_train.item_ids), config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, foreach=False)
    batch_count = 48
    warmup = 8
    for step in range(warmup + batch_count):
        if step == warmup:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = time.perf_counter()
        users = (np.arange(batch_size) + step * batch_size) % len(wide_train.user_ids)
        beta = beta_at(step, config.beta_cap, config.warmup_steps)
        fit_batch(model, optimizer, dense_batch(wide_train, users, device), beta)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    fit_seconds = time.perf_counter() - started
    started = time.perf_counter()
    ranks = top10(model, wide_train, wide_validation, config.eval_batch_size, device)
    watch_metrics(wide_train, wide_validation, ranks)
    evaluation_seconds = time.perf_counter() - started
    profile = {"toy_checks": "passed", "profile_is_synthetic": True, "environment": environment(device),
               "profile_config": asdict(config), "warmup_batches": warmup, "timed_batches": batch_count,
               "timed_training_seconds": fit_seconds, "train_seconds_per_step": fit_seconds / batch_count,
               "evaluation_users": len(wide_validation.user_rows), "evaluation_seconds": evaluation_seconds,
               "estimated_full_epoch_fit_seconds": fit_seconds / batch_count * ((645560 + batch_size - 1) // batch_size),
               "memory": memory(device)}
    write_json(output / "smoke_profile.json", profile)
    print(json.dumps(profile, indent=2), flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "tune", "test"))
    parser.add_argument("--out", type=Path, required=True, help="Run directory under results/mult_vae")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--beta-cap", type=float, default=0.2)
    parser.add_argument("--dropouts", type=float, nargs="+", default=[0.5, 0.2])
    parser.add_argument("--hidden", type=int, default=200)
    parser.add_argument("--latent", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    args = parser.parse_args()
    if min(args.threads, args.epochs, args.patience, args.hidden, args.latent, args.batch_size, args.eval_batch_size) < 1:
        parser.error("Threads, dimensions, batches, epochs and patience must be positive.")
    if (args.seed < 0 or not 0 <= args.warmup_epochs <= args.epochs or not 0 <= args.beta_cap <= 1
            or not all(0 <= value < 1 for value in args.dropouts)
            or not np.isfinite(args.learning_rate) or args.learning_rate <= 0):
        parser.error("Invalid seed, warmup, beta, dropout or learning rate.")
    args.out = args.out.resolve()
    if not args.out.is_relative_to(RESULTS.resolve()):
        parser.error(f"Output must be inside {RESULTS}.")
    return args


def main():
    args = parse_args()
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in this PyTorch environment. Use --device cpu.")
    torch.use_deterministic_algorithms(True)
    if args.stage in {"smoke", "tune"}:
        args.out.mkdir(parents=True, exist_ok=False)
    if args.stage == "smoke":
        profile_config = Config(args.hidden, args.latent, args.dropouts[0], args.batch_size, args.eval_batch_size,
                                args.learning_rate, args.beta_cap, 50, 1, 1, args.seed)
        smoke(args.out, device, profile_config)
        return
    if args.stage == "test" and not (args.out / "selection.json").is_file():
        raise FileNotFoundError("Run tune and finish validation selection before scoring test.")
    start = time.perf_counter()
    dataset_hash = file_hash(DATA)
    train, splits, counts = read_kion(DATA)
    data_seconds = time.perf_counter() - start
    phase = "validation" if args.stage == "tune" else "test"
    verify_protocol(train, {phase: splits[phase]}, counts)
    if args.stage == "tune":
        updates_per_epoch = (len(train.user_ids) + args.batch_size - 1) // args.batch_size
        configs = [Config(args.hidden, args.latent, dropout, args.batch_size, args.eval_batch_size,
                          args.learning_rate, args.beta_cap, args.warmup_epochs * updates_per_epoch,
                          args.epochs, args.patience, args.seed) for dropout in args.dropouts]
        run_info = {"dataset_sha256": dataset_hash, "counts": counts, "data_load_seconds": data_seconds,
                    "memory_after_load": memory(device), "environment": environment(device),
                    "configs": [asdict(config) for config in configs]}
        result = tune(train, splits["validation"], configs, device, args.out, run_info)
        print(f"Selected {result['trial']} epoch {result['best_epoch']} by validation NDCG@10.", flush=True)
    else:
        result = score_test(train, splits["test"], device, args.out, dataset_hash, data_seconds)
        print(json.dumps(result["test_watch"], indent=2), flush=True)


if __name__ == "__main__":
    main()
