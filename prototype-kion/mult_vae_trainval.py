"""Retrain Mult-VAE on train+validation (all film events before 2021-08-15) and score
the original 3,000-user Kion test cohort.

The test cohort and labels come from the original protocol (read_kion), so the numbers
are directly comparable with results/mult_vae/kion/test_metrics.json. A second label
variant ("expanded") also counts test films that first appear in the validation window.

Usage:
    python -B prototype-kion/mult_vae_trainval.py check
    python -B prototype-kion/mult_vae_trainval.py train --out prototype-kion/results/mult_vae/kion_trainval_gpu --device cuda
"""

from __future__ import annotations

import argparse
import json
import os
import time
import zipfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from lightgcn_data import K, TEST_START, EvalSplit, TrainData, read_kion
from mult_vae import (DATA, RESULTS, Config, MultVAE, beta_at, dense_batch, environment, file_hash,
                      fit_batch, memory, save_weights, top10, write_json)

OLD = RESULTS / "kion"
DISCOUNTS = 1.0 / np.log2(np.arange(2, K + 2))


def read_trainval(path: Path):
    """All film events dated before TEST_START become the training history."""
    parts, test_parts = [], []
    with zipfile.ZipFile(path) as archive:
        with archive.open("data_en/items_en.csv") as source:
            items = pd.read_csv(source, usecols=["item_id", "content_type"])
        films = items.loc[items.content_type.eq("film"), "item_id"].unique()
        with archive.open("data_en/interactions.csv") as source:
            for chunk in pd.read_csv(source, usecols=["user_id", "item_id", "last_watch_dt"],
                                     dtype={"user_id": np.int32, "item_id": np.int32},
                                     parse_dates=["last_watch_dt"], chunksize=250_000):
                chunk = chunk.loc[chunk.item_id.isin(films)]
                before = chunk.last_watch_dt.lt(TEST_START)
                parts.append(chunk.loc[before, ["user_id", "item_id"]].to_numpy())
                test_parts.append(chunk.loc[~before, ["user_id", "item_id"]].to_numpy())
    edges = np.concatenate(parts)
    edges = edges[np.lexsort((edges[:, 1], edges[:, 0]))]
    if np.any(np.all(edges[1:] == edges[:-1], axis=1)):
        raise ValueError("Duplicate user-film pairs in train+val.")
    user_ids, user_counts = np.unique(edges[:, 0], return_counts=True)
    item_ids = np.unique(edges[:, 1])
    user_rows = np.repeat(np.arange(len(user_ids), dtype=np.int32), user_counts)
    item_rows = np.searchsorted(item_ids, edges[:, 1]).astype(np.int32)
    item_counts = np.bincount(item_rows, minlength=len(item_ids))
    user_indptr = np.concatenate(([0], np.cumsum(user_counts))).astype(np.int32)
    train = TrainData(user_ids.astype(np.int64), item_ids.astype(np.int64), user_rows, item_rows,
                      user_counts, item_counts, user_indptr)
    return train, np.concatenate(test_parts)


def old_test_labels(old_train: TrainData, old_test: EvalSplit):
    """Original cohort: user IDs and positive film IDs (test films in the old catalog, not seen in old train)."""
    users = old_train.user_ids[old_test.user_rows]
    labels = []
    for user, truth in zip(old_test.user_rows, old_test.watch, strict=True):
        seen = set(old_train.item_rows[old_train.user_indptr[user]:old_train.user_indptr[user + 1]].tolist())
        labels.append(set(old_train.item_ids[list(truth - seen)].tolist()))
    return users, labels


def metrics(recommendations: np.ndarray, labels: list[set[int]]) -> dict:
    rows = [(r, truth) for r, truth in zip(recommendations, labels, strict=True) if truth]
    recall_old = recall_new = precision = ndcg = 0.0
    hits_total = any_hit = 0
    for ranked, truth in rows:
        hits = np.isin(ranked, tuple(truth))
        h = int(hits.sum())
        hits_total += h
        any_hit += h > 0
        recall_old += h / len(truth)
        recall_new += h / min(K, len(truth))
        precision += h / K
        ndcg += hits @ DISCOUNTS / DISCOUNTS[:min(K, len(truth))].sum()
    n = len(rows)
    return {"users": n, "recall_at_10_old": recall_old / n, "recall_at_10_min_k": recall_new / n,
            "precision_at_10": precision / n, "ndcg_at_10": ndcg / n, "hits": hits_total,
            "users_with_hit": any_hit, "users_over_10_positives": sum(len(t) > K for _, t in rows)}


def check():
    """Reproduce the old numbers from the saved test_top10.npz with this metric code."""
    old_train, splits, _ = read_kion(DATA)
    users, labels = old_test_labels(old_train, splits["test"])
    with np.load(OLD / "test_top10.npz") as saved:
        assert np.array_equal(saved["user_ids"], users)
        result = metrics(saved["recommendations"], labels)
    print(json.dumps(result, indent=2))
    return result


def train(args):
    device = torch.device(args.device)
    if device.type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in this PyTorch environment.")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()

    old_train, splits, _ = read_kion(DATA)
    test_users, labels_same = old_test_labels(old_train, splits["test"])
    old_items = set(old_train.item_ids.tolist())
    del old_train, splits
    data, test_edges = read_trainval(DATA)
    load_seconds = time.perf_counter() - start

    rows = np.searchsorted(data.user_ids, test_users)
    assert np.array_equal(data.user_ids[rows], test_users), "Test user missing from train+val."
    catalog = set(data.item_ids.tolist())
    test_frame = pd.DataFrame(test_edges, columns=["user_id", "item_id"])
    test_frame = test_frame.loc[test_frame.user_id.isin(test_users) & test_frame.item_id.isin(catalog)]
    by_user = test_frame.groupby("user_id").item_id.apply(set).to_dict()
    labels_expanded = []
    for user, row in zip(test_users, rows, strict=True):
        seen = set(data.item_ids[data.item_rows[data.user_indptr[row]:data.user_indptr[row + 1]]].tolist())
        labels_expanded.append(by_user.get(int(user), set()) - seen)
    labels_same = [truth - set(data.item_ids[data.item_rows[data.user_indptr[r]:data.user_indptr[r + 1]]].tolist())
                   for truth, r in zip(labels_same, rows, strict=True)]

    old_config = json.loads((OLD / "selection.json").read_text(encoding="utf-8"))["config"]
    updates_per_epoch = (len(data.user_ids) + old_config["batch_size"] - 1) // old_config["batch_size"]
    config = Config(**{**old_config, "warmup_steps": 3 * updates_per_epoch, "seed": args.seed,
                       "max_epochs": args.epochs})
    run = {"protocol": "train = all film events before 2021-08-15 (train+validation); test cohort and "
                       "labels from the original protocol; fixed epoch count, no validation selection",
           "dataset_sha256": file_hash(DATA), "config": asdict(config),
           "counts": {"train_users": len(data.user_ids), "train_items": len(data.item_ids),
                      "train_interactions": int(len(data.item_rows)), "old_catalog_items": len(old_items),
                      "test_users": len(test_users),
                      "label_positives_same": sum(map(len, labels_same)),
                      "label_positives_expanded": sum(map(len, labels_expanded))},
           "data_load_seconds": load_seconds, "environment": environment(device)}
    write_json(args.out / "run.json", run)
    print(json.dumps(run["counts"]), flush=True)

    torch.manual_seed(config.seed)
    generator = np.random.default_rng(config.seed)
    model = MultVAE(len(data.item_ids), config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, foreach=False)
    test_split = EvalSplit(rows, [set() for _ in rows], [set() for _ in rows], 0)
    update, epochs = 0, []
    for epoch in range(1, config.max_epochs + 1):
        model.train()
        t0 = time.perf_counter()
        order = generator.permutation(len(data.user_ids))
        totals = torch.zeros(3, device=device)
        for offset in range(0, len(order), config.batch_size):
            users = order[offset:offset + config.batch_size]
            beta = beta_at(update, config.beta_cap, config.warmup_steps)
            totals += fit_batch(model, optimizer, dense_batch(data, users, device), beta) * len(users)
            update += 1
        losses = (totals / len(order)).cpu().tolist()
        fit_seconds = time.perf_counter() - t0
        ranks = top10(model, data, test_split, config.eval_batch_size, device)
        row = {"epoch": epoch, "optimizer_steps": update, "beta": beta, "loss": losses[0],
               "reconstruction": losses[1], "kl": losses[2], "fit_seconds": fit_seconds,
               "test_same_labels": metrics(ranks, labels_same),
               "test_expanded_labels": metrics(ranks, labels_expanded)}
        epochs.append(row)
        write_json(args.out / "epochs.json", {"note": "Per-epoch test scores are for monitoring only; "
                                              "the reported model is the final epoch.", "epochs": epochs})
        print(f"epoch {epoch}: recall_old={row['test_same_labels']['recall_at_10_old']:.4f} "
              f"recall_minK={row['test_same_labels']['recall_at_10_min_k']:.4f} "
              f"ndcg={row['test_same_labels']['ndcg_at_10']:.5f} fit={fit_seconds:.1f}s", flush=True)

    save_weights(args.out / "final.pt", model)
    with (args.out / "test_top10.npz").open("wb") as target:
        np.savez(target, user_ids=test_users, recommendations=ranks)
    report = {"model": "final epoch", "epoch": config.max_epochs,
              "test_same_labels": epochs[-1]["test_same_labels"],
              "test_expanded_labels": epochs[-1]["test_expanded_labels"],
              "checkpoint_sha256": file_hash(args.out / "final.pt"),
              "test_top10_sha256": file_hash(args.out / "test_top10.npz"),
              "seconds": time.perf_counter() - start, "memory": memory(device)}
    write_json(args.out / "test_metrics.json", report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "train"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()
    if args.stage == "check":
        check()
        return
    args.out = args.out.resolve()
    if not args.out.is_relative_to(RESULTS.resolve()) or args.out == OLD.resolve():
        parser.error("Output must be a new folder inside results/mult_vae.")
    train(args)


if __name__ == "__main__":
    main()
