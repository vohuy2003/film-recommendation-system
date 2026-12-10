"""Tune the existing LightGCN on Kion and export its validation-selected rankings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from benchmark_models import evaluate_predictions, history
from lightgcn import DATA, fit, score_function
from lightgcn_data import read_kion
from ranking_core import rank_items


OUT = Path(__file__).resolve().parent / "results" / "lightgcn_benchmark"
PRIOR = OUT.parent / "lightgcn_diagnosis" / "embeddings_d32.npz"


def rankings(train, split, embeddings):
    score = score_function(embeddings, len(train.user_ids))
    result = []
    for start in range(0, len(split.user_rows), 128):
        users = split.user_rows[start : start + 128]
        for row, item_scores in zip(users, score(users), strict=True):
            seen = train.item_ids[history(train, row)]
            result.append(rank_items(train.item_ids, item_scores, exclude=seen, tie_break=train.item_counts))
    return np.asarray(result)


def save_metrics(metrics):
    path = OUT / "metrics.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--trials", nargs="+", choices=("d32-l1", "d64-l2"), default=["d32-l1", "d64-l2"])
    options = parser.parse_args()
    if options.epochs < 1:
        parser.error("--epochs must be positive")
    if options.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this Python environment")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    device = torch.device(options.device)
    OUT.mkdir(parents=True, exist_ok=True)
    train, splits, counts = read_kion(DATA)
    head = set(train.item_ids[np.argsort(-train.item_counts, kind="stable")[:100]].tolist())
    metrics = {"device": str(device), "counts": counts, "trials": {}}
    with np.load(PRIOR, allow_pickle=False) as artifact:
        np.testing.assert_array_equal(artifact["user_ids"], train.user_ids)
        np.testing.assert_array_equal(artifact["item_ids"], train.item_ids)
        best_embeddings = torch.from_numpy(np.concatenate((artifact["user_embeddings"], artifact["item_embeddings"])))
    prior_ranks = rankings(train, splits["validation"], best_embeddings)
    best_validation, _ = evaluate_predictions(train, splits["validation"], prior_ranks, head)
    metrics["trials"]["prior-d32-l2"] = {"validation": best_validation, "source": PRIOR.name}
    selected = "prior-d32-l2"
    best_score = best_validation["all"]["watch"]["ndcg_at_10"]
    print(f"Saved d32-l2 reference validation NDCG@10={best_score:.6f}", flush=True)
    configs = {"d32-l1": (32, 1), "d64-l2": (64, 2)}
    for name in options.trials:
        dimensions, layers = configs[name]
        args = argparse.Namespace(dimensions=dimensions, layers=layers, batch_size=65_536,
                                  eval_batch_size=128, learning_rate=0.005, regularization=0.0001,
                                  epochs=options.epochs, patience=4, seed=42)
        torch.manual_seed(args.seed)
        started = perf_counter()
        print(f"Training {name} on {device}", flush=True)
        embeddings, epoch, epochs = fit(train, splits["validation"], args, device)
        validation_ranks = rankings(train, splits["validation"], embeddings)
        validation, _ = evaluate_predictions(train, splits["validation"], validation_ranks, head)
        score = validation["all"]["watch"]["ndcg_at_10"]
        metrics["trials"][name] = {"configuration": vars(args), "selected_epoch": epoch,
                                   "seconds": perf_counter() - started, "validation": validation,
                                   "epoch_history": epochs}
        if score > best_score:
            selected, best_score, best_embeddings = name, score, embeddings
        metrics["selected"] = selected
        save_metrics(metrics)
        print(f"{name} completed; validation NDCG@10={score:.6f}", flush=True)

    for name, split in splits.items():
        rank = rankings(train, split, best_embeddings)
        np.savez(OUT / f"{name}_top10.npz", user_ids=train.user_ids[split.user_rows], recommendations=rank)
        metrics[name], _ = evaluate_predictions(train, split, rank, head)
    np.savez(OUT / "embeddings.npz", user_ids=train.user_ids, item_ids=train.item_ids,
             user_embeddings=best_embeddings[:len(train.user_ids)].numpy(),
             item_embeddings=best_embeddings[len(train.user_ids):].numpy())
    save_metrics(metrics)
    print(f"Selected {selected}, test NDCG@10={metrics['test']['all']['watch']['ndcg_at_10']:.6f}", flush=True)


if __name__ == "__main__":
    main()
