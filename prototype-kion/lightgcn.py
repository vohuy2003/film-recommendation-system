"""Train original LightGCN on the full Kion film training split.

Model reference: https://arxiv.org/abs/2002.02126
Run from the workspace root: python -B prototype-kion/lightgcn.py --device cpu
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as functional

import numpy as np
import pandas as pd

from lightgcn_data import (
    COHORT_SEED,
    DEEP_MIN_PCT,
    MAX_USERS,
    MIN_TRAIN_INTERACTIONS,
    TEST_START,
    TRAIN_END,
    VALIDATION_END,
    TrainData,
    evaluate_ranking,
    read_kion,
)


HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "kion-learning" / "data_en.zip"
OUT = HERE / "results" / "lightgcn"


def normalized_adjacency(train: TrainData, device: torch.device) -> torch.Tensor:
    user_count = len(train.user_ids)
    item_count = len(train.item_ids)
    reverse = np.argsort(train.item_rows, kind="stable")
    columns = np.concatenate((train.item_rows + user_count, train.user_rows[reverse]))
    row_ptr = np.concatenate((train.user_indptr,
                              train.user_indptr[-1] + np.cumsum(train.item_counts, dtype=np.int32)))
    user_norm = np.reciprocal(np.sqrt(train.user_counts, dtype=np.float32))
    item_norm = np.reciprocal(np.sqrt(train.item_counts, dtype=np.float32))
    weights = user_norm[train.user_rows] * item_norm[train.item_rows]
    values = np.concatenate((weights, weights[reverse]))
    return torch.sparse_csr_tensor(
        torch.from_numpy(row_ptr),
        torch.from_numpy(columns),
        torch.from_numpy(values),
        size=(user_count + item_count, user_count + item_count),
        check_invariants=True,
    ).to(device)


def mean_layers(adjacency: torch.Tensor, embeddings: torch.Tensor, layers: int) -> torch.Tensor:
    total = embeddings.clone()
    current = embeddings
    for _ in range(layers):
        current = torch.sparse.mm(adjacency, current)
        total.add_(current)
    return total.div_(layers + 1)


class SymmetricPropagation(torch.autograd.Function):
    """Apply the same linear mean-of-powers map to activations and gradients."""

    @staticmethod
    def forward(context, embeddings, adjacency, layers):
        context.save_for_backward(adjacency)
        context.layers = layers
        return mean_layers(adjacency, embeddings, layers)

    @staticmethod
    def backward(context, gradient):
        adjacency, = context.saved_tensors
        return mean_layers(adjacency, gradient.contiguous(), context.layers), None, None


class LightGCN(nn.Module):
    def __init__(self, adjacency: torch.Tensor, dimensions: int, layers: int):
        super().__init__()
        self.register_buffer("adjacency", adjacency, persistent=False)
        self.layers = layers
        self.initial = nn.Parameter(torch.empty(adjacency.shape[0], dimensions, device=adjacency.device))
        nn.init.normal_(self.initial, std=0.1)

    def forward(self) -> torch.Tensor:
        return SymmetricPropagation.apply(self.initial, self.adjacency, self.layers)

    def loss(self, triples: torch.Tensor, regularization: float,
             *, watch_weights: torch.Tensor | None = None) -> torch.Tensor:
        propagated = self().index_select(0, triples)
        users, positives, negatives = propagated.chunk(3)
        margin = (users * (positives - negatives)).sum(dim=1)
        sampled_initial = self.initial.index_select(0, triples)
        penalty = sampled_initial.square().sum() / (2 * len(users))
        ranking_loss = functional.softplus(-margin)
        if watch_weights is not None:
            ranking_loss = ranking_loss * watch_weights
        return ranking_loss.mean() + regularization * penalty


class Triples:
    """Shuffle all training edges and sample one unseen film per edge each epoch."""

    def __init__(self, train: TrainData, seed: int, device: torch.device):
        self.train = train
        self.random = np.random.default_rng(seed)
        self.device = device
        self.num_users = len(train.user_ids)
        self.num_items = len(train.item_ids)
        if np.any(train.user_counts >= self.num_items):
            raise ValueError("BPR requires at least one unseen film per training user.")
        self.seen_keys = np.empty(len(train.item_rows) + 1, dtype=np.int64)
        self.seen_keys[:-1] = train.user_rows.astype(np.int64) * self.num_items + train.item_rows
        self.seen_keys[-1] = self.num_users * self.num_items

    def negatives(self, users: np.ndarray) -> np.ndarray:
        offsets = users.astype(np.int64) * self.num_items
        negatives = self.random.integers(self.num_items, size=len(users))
        while True:
            keys = offsets + negatives
            invalid = self.seen_keys[np.searchsorted(self.seen_keys, keys)] == keys
            if not invalid.any():
                return negatives
            negatives[invalid] = self.random.integers(self.num_items, size=invalid.sum())

    def epoch(self, batch_size: int):
        order = self.random.permutation(len(self.train.item_rows))
        for start in range(0, len(order), batch_size):
            rows = order[start:start + batch_size]
            users = self.train.user_rows[rows]
            positives = self.train.item_rows[rows] + self.num_users
            negatives = self.negatives(users) + self.num_users
            yield torch.from_numpy(np.concatenate((users, positives, negatives))).to(self.device)


def time_ranking(train, split, score_users, batch_size):
    started = perf_counter()
    metrics = evaluate_ranking(train, split, score_users, batch_size)
    return {"elapsed_seconds": perf_counter() - started, **metrics}


def score_function(embeddings: torch.Tensor, user_count: int):
    item_matrix = embeddings[user_count:].T

    def score_users(rows: np.ndarray) -> np.ndarray:
        indices = torch.from_numpy(rows).to(embeddings.device)
        return (embeddings.index_select(0, indices) @ item_matrix).cpu().numpy()

    return score_users


def fit(train, validation, args, device):
    model = LightGCN(normalized_adjacency(train, device), args.dimensions, args.layers)
    optimizer = torch.optim.Adam([model.initial], lr=args.learning_rate, fused=True)
    batches = Triples(train, args.seed, device)
    best = None
    best_ndcg = -math.inf
    best_epoch = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        epoch_start = perf_counter()
        loss_sum = torch.zeros((), device=device)
        for triples in batches.epoch(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = model.loss(triples, args.regularization)
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach() * (len(triples) // 3)
        mean_loss = float(loss_sum.cpu()) / len(train.item_rows)
        if not math.isfinite(mean_loss):
            raise FloatingPointError(f"Non-finite training loss at epoch {epoch}")
        train_seconds = perf_counter() - epoch_start
        with torch.no_grad():
            embeddings = model()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            propagation_seconds = perf_counter() - epoch_start - train_seconds
            metrics = time_ranking(train, validation, score_function(embeddings, len(train.user_ids)),
                                   args.eval_batch_size)
            ndcg = metrics["watch"]["ndcg_at_10"]
            if ndcg > best_ndcg:
                best = embeddings.cpu()
                best_ndcg = ndcg
                best_epoch = epoch
            del embeddings
        history.append({
            "epoch": epoch,
            "mean_regularized_bpr": mean_loss,
            "train_seconds": train_seconds,
            "validation_propagation_seconds": propagation_seconds,
            "validation": metrics,
        })
        print(f"Epoch {epoch:2d}  loss={mean_loss:.5f}  validation NDCG@10={ndcg:.5f}"
              f"  train={train_seconds:.1f}s", flush=True)
        if epoch - best_epoch >= args.patience:
            break
    return best, best_epoch, history


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--dimensions", type=int, default=16)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=65_536)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.005)
    parser.add_argument("--regularization", type=float, default=0.0001)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42, help="Model and BPR seed. Cohort stays 42.")
    args = parser.parse_args()
    if min(args.dimensions, args.layers, args.batch_size, args.eval_batch_size, args.epochs,
           args.patience, args.threads) < 1 or args.seed < 0:
        parser.error("Sizes, layers, epochs, patience and threads must be positive, and seed nonnegative.")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("Learning rate must be positive and finite.")
    if not math.isfinite(args.regularization) or args.regularization < 0:
        parser.error("Regularization must be nonnegative and finite.")
    return args


def write_outputs(train, splits, embeddings, result, started):
    OUT.mkdir(parents=True, exist_ok=True)
    artifact = OUT / "embeddings.npz"
    metrics = OUT / "metrics.json"
    user_count = len(train.user_ids)
    embedding_matrix = embeddings.numpy()
    temporary_artifact = artifact.with_suffix(".tmp")
    with temporary_artifact.open("wb") as target:
        np.savez(target,
                 user_ids=train.user_ids,
                 item_ids=train.item_ids,
                 user_embeddings=embedding_matrix[:user_count],
                 item_embeddings=embedding_matrix[user_count:],
                 validation_user_ids=train.user_ids[splits["validation"].user_rows],
                 test_user_ids=train.user_ids[splits["test"].user_rows])
    with temporary_artifact.open("rb") as source:
        result["artifact_sha256"] = hashlib.file_digest(source, "sha256").hexdigest()
    result["elapsed_seconds"] = perf_counter() - started
    temporary_metrics = metrics.with_suffix(".tmp")
    temporary_metrics.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                 encoding="utf-8")
    temporary_artifact.replace(artifact)
    temporary_metrics.replace(metrics)
    print(f"Saved {metrics} and {artifact}", flush=True)


def main() -> None:
    args = parse_args()
    started = perf_counter()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable in this PyTorch environment.")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    train, splits, counts = read_kion(DATA)
    data_seconds = perf_counter() - started
    print(f"Device={device}  data loaded in {data_seconds:.1f}s  {counts}", flush=True)
    popularity = np.log1p(train.item_counts.astype(np.float32))
    popularity /= popularity.max()

    def score_popularity(rows):
        return np.broadcast_to(popularity, (len(rows), len(popularity))).copy()

    baseline_validation = time_ranking(train, splits["validation"], score_popularity, args.eval_batch_size)
    print(f"Popularity validation NDCG@10={baseline_validation['watch']['ndcg_at_10']:.5f}", flush=True)
    fit_started = perf_counter()
    embeddings, best_epoch, history = fit(train, splits["validation"], args, device)
    fit_seconds = perf_counter() - fit_started
    baseline_test = time_ranking(train, splits["test"], score_popularity, args.eval_batch_size)
    with torch.no_grad():
        test = time_ranking(train, splits["test"], score_function(embeddings.to(device), len(train.user_ids)),
                            args.eval_batch_size)
    print(f"Selected epoch {best_epoch}  test NDCG@10={test['watch']['ndcg_at_10']:.5f}", flush=True)
    for name, split in splits.items():
        counts[f"{name}_sampled_users"] = len(split.user_rows)
        counts[f"{name}_sampled_future_interactions"] = split.future_interactions
    with DATA.open("rb") as source:
        data_sha256 = hashlib.file_digest(source, "sha256").hexdigest()
    result = {
        "dataset": "Kion data_en.zip; full films-only training split",
        "dataset_sha256": data_sha256,
        "dates": {"train_end": TRAIN_END, "validation_end": VALIDATION_END, "test_start": TEST_START},
        "protocol": {
            "cohort_seed": COHORT_SEED,
            "max_users_each_split": MAX_USERS,
            "user_min_train_interactions": MIN_TRAIN_INTERACTIONS,
            "candidate_items": len(train.item_ids),
            "train_seen_items_excluded": True,
            "positive_deep_watched_pct_gte": DEEP_MIN_PCT,
            "user_sampling": "sort eligible warm-future user IDs; NumPy default_rng(42) without replacement per split; sort sampled IDs",
            "ranking": "full training film catalog, no sampled negatives",
            "selection": "maximum validation watch NDCG@10, earliest epoch on ties",
        },
        "counts": counts,
        "config": {
            **vars(args),
            "resolved_device": str(device),
            "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
            "framework": {"python": platform.python_version(), "torch": torch.__version__,
                          "numpy": np.__version__, "pandas": pd.__version__, "cuda": torch.version.cuda},
            "initializer": "normal(mean=0, std=0.1)",
            "graph": "binary symmetric degree-normalized adjacency; mean of layers including layer zero",
            "optimizer": "Adam, fused",
            "loss": "BPR plus half squared L2 of the sampled layer-zero embeddings per triple",
            "training_sampling": "all training edges shuffled each epoch; one uniform train-unseen film per edge",
            "optimizer_steps_per_epoch": math.ceil(len(train.item_rows) / args.batch_size),
            "completed_epochs": len(history),
        },
        "timings": {"load_and_prepare_seconds": data_seconds, "fit_with_validation_seconds": fit_seconds},
        "selected_epoch": best_epoch,
        "validation_history": history,
        "validation": {"popularity": baseline_validation, "lightgcn": history[best_epoch - 1]["validation"]},
        "test": {"popularity": baseline_test, "lightgcn": test},
        "artifact": "embeddings.npz",
    }
    write_outputs(train, splits, embeddings, result, started)


if __name__ == "__main__":
    main()
