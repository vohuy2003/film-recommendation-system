"""Tune and evaluate BPR-MF on the original Kion film benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional

from lightgcn import DATA, LightGCN, Triples, normalized_adjacency, score_function
from lightgcn_data import K, EvalSplit, TrainData, read_kion
from ranking_core import rank_items


RESULTS = Path(__file__).resolve().parent / "results"
OUT = RESULTS / "bpr_mf"
CPU = torch.device("cpu")
DISCOUNTS = 1 / np.log2(np.arange(2, K + 2))
IDEALS = np.r_[0, DISCOUNTS.cumsum()]


@dataclass(frozen=True)
class Config:
    dimensions: int
    regularization: float
    batch_size: int
    seed: int
    learning_rate: float = 0.005


class BPRMF(nn.Module):
    def __init__(self, rows: int, dimensions: int, device: torch.device = CPU):
        super().__init__()
        self.initial = nn.Parameter(torch.empty(rows, dimensions, device=device))
        nn.init.normal_(self.initial, std=0.1)

    def loss(self, triples: torch.Tensor, regularization: float) -> torch.Tensor:
        sampled = self.initial.index_select(0, triples)
        users, positives, negatives = sampled.chunk(3)
        margin = (users * (positives - negatives)).sum(dim=1)
        penalty = sampled.square().sum() / (2 * len(users))
        return functional.softplus(-margin).mean() + regularization * penalty


def seen_rows(train: TrainData, user: int) -> np.ndarray:
    return train.item_rows[train.user_indptr[user]:train.user_indptr[user + 1]]


@torch.no_grad()
def evaluate(train: TrainData, split: EvalSplit, embeddings: torch.Tensor, batch_size: int):
    synchronize(embeddings.device)
    started = perf_counter()
    score_users = score_function(embeddings, len(train.user_ids))
    popularity_order = np.lexsort((train.item_ids, -train.item_counts))
    head = set(train.item_ids[popularity_order[:100]])
    recommendations = np.empty((len(split.user_rows), K), dtype=np.int64)
    sums = {group: [0, 0.0, 0.0, 0] for group in ("all", "3-5", "6-10", "11+")}
    for start in range(0, len(split.user_rows), batch_size):
        users = split.user_rows[start:start + batch_size]
        scores = score_users(users)
        if not np.isfinite(scores).all():
            raise FloatingPointError("Non-finite BPR-MF ranking scores.")
        for position, (user, row) in enumerate(zip(users, scores), start):
            seen = seen_rows(train, user)
            top = rank_items(train.item_ids, row, exclude=train.item_ids[seen], limit=K,
                             tie_break=train.item_counts)
            if len(top) != K:
                raise ValueError(f"Fewer than {K} eligible films for user {train.user_ids[user]}.")
            recommendations[position] = top
            truth = split.watch[position].difference(seen)
            if not truth:
                continue
            positives = set(train.item_ids[list(truth)])
            hits = [film in positives for film in top]
            recall = sum(hits) / len(positives)
            ndcg = float(DISCOUNTS @ hits / IDEALS[min(K, len(positives))])
            tail_hits = len(positives.intersection(top).difference(head))
            count = train.user_counts[user]
            group = "3-5" if count <= 5 else "6-10" if count <= 10 else "11+"
            for name in ("all", group):
                totals = sums[name]
                totals[0] += 1
                totals[1] += recall
                totals[2] += ndcg
                totals[3] += tail_hits
    metrics = {
        name: {"users": users, "recall_at_10": recall / users if users else None,
               "ndcg_at_10": ndcg / users if users else None, "hits_outside_train_top100": tail_hits}
        for name, (users, recall, ndcg, tail_hits) in sums.items()
    }
    return recommendations, {"watch": metrics, "seconds": perf_counter() - started}


def synchronize(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def reset_device_peak(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)


def memory_usage(device: torch.device):
    usage = {}
    try:
        import psutil
    except ImportError:
        pass
    else:
        memory = psutil.Process().memory_info()
        usage.update(rss_bytes=memory.rss, peak_working_set_bytes_since_process_start=
                     getattr(memory, "peak_wset", None))
    if device.type == "cuda":
        usage["cuda"] = {"allocated_bytes": torch.cuda.memory_allocated(device),
                         "reserved_bytes": torch.cuda.memory_reserved(device),
                         "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                         "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)}
    return usage or None


def environment(device: torch.device):
    details = {"platform": platform.platform(), "python": platform.python_version(),
               "torch": str(torch.__version__), "numpy": np.__version__, "pandas": pd.__version__,
               "device": device.type, "threads": torch.get_num_threads(), "optimizer": "fused Adam",
               "initialization": "normal(mean=0, std=0.1)", "negative_sampling": "uniform train complement",
               "positive_sampling": "each train edge once per epoch, shuffled"}
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        details["cuda"] = {"runtime_version": torch.version.cuda, "gpu": properties.name,
                           "total_memory_bytes": properties.total_memory}
    return details


def write_json(path: Path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def write_npz(path: Path, **arrays):
    pending = path.with_suffix(".tmp")
    with pending.open("wb") as handle:
        np.savez(handle, **arrays)
    pending.replace(path)


def file_hash(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def fit(train, validation, config, epochs, eval_batch_size, log_path, device, *, keep_checkpoint=False):
    reset_device_peak(device)
    started = perf_counter()
    torch.manual_seed(config.seed)
    model = BPRMF(len(train.user_ids) + len(train.item_ids), config.dimensions, device)
    optimizer = torch.optim.Adam([model.initial], lr=config.learning_rate, fused=True)
    sampler = Triples(train, config.seed, device)
    log = {"status": "running", "config": asdict(config), "environment": environment(device),
           "epoch_limit": epochs, "eval_batch_size": eval_batch_size, "history": []}
    best_value = -math.inf
    best_embeddings = best_top = None
    steps = 0
    train_edges = len(train.item_rows)
    write_json(log_path, log)
    synchronize(device)
    for epoch in range(1, epochs + 1):
        epoch_started = perf_counter()
        loss_total = torch.zeros((), device=device)
        for triples in sampler.epoch(config.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = model.loss(triples, config.regularization)
            loss.backward()
            optimizer.step()
            steps += 1
            loss_total += loss.detach() * (len(triples) // 3)
        synchronize(device)
        train_seconds = perf_counter() - epoch_started
        mean_loss = float(loss_total) / train_edges
        if not math.isfinite(mean_loss):
            raise FloatingPointError(f"Non-finite loss at epoch {epoch}.")
        del model.initial.grad
        top, validation_metrics = evaluate(train, validation, model.initial, eval_batch_size)
        ndcg = validation_metrics["watch"]["all"]["ndcg_at_10"]
        if ndcg is None:
            raise ValueError("Validation has no eligible positive labels.")
        record = {"epoch": epoch, "steps": steps, "triples_seen": epoch * train_edges,
                  "mean_loss": mean_loss, "train_seconds": train_seconds,
                  "validation": validation_metrics, "memory": memory_usage(device)}
        log["history"].append(record)
        if ndcg > best_value:
            best_value = ndcg
            log["best"] = record
            if keep_checkpoint:
                best_embeddings = model.initial.detach().to(device=CPU, copy=True)
                best_top = top
        log["elapsed_seconds"] = perf_counter() - started
        write_json(log_path, log)
        print(f"{log_path.stem} epoch={epoch}/{epochs} steps={steps} "
              f"validation_ndcg={ndcg:.6f} train_s={train_seconds:.2f}", flush=True)
    log["status"] = "complete"
    write_json(log_path, log)
    return log["best"], best_embeddings, best_top


def verify_protocol(train, split, counts, name):
    reference = json.loads((RESULTS / "evaluation_comparison.json").read_text(encoding="utf-8"))
    for key in ("train_users", "train_items", "train_interactions", f"{name}_interactions"):
        if counts[key] != reference["counts"][key]:
            raise ValueError(f"Kion protocol mismatch for {key}.")
    expected = reference["cohorts"][name]["3+"]
    users = train.user_ids[split.user_rows].astype("<i8", copy=False)
    cohort_hash = hashlib.sha256(users.tobytes()).hexdigest()
    if (len(users) != 3000 or cohort_hash != expected["sampled_user_ids_sha256"]
            or sum(map(len, split.watch)) != expected["watch_positives"]
            or sum(map(len, split.deep)) != expected["deep_positives"]):
        raise ValueError(f"Kion {name} cohort or label counts disagree with the reference.")
    return cohort_hash


def validation_value(record):
    return record["validation"]["watch"]["all"]["ndcg_at_10"]


def tune(train, validation, out, args, data_signature, initial_configs, device):
    out.mkdir(parents=True, exist_ok=True)
    trials = out / "trials"
    trials.mkdir()
    runtime = environment(device)
    write_json(out / "run.json", {"status": "running", "input": data_signature,
                                "environment": runtime, "args": vars(args)})
    started = perf_counter()
    screened = []

    def screen(config):
        name = f"screen_{len(screened) + 1:02d}"
        best, _, _ = fit(train, validation, config, args.screen_epochs, args.eval_batch_size,
                         trials / f"{name}.json", device)
        screened.append((config, best))

    for config in initial_configs:
        screen(config)
    if not args.skip_batch_search:
        leaders = sorted(screened, key=lambda candidate: -validation_value(candidate[1]))[:2]
        for config, _ in leaders:
            for batch_size in (8192, 65536):
                screen(Config(config.dimensions, config.regularization, batch_size, config.seed,
                              config.learning_rate))

    finalists = sorted(screened, key=lambda candidate: -validation_value(candidate[1]))[:args.finalists]
    choice = None
    for position, (config, _) in enumerate(finalists, 1):
        name = f"finalist_{position:02d}"
        best, embeddings, top = fit(train, validation, config, args.epochs, args.eval_batch_size,
                                    trials / f"{name}.json", device, keep_checkpoint=True)
        if choice is None or validation_value(best) > validation_value(choice["best"]):
            choice = {"trial": name, "config": asdict(config), "best": best}
            write_npz(out / "selected_embeddings.npz", user_ids=train.user_ids, item_ids=train.item_ids,
                      embeddings=embeddings.numpy())
            write_npz(out / "validation_top10.npz", user_ids=train.user_ids[validation.user_rows],
                      recommendations=top)
        del embeddings, top
    choice.update(input=data_signature, environment=runtime, eval_batch_size=args.eval_batch_size,
                  criterion="validation watch NDCG@10", screening_trials=len(screened),
                  finalist_trials=len(finalists), elapsed_seconds=perf_counter() - started,
                  embeddings_sha256=file_hash(out / "selected_embeddings.npz"),
                  validation_top10_sha256=file_hash(out / "validation_top10.npz"))
    write_json(out / "selection.json", choice)
    write_json(out / "run.json", {"status": "selected", "input": data_signature,
                                "environment": runtime, "args": vars(args)})
    return choice


def read_selection(out):
    choice = json.loads((out / "selection.json").read_text(encoding="utf-8"))
    if (out / "test_metrics.json").exists():
        raise FileExistsError("This selection already has a test result.")
    for name, key in (("selected_embeddings.npz", "embeddings_sha256"),
                      ("validation_top10.npz", "validation_top10_sha256")):
        if file_hash(out / name) != choice[key]:
            raise ValueError(f"Selection artifact changed: {name}.")
    return choice


def score_test(train, split, out, choice, cohort_hash, load_seconds, device):
    reset_device_peak(device)
    started = perf_counter()
    with np.load(out / "selected_embeddings.npz", allow_pickle=False) as checkpoint:
        if (not np.array_equal(train.user_ids, checkpoint["user_ids"])
                or not np.array_equal(train.item_ids, checkpoint["item_ids"])):
            raise ValueError("Selected checkpoint IDs differ from the training catalog.")
        embeddings = torch.from_numpy(checkpoint["embeddings"]).to(device)
    top, metrics = evaluate(train, split, embeddings, choice["eval_batch_size"])
    artifact = out / "test_top10.npz"
    write_npz(artifact, user_ids=train.user_ids[split.user_rows], recommendations=top)
    result = {"selection_sha256": file_hash(out / "selection.json"), "config": choice["config"],
              "epoch": choice["best"]["epoch"], "steps": choice["best"]["steps"],
              "test_cohort_sha256": cohort_hash, "test_top10_sha256": file_hash(artifact),
              "environment": environment(device), "load_seconds": load_seconds,
              "test_scoring_and_export_seconds": perf_counter() - started,
              "memory": memory_usage(device), **metrics}
    write_json(out / "test_metrics.json", result)
    return result


def self_test(device):
    model = BPRMF(3, 1).double()
    with torch.no_grad():
        model.initial[:, 0] = torch.tensor([1.0, 2.0, 0.0])
    triples = torch.arange(3)
    regularization = 0.1
    loss = model.loss(triples, regularization)
    loss.backward()
    expected = math.log1p(math.exp(-2)) + regularization * 2.5
    slope = -1 / (1 + math.exp(2))
    assert math.isclose(float(loss.detach()), expected, abs_tol=1e-12)
    analytic = torch.tensor([2 * slope + regularization, slope + 2 * regularization, -slope],
                            dtype=torch.float64)
    torch.testing.assert_close(model.initial.grad[:, 0], analytic, atol=1e-12, rtol=0)
    central = []
    epsilon = 1e-6
    with torch.no_grad():
        for index in range(3):
            original = float(model.initial[index, 0])
            model.initial[index, 0] = original + epsilon
            upper = float(model.loss(triples, regularization))
            model.initial[index, 0] = original - epsilon
            lower = float(model.loss(triples, regularization))
            model.initial[index, 0] = original
            central.append((upper - lower) / (2 * epsilon))
    np.testing.assert_allclose(central, analytic.numpy(), atol=1e-8, rtol=0)

    train = TrainData(np.array([101, 202, 303]), np.arange(10, 170, 10),
                      np.repeat(np.arange(3, dtype=np.int32), [3, 8, 9]),
                      np.r_[0:3, 0:8, 7:16].astype(np.int32), np.array([3, 8, 9]),
                      np.bincount(np.r_[0:3, 0:8, 7:16]), np.array([0, 3, 11, 20], dtype=np.int32))
    validation = EvalSplit(np.array([0]), [{3}], [set()], 1)
    future = EvalSplit(np.array([0]), [{15}], [set()], 1)
    sampler = Triples(train, 42, CPU)
    sampled = sampler.negatives(np.zeros(2048, dtype=np.int32))
    assert set(sampled) == set(range(3, 16))
    batches = list(sampler.epoch(8))
    observed_edges = []
    for batch in batches:
        users, positives, negatives = batch.numpy().reshape(3, -1)
        for user, positive, negative in zip(users, positives - 3, negatives - 3):
            assert negative not in seen_rows(train, user)
            observed_edges.append((user, positive))
    assert sorted(observed_edges) == list(zip(train.user_rows, train.item_rows))
    repeated = torch.cat([batches[0], batches[0]]).reshape(2, 3, -1).transpose(0, 1).reshape(-1)
    model = BPRMF(19, 4)
    reference = LightGCN(normalized_adjacency(train, CPU), 4, 0)
    with torch.no_grad():
        reference.initial.copy_(model.initial)
    torch.testing.assert_close(model.initial, reference(), atol=0, rtol=0)
    optimizer = torch.optim.Adam([model.initial], lr=0.005, fused=True)
    reference_optimizer = torch.optim.Adam([reference.initial], lr=0.005, fused=True)
    for batch in (repeated, *batches):
        optimizer.zero_grad(set_to_none=True)
        reference_optimizer.zero_grad(set_to_none=True)
        loss = model.loss(batch, regularization)
        reference_loss = reference.loss(batch, regularization)
        loss.backward()
        reference_loss.backward()
        torch.testing.assert_close(loss, reference_loss)
        torch.testing.assert_close(model.initial.grad, reference.initial.grad)
        optimizer.step()
        reference_optimizer.step()
        torch.testing.assert_close(model.initial, reference.initial)

    fixed = torch.ones(19, 1)
    fixed[3:6] = 99
    top, metrics = evaluate(train, validation, fixed, 1)
    np.testing.assert_array_equal(top[0], [80, 40, 50, 60, 70, 90, 100, 110, 120, 130])
    assert metrics["watch"]["all"]["recall_at_10"] == 1
    assert math.isclose(metrics["watch"]["all"]["ndcg_at_10"], 1 / math.log2(3))

    catalog_rows = np.r_[0:3, 1:101].astype(np.int32)
    tail_train = TrainData(np.array([101, 202]), np.arange(10, 1020, 10),
                           np.repeat(np.arange(2, dtype=np.int32), [3, 100]), catalog_rows,
                           np.array([3, 100]), np.bincount(catalog_rows), np.array([0, 3, 103]))
    tail_split = EvalSplit(np.array([0]), [{100}], [set()], 1)
    tail_embeddings = torch.ones(103, 1)
    tail_embeddings[2] = 3
    tail_embeddings[-1] = 2
    tail_top, tail_metrics = evaluate(tail_train, tail_split, tail_embeddings, 1)
    assert tail_top[0, 0] == 1010 and tail_metrics["watch"]["3-5"]["hits_outside_train_top100"] == 1

    args = argparse.Namespace(screen_epochs=1, epochs=2, eval_batch_size=1, finalists=1,
                              skip_batch_search=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="toy_", dir=OUT) as folder:
        toy_out = Path(folder) / "run"
        tune(train, validation, toy_out, args, {"dataset": "toy"}, [Config(4, 1e-4, 8, 42)], device)
        assert not (toy_out / "test_top10.npz").exists()
        choice = read_selection(toy_out)
        result = score_test(train, future, toy_out, choice, "toy", 0.0, device)
        assert result["watch"]["all"]["users"] == 1
        if device.type == "cuda":
            assert choice["best"]["memory"]["cuda"]["peak_allocated_bytes"] > 0
            assert result["memory"]["cuda"]["peak_allocated_bytes"] > 0
        try:
            read_selection(toy_out)
        except FileExistsError:
            pass
        else:
            raise AssertionError("A completed test run must refuse to score again.")
        for name in ("validation", "test"):
            with np.load(toy_out / f"{name}_top10.npz", allow_pickle=False) as artifact:
                assert set(artifact.files) == {"user_ids", "recommendations"}
                np.testing.assert_array_equal(artifact["user_ids"], [101])
                assert artifact["recommendations"].shape == (1, K)
                assert not np.isin(artifact["recommendations"], [10, 20, 30]).any()
    print(f"PASS: formula, finite differences, LightGCN-0/Adam, sampling, filtering, ties, "
          f"staged toy export ({device.type}).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("self-test", "tune", "test"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--run-name", help="Optional subdirectory of results/bpr_mf for a separate run.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--screen-epochs", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--finalists", type=int, default=2)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--skip-batch-search", action="store_true")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error(f"CUDA was requested but is unavailable in PyTorch {torch.__version__}.")
    device = torch.device(args.device)
    if min(args.threads, args.screen_epochs, args.epochs, args.finalists, args.eval_batch_size) < 1:
        parser.error("Epochs, finalists, threads and batch size must be positive.")
    if args.epochs < args.screen_epochs or args.seed < 0:
        parser.error("Finalist epochs must cover screening epochs and seed must be nonnegative.")
    if args.run_name and not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.run_name):
        parser.error("Run names must start with an alphanumeric and use only alphanumerics, '-' or '_'.")
    out = OUT / args.run_name if args.run_name else OUT
    torch.set_num_threads(1 if args.stage == "self-test" else args.threads)
    torch.set_num_interop_threads(1)
    if args.stage == "self-test":
        self_test(device)
        return
    if args.stage == "tune" and out.exists() and any(out.iterdir()):
        parser.error(f"Output directory is not empty: {out}. Use --run-name for a separate run.")
    if args.stage == "test" and not (out / "selection.json").is_file():
        parser.error(f"No locked validation selection in {out}. Complete tune first.")
    if args.stage == "test" and (out / "test_metrics.json").exists():
        parser.error(f"This selection already has a test result in {out}.")
    choice = read_selection(out) if args.stage == "test" else None
    started = perf_counter()
    dataset_sha = file_hash(DATA)
    if choice is not None and dataset_sha != choice["input"]["dataset_sha256"]:
        raise ValueError("Kion archive changed after validation selection.")
    train, splits, counts = read_kion(DATA)
    split_name = "validation" if args.stage == "tune" else "test"
    split = splits[split_name]
    del splits
    cohort_hash = verify_protocol(train, split, counts, split_name)
    load_seconds = perf_counter() - started
    if args.stage == "tune":
        configs = [Config(dimensions, penalty, 32768, args.seed)
                   for dimensions in (16, 32, 64) for penalty in (1e-4, 1e-5, 1e-3)]
        data_signature = {"dataset_sha256": dataset_sha, "validation_cohort_sha256": cohort_hash,
                          "counts": {key: counts[key] for key in
                                     ("train_users", "train_items", "train_interactions", "validation_interactions")},
                          "load_seconds": load_seconds}
        choice = tune(train, split, out, args, data_signature, configs, device)
        print(f"Selected {choice['config']} at epoch {choice['best']['epoch']} "
              f"with validation NDCG@10={validation_value(choice['best']):.6f}.", flush=True)
    else:
        result = score_test(train, split, out, choice, cohort_hash, load_seconds, device)
        print(json.dumps(result["watch"], indent=2), flush=True)


if __name__ == "__main__":
    main()
