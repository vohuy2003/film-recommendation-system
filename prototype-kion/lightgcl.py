"""LightGCL (HKUDS main) with bounded-memory all-node contrastive learning."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import io
import json
import math
import platform
import re
import zipfile
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional

from lightgcn import DATA, Triples, normalized_adjacency
from lightgcn_data import K, EvalSplit, TrainData, evaluate_ranking, read_kion
from ranking_core import rank_items


OUT = Path(__file__).resolve().parent / "results" / "lightgcl"
SOURCE = "HKUDS/LightGCL@5590453ad86782f58017e58d0b698d7f32175be3"
LOG_EPSILON = math.log(1e-8)
KION_COHORTS = {
    "validation": "4b36c5f3767f6989dd6b1a2d89b28c6fd61c1d78070117b4446389fd9af12046",
    "test": "741bb773713cc1ef9ba277356e4aeea007026a826ccf0766bb89b3473171f0a4",
}


@dataclass(frozen=True)
class Config:
    dimensions: int
    layers: int
    rank: int
    power_iterations: int
    temperature: float
    lambda_cl: float
    lambda_l2: float
    learning_rate: float
    batch_size: int
    query_block: int
    candidate_block: int
    anchor_budget: int
    epochs: int
    patience: int
    seed: int


class FixedGraphProduct(torch.autograd.Function):
    @staticmethod
    def forward(context, graph, embedding):
        context.save_for_backward(graph)
        return torch.sparse.mm(graph, embedding)

    @staticmethod
    def backward(context, gradient):
        graph, = context.saved_tensors
        return None, torch.sparse.mm(graph, gradient.contiguous())


class AllNodeLogPartition(torch.autograd.Function):
    @staticmethod
    def forward(context, queries, candidates, temperature, query_block, candidate_block):
        partition = queries.new_full((len(queries),), LOG_EPSILON)
        for start in range(0, len(queries), query_block):
            stop = start + query_block
            query = queries[start:stop]
            reduced = partition[start:stop]
            for offset in range(0, len(candidates), candidate_block):
                candidate = candidates[offset:offset + candidate_block]
                scores = (query @ candidate.T).div_(temperature)
                reduced = torch.logaddexp(reduced, torch.logsumexp(scores, dim=1))
            partition[start:stop] = reduced
        context.save_for_backward(queries, candidates, partition)
        context.options = temperature, query_block, candidate_block
        return partition

    @staticmethod
    def backward(context, gradient):
        queries, candidates, partition = context.saved_tensors
        temperature, query_block, candidate_block = context.options
        query_gradient = torch.zeros_like(queries)
        candidate_gradient = torch.zeros_like(candidates)
        for start in range(0, len(queries), query_block):
            stop = start + query_block
            query = queries[start:stop]
            scale = (gradient[start:stop] / temperature)[:, None]
            for offset in range(0, len(candidates), candidate_block):
                end = offset + candidate_block
                candidate = candidates[offset:end]
                weights = (query @ candidate.T).div_(temperature)
                weights.sub_(partition[start:stop, None]).exp_().mul_(scale)
                query_gradient[start:stop].addmm_(weights, candidate)
                candidate_gradient[offset:end].addmm_(weights.T, query)
        return query_gradient, candidate_gradient, None, None, None


def contrastive_loss(queries, local, ids, counts, config):
    denominator = AllNodeLogPartition.apply(
        queries, local, config.temperature, config.query_block, config.candidate_block,
    )
    positive = (queries * local[ids]).sum(dim=1) / config.temperature
    return ((denominator - positive.clamp(-5.0, 5.0)) * counts).sum() / counts.sum()


def factors_from_train(train: TrainData, config: Config, device: torch.device):
    users = torch.from_numpy(train.user_rows).long()
    items = torch.from_numpy(train.item_rows).long()
    user_norm = torch.from_numpy(train.user_counts).float().rsqrt()
    item_norm = torch.from_numpy(train.item_counts).float().rsqrt()
    rectangle = torch.sparse_coo_tensor(
        torch.stack((users, items)), user_norm[users] * item_norm[items],
        (len(user_norm), len(item_norm)), is_coalesced=True, check_invariants=True,
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config.seed)
        left, values, right = torch.svd_lowrank(
            rectangle, q=config.rank, niter=config.power_iterations,
        )
    return tuple(value.to(device) for value in (left, values, right))


class LightGCL(nn.Module):
    def __init__(self, graph, user_count, config, factors=None):
        super().__init__()
        self.graph = graph
        self.user_count = user_count
        self.config = config
        self.factors = factors
        self.initial = nn.Parameter(
            torch.empty(graph.shape[0], config.dimensions, device=graph.device, dtype=graph.dtype)
        )
        nn.init.xavier_uniform_(self.initial[:user_count])
        nn.init.xavier_uniform_(self.initial[user_count:])

    def local(self, need_previous=False):
        current = self.initial
        total = current
        previous = None
        for layer in range(self.config.layers):
            if need_previous and layer == self.config.layers - 1:
                previous = total
            current = FixedGraphProduct.apply(self.graph, current)
            total = total + current
        return total, previous

    def anchors(self, occurrences, generator):
        budget = self.config.anchor_budget
        if budget and len(occurrences) > budget:
            rows = torch.randperm(len(occurrences), device=occurrences.device, generator=generator)
            occurrences = occurrences[rows[:budget]]
        return torch.unique(occurrences, sorted=True, return_counts=True)

    def loss(self, triples, generator):
        use_cl = self.config.lambda_cl > 0
        local, previous = self.local(need_previous=use_cl)
        users, positives, negatives = triples.chunk(3)
        margin = (local[users] * (local[positives] - local[negatives])).sum(dim=1)
        bpr = functional.softplus(-margin).mean()
        cl = bpr.new_zeros(())
        if use_cl:
            left, values, right = self.factors
            user_ids, user_counts = self.anchors(users, generator)
            item_ids, item_counts = self.anchors(
                torch.cat((positives, negatives)) - self.user_count, generator,
            )
            user_local, item_local = local.split((self.user_count, len(right)))
            user_previous, item_previous = previous.split((self.user_count, len(right)))
            user_queries = self.initial[user_ids] + (left[user_ids] * values) @ (right.T @ item_previous)
            item_queries = self.initial[item_ids + self.user_count] + (right[item_ids] * values) @ (
                left.T @ user_previous
            )
            cl = contrastive_loss(user_queries, user_local, user_ids, user_counts, self.config)
            cl = cl + contrastive_loss(item_queries, item_local, item_ids, item_counts, self.config)
        loss = bpr + self.config.lambda_cl * cl + self.config.lambda_l2 * self.initial.square().sum()
        return loss, bpr, cl


@torch.no_grad()
def top10(model: LightGCL, train: TrainData, split: EvalSplit, batch_size: int):
    local, _ = model.local()
    item_matrix = local[model.user_count:].T
    recommendations = np.empty((len(split.user_rows), K), dtype=np.int64)
    for start in range(0, len(split.user_rows), batch_size):
        users = split.user_rows[start:start + batch_size]
        scores = (local[users.tolist()] @ item_matrix).cpu().numpy()
        if not np.isfinite(scores).all():
            raise FloatingPointError("Nonfinite recommendation scores.")
        for offset, (user, row) in enumerate(zip(users, scores)):
            seen = train.item_rows[train.user_indptr[user]:train.user_indptr[user + 1]]
            ranked = rank_items(train.item_ids, row, exclude=train.item_ids[seen], tie_break=train.item_counts)
            if len(ranked) != K:
                raise ValueError(f"User {train.user_ids[user]} has fewer than {K} eligible films.")
            recommendations[start + offset] = ranked
    return recommendations


def ranking_metrics(train: TrainData, split: EvalSplit, recommendations):
    head_order = np.lexsort((train.item_ids, -train.item_counts))
    outside_head = ~np.isin(recommendations, train.item_ids[head_order[:100]])
    rows = np.searchsorted(train.item_ids, recommendations)
    history_sizes = train.user_counts[split.user_rows]
    groups = {"all": np.ones(len(rows), dtype=bool), "3-5": history_sizes <= 5,
              "6-10": (history_sizes >= 6) & (history_sizes <= 10), "11+": history_sizes >= 11}
    discount = np.reciprocal(np.log2(np.arange(2, K + 2)))
    ideal = np.r_[0.0, np.cumsum(discount)]
    report = {}
    for label, truths in (("watch", split.watch), ("deep", split.deep)):
        positives = [
            truth.difference(train.item_rows[train.user_indptr[user]:train.user_indptr[user + 1]])
            for truth, user in zip(truths, split.user_rows)
        ]
        counts = np.array([len(truth) for truth in positives])
        hits = np.array([[item in truth for item in ranked] for ranked, truth in zip(rows, positives)])
        tail_hits = hits & outside_head
        report[label] = {}
        for group, members in groups.items():
            eligible = members & (counts > 0)
            selected_hits = hits[eligible]
            selected_tail = tail_hits[eligible]
            denominators = counts[eligible]
            normalizers = ideal[np.minimum(K, denominators)]
            report[label][group] = {
                "users": int(eligible.sum()),
                "recall_at_10": float((selected_hits.sum(1) / denominators).mean()) if eligible.any() else None,
                "ndcg_at_10": float(((selected_hits @ discount) / normalizers).mean()) if eligible.any() else None,
                "outside_top100_hits": int(selected_tail.sum()),
                "outside_top100_users_with_hit": int(selected_tail.any(1).sum()),
                "outside_top100_recall_contribution": (
                    float((selected_tail.sum(1) / denominators).mean()) if eligible.any() else None
                ),
                "outside_top100_ndcg_contribution": (
                    float(((selected_tail @ discount) / normalizers).mean()) if eligible.any() else None
                ),
            }
    report["coverage"] = {
        "distinct_films": int(np.unique(recommendations).size),
        "outside_top100_slot_fraction": float(outside_head.mean()),
    }
    return report


def memory(device):
    snapshot = {}
    if platform.system() == "Windows":
        class ProcessCounters(ctypes.Structure):
            _fields_ = [("size", ctypes.c_ulong), ("faults", ctypes.c_ulong),
                        ("peak_working_set", ctypes.c_size_t), ("working_set", ctypes.c_size_t),
                        ("peak_paged", ctypes.c_size_t), ("paged", ctypes.c_size_t),
                        ("peak_non_paged", ctypes.c_size_t), ("non_paged", ctypes.c_size_t),
                        ("pagefile", ctypes.c_size_t), ("peak_pagefile", ctypes.c_size_t)]

        get_process = ctypes.windll.kernel32.GetCurrentProcess
        get_process.restype = ctypes.c_void_p
        get_counters = ctypes.windll.psapi.GetProcessMemoryInfo
        get_counters.argtypes = ctypes.c_void_p, ctypes.POINTER(ProcessCounters), ctypes.c_ulong
        counters = ProcessCounters()
        counters.size = ctypes.sizeof(counters)
        if get_counters(get_process(), ctypes.byref(counters), counters.size):
            snapshot["process_rss_peak_bytes"] = counters.peak_working_set
            snapshot["process_rss_bytes"] = counters.working_set
    else:
        import resource

        unit = 1 if platform.system() == "Darwin" else 1024
        snapshot["process_rss_peak_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit
    if device.type == "cuda":
        snapshot["cuda_allocated_peak_bytes"] = torch.cuda.max_memory_allocated(device)
        snapshot["cuda_reserved_peak_bytes"] = torch.cuda.max_memory_reserved(device)
    return snapshot


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def write_json(path, data):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def signature(array):
    return hashlib.sha256(array.astype("<i8", copy=False).tobytes()).hexdigest()


def file_digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def input_signature(train, counts, validation):
    return {
        "counts": counts,
        "user_ids_sha256": signature(train.user_ids),
        "film_ids_sha256": signature(train.item_ids),
        "edge_users_sha256": signature(train.user_rows),
        "edge_films_sha256": signature(train.item_rows),
        "validation_users_sha256": signature(train.user_ids[validation.user_rows]),
    }


def environment(device):
    return {
        "model_source": SOURCE, "platform": platform.platform(), "python": platform.python_version(),
        "numpy": np.__version__, "pandas": pd.__version__, "torch": str(torch.__version__),
        "device": str(device), "threads": torch.get_num_threads(), "torch_cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    }


def new_model(graph, train, config, factors):
    torch.random.default_generator.manual_seed(config.seed)
    if graph.device.type == "cuda":
        torch.cuda.manual_seed_all(config.seed)
    return LightGCL(graph, len(train.user_ids), config, factors)


def optimizer_and_sampler(model, train):
    optimizer = torch.optim.Adam([model.initial], lr=model.config.learning_rate)
    sampler = Triples(train, model.config.seed, model.initial.device)
    generator = torch.Generator(device=model.initial.device).manual_seed(model.config.seed)
    return optimizer, sampler, generator


def save_checkpoint(path, model):
    temporary = path.with_suffix(".pt.tmp")
    torch.save(model.initial.detach(), temporary)
    temporary.replace(path)


def load_checkpoint(path, model):
    learned = torch.load(path, map_location="cpu", weights_only=True)
    with torch.no_grad():
        model.initial.copy_(learned)


def save_top10(path, train, split, recommendations):
    temporary = path.with_suffix(".npz.tmp")
    with temporary.open("wb") as output:
        np.savez(output, user_ids=train.user_ids[split.user_rows], recommendations=recommendations)
    temporary.replace(path)


def train_trial(directory, config, train, validation, graph, factors, batch_eval):
    model = new_model(graph, train, config, factors)
    device = graph.device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    optimizer, sampler, generator = optimizer_and_sampler(model, train)
    started = perf_counter()
    log = {"config": asdict(config), "environment": environment(device), "epochs": [],
           "variant": ("cl-off" if not config.lambda_cl else
                       "sampled-anchors-all-node" if config.anchor_budget else "exact-all-node")}
    checkpoint = directory / "best.pt"
    best_score = -math.inf
    steps = 0
    for epoch in range(1, config.epochs + 1):
        stage = perf_counter()
        totals = torch.zeros(3, device=device, dtype=torch.float64)
        batch_count = 0
        edge_count = 0
        for triples in sampler.epoch(config.batch_size):
            optimizer.zero_grad(set_to_none=True)
            losses = model.loss(triples, generator)
            losses[0].backward()
            optimizer.step()
            batch_edges = triples.numel() // 3
            totals.add_(torch.stack([loss.detach() for loss in losses]) * batch_edges)
            steps += 1
            batch_count += 1
            edge_count += batch_edges
        averages = (totals / edge_count).tolist()
        if not np.isfinite(averages).all():
            raise FloatingPointError("Nonfinite training loss.")
        train_seconds = perf_counter() - stage
        stage = perf_counter()
        ranked = top10(model, train, validation, batch_eval)
        metrics = ranking_metrics(train, validation, ranked)
        valid_seconds = perf_counter() - stage
        score = metrics["watch"]["all"]["ndcg_at_10"]
        if score is None:
            raise ValueError("Validation has no eligible watch labels.")
        if score > best_score:
            best_score = score
            log.update(best_epoch=epoch, best_step=steps, best_validation_ndcg_at_10=score)
            save_checkpoint(checkpoint, model)
        log["epochs"].append({
            "epoch": epoch, "steps": steps, "batches": batch_count, "edges": edge_count,
            "mean_total_bpr_cl": averages, "training_seconds": train_seconds,
            "validation_seconds": valid_seconds, "validation": metrics, "memory": memory(device),
        })
        log["elapsed_seconds"] = perf_counter() - started
        write_json(directory / "trial.json", log)
        print(f"{directory.name} epoch={epoch} steps={steps} val_ndcg={score:.6f} "
              f"train_s={train_seconds:.2f}", flush=True)
        if epoch - log["best_epoch"] >= config.patience:
            break
    return log


def fit(run, configs, train, validation, signature_value, load_seconds, device, batch_eval):
    stage = perf_counter()
    graph = normalized_adjacency(train, device)
    sync(device)
    graph_seconds = perf_counter() - stage
    base = configs[0]
    stage = perf_counter()
    factors = factors_from_train(train, base, device) if any(config.lambda_cl for config in configs) else None
    sync(device)
    svd_seconds = perf_counter() - stage
    write_json(run / "preparation.json", {
        "input": signature_value, "environment": environment(device), "load_seconds": load_seconds,
        "graph_seconds": graph_seconds, "svd_seconds": svd_seconds, "memory": memory(device),
        "planned_configs": [asdict(config) for config in configs],
    })
    chosen = None
    for index, config in enumerate(configs, start=1):
        directory = run / f"trial_{index:02d}"
        directory.mkdir()
        log = train_trial(directory, config, train, validation, graph, factors, batch_eval)
        if chosen is None or log["best_validation_ndcg_at_10"] > chosen["validation_ndcg_at_10"]:
            chosen = {
                "trial": directory.name, "checkpoint": f"{directory.name}/best.pt",
                "config": asdict(config), "variant": log["variant"],
                "epoch": log["best_epoch"], "step": log["best_step"],
                "validation_ndcg_at_10": log["best_validation_ndcg_at_10"],
            }
    del factors
    model = new_model(graph, train, Config(**chosen["config"]), None)
    load_checkpoint(run / chosen["checkpoint"], model)
    ranked = top10(model, train, validation, batch_eval)
    validation_metrics = ranking_metrics(train, validation, ranked)
    reproduced = validation_metrics["watch"]["all"]["ndcg_at_10"]
    if not math.isclose(reproduced, chosen["validation_ndcg_at_10"], rel_tol=0.0, abs_tol=1e-12):
        raise RuntimeError("Reloaded checkpoint does not reproduce validation NDCG@10.")
    save_top10(run / "validation_top10.npz", train, validation, ranked)
    write_json(run / "selection.json", {**chosen, "input": signature_value, "eval_batch_size": batch_eval,
               "checkpoint_sha256": file_digest(run / chosen["checkpoint"]),
               "validation": validation_metrics, "environment": environment(device)})


def evaluate_test(run, train, test, signature_value, device):
    selection = json.loads((run / "selection.json").read_text(encoding="utf-8"))
    if signature_value != selection["input"]:
        raise ValueError("Training data or validation cohort differs from the chosen run.")
    if file_digest(run / selection["checkpoint"]) != selection["checkpoint_sha256"]:
        raise ValueError("Checkpoint differs from the validation selection.")
    start = perf_counter()
    graph = normalized_adjacency(train, device)
    model = new_model(graph, train, Config(**selection["config"]), None)
    load_checkpoint(run / selection["checkpoint"], model)
    sync(device)
    preparation_seconds = perf_counter() - start
    start = perf_counter()
    ranked = top10(model, train, test, selection["eval_batch_size"])
    metrics = ranking_metrics(train, test, ranked)
    save_top10(run / "test_top10.npz", train, test, ranked)
    write_json(run / "test.json", {
        "trial": selection["trial"], "config": selection["config"], "epoch": selection["epoch"],
        "step": selection["step"], "variant": selection["variant"], "environment": environment(device),
        "preparation_seconds": preparation_seconds, "ranking_and_metrics_seconds": perf_counter() - start,
        "test_cohort_sha256": signature(train.user_ids[test.user_rows]), "memory": memory(device),
        "test": metrics,
    })
    print(json.dumps(metrics["watch"]["all"]), flush=True)


def profile(run, config, train, signature_value, load_seconds, device, batches):
    started = perf_counter()
    graph = normalized_adjacency(train, device)
    sync(device)
    graph_seconds = perf_counter() - started
    stage = perf_counter()
    factors = factors_from_train(train, config, device) if config.lambda_cl else None
    sync(device)
    svd_seconds = perf_counter() - stage
    model = new_model(graph, train, config, factors)
    optimizer, sampler, generator = optimizer_and_sampler(model, train)
    log = {
        "config": asdict(config), "environment": environment(device), "input": signature_value,
        "load_seconds": load_seconds, "graph_seconds": graph_seconds, "svd_seconds": svd_seconds,
        "preparation_memory": memory(device), "batches": [],
    }
    write_json(run / "profile.json", log)
    for index, triples in enumerate(sampler.epoch(config.batch_size), start=1):
        optimizer.zero_grad(set_to_none=True)
        sync(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        stage = perf_counter()
        losses = model.loss(triples, generator)
        sync(device)
        after_forward = perf_counter()
        losses[0].backward()
        sync(device)
        after_backward = perf_counter()
        optimizer.step()
        sync(device)
        after_step = perf_counter()
        users, positives, negatives = triples.chunk(3)
        unique_users = int(torch.unique(users).numel())
        unique_items = int(torch.unique(torch.cat((positives, negatives))).numel())
        losses_value = [float(loss.detach()) for loss in losses]
        sample = {
            "step": index, "edges": len(users), "unique_user_anchors_before_budget": unique_users,
            "unique_item_anchors_before_budget": unique_items,
            "forward_seconds": after_forward - stage, "backward_seconds": after_backward - after_forward,
            "optimizer_seconds": after_step - after_backward, "total_bpr_cl": losses_value,
            "memory": memory(device),
        }
        log["batches"].append(sample)
        write_json(run / "profile.json", log)
        print(json.dumps(sample), flush=True)
        if index == batches:
            break


def toy(config):
    base = replace(config, dimensions=4, layers=2, rank=2, temperature=0.2, query_block=2,
                   candidate_block=3, anchor_budget=0, lambda_cl=0.2, lambda_l2=1e-4)
    raw = torch.tensor([[1, 1, 0, 0], [0, 1, 0, 1], [0, 1, 1, 0]], dtype=torch.float64)
    normalized = raw * raw.sum(1).rsqrt()[:, None] * raw.sum(0).rsqrt()[None, :]
    graph = torch.zeros((7, 7), dtype=raw.dtype)
    graph[:3, 3:] = normalized
    graph[3:, :3] = normalized.T
    left, values, right_t = torch.linalg.svd(normalized, full_matrices=False)
    factors = left[:, :2], values[:2], right_t[:2].T
    rectangle = (factors[0] * factors[1]) @ factors[2].T
    triples = torch.tensor([0, 0, 1, 2, 3, 4, 4, 5, 5, 6, 3, 6])
    users, positives, negatives = triples.chunk(3)
    item_queries = torch.cat((positives, negatives)) - 3
    generator = torch.Generator().manual_seed(base.seed)
    results = {}
    for dtype in (torch.float64, torch.float32):
        model = LightGCL(graph.to(dtype).to_sparse_csr(), 3, base, tuple(value.to(dtype) for value in factors))
        with torch.no_grad():
            model.initial.copy_(torch.linspace(-1.2, 1.1, 28).reshape(7, 4))
        initial = model.initial.detach().clone().requires_grad_()
        first = graph.to(dtype) @ initial
        second = graph.to(dtype) @ first
        local = initial + first + second
        rectangle_ref = rectangle.to(dtype)
        user_view = initial[:3] + rectangle_ref @ initial[3:] + rectangle_ref @ first[3:]
        item_view = initial[3:] + rectangle_ref.T @ initial[:3] + rectangle_ref.T @ first[:3]

        def dense_cl(view, target, ids):
            logits = view[ids] @ target.T / base.temperature
            positive = logits[torch.arange(len(ids)), ids]
            clamped = positive.abs() > 5
            return (torch.log(logits.exp().sum(1) + 1e-8) - positive.clamp(-5, 5)).mean(), clamped

        user_cl, user_clamped = dense_cl(user_view, local[:3], users)
        item_cl, item_clamped = dense_cl(item_view, local[3:], item_queries)
        assert torch.cat((user_clamped, item_clamped)).all().item() is False
        assert torch.cat((user_clamped, item_clamped)).any().item()
        user_vectors = local[users]
        delta = (user_vectors * local[positives]).sum(1) - (user_vectors * local[negatives]).sum(1)
        bpr = -(delta.sigmoid().log()).mean()
        contrast = user_cl + item_cl
        expected = bpr + base.lambda_cl * contrast + base.lambda_l2 * initial.square().sum()
        actual, actual_bpr, actual_cl = model.loss(triples, generator)
        actual_local, _ = model.local()
        expected_scores = local[:3] @ local[3:].T
        actual_scores = actual_local[:3] @ actual_local[3:].T
        expected_gradient, = torch.autograd.grad(expected, initial)
        actual_gradient, = torch.autograd.grad(actual, model.initial)
        tolerance = 1e-11 if dtype == torch.float64 else 2e-5
        for observed, wanted in ((actual_scores, expected_scores), (actual_bpr, bpr), (actual_cl, contrast),
                                 (actual, expected), (actual_gradient, expected_gradient)):
            torch.testing.assert_close(observed, wanted, rtol=tolerance, atol=tolerance)
        model.initial.grad = actual_gradient
        initial.grad = expected_gradient
        torch.optim.Adam([model.initial], lr=base.learning_rate).step()
        torch.optim.Adam([initial], lr=base.learning_rate).step()
        torch.testing.assert_close(model.initial, initial, rtol=tolerance, atol=tolerance)
        results[str(dtype)] = {
            "max_score_error": float((actual_scores.detach() - expected_scores.detach()).abs().max()),
            "loss_error": float((actual.detach() - expected.detach()).abs()),
            "max_gradient_error": float((actual_gradient - expected_gradient).abs().max()),
        }

    queries = torch.tensor([[-9.0], [0.25]], dtype=torch.float64, requires_grad=True)
    candidates = torch.tensor([[1.0], [2.0], [3.0], [4.0]], dtype=torch.float64, requires_grad=True)
    reduced = AllNodeLogPartition.apply(queries, candidates, base.temperature, 1, 3)
    dense = torch.log((queries @ candidates.T / base.temperature).exp().sum(1) + 1e-8)
    torch.testing.assert_close(reduced, dense, rtol=1e-12, atol=1e-12)
    assert torch.autograd.gradcheck(
        lambda query, candidate: AllNodeLogPartition.apply(query, candidate, base.temperature, 1, 3),
        (queries, candidates),
    )
    assert torch.autograd.grad(reduced.sum(), candidates)[0][-1].abs().item() > 0

    switched_off = replace(base, lambda_cl=0)
    off = LightGCL(graph.to_sparse_csr(), 3, switched_off)
    observed, rank_loss, cl = off.loss(triples, generator)
    assert cl.item() == 0
    torch.testing.assert_close(observed, rank_loss + switched_off.lambda_l2 * off.initial.square().sum())
    limited = LightGCL(graph.to_sparse_csr(), 3, replace(base, anchor_budget=2), factors)
    first_ids, first_counts = limited.anchors(users, torch.Generator().manual_seed(14))
    other_ids, other_counts = limited.anchors(users, torch.Generator().manual_seed(14))
    assert first_counts.sum().item() == 2
    torch.testing.assert_close(first_ids, other_ids)
    torch.testing.assert_close(first_counts, other_counts)
    print(json.dumps({"toy": "passed", "errors": results}, indent=2), flush=True)


def smoke_archive(future_offset=0):
    movies = [1000 + 2 * row for row in range(16)]
    inventory = "item_id,content_type\n" + "".join(f"{movie},film\n" for movie in movies) + "9000,series\n"
    rows = ["user_id,item_id,last_watch_dt,watched_pct\n"]
    for index in range(8):
        user_id = 100 + 3 * index
        rows.extend(f"{user_id},{movies[(2 * index + offset) % 16]},2021-08-04,50\n" for offset in range(4))
        rows.append(f"{user_id},{movies[(2 * index + 5 + future_offset) % 16]},2021-08-05,75\n")
        rows.append(f"{user_id},{movies[(2 * index + 7 + future_offset) % 16]},2021-08-15,40\n")
        rows.append(f"{user_id},9000,2021-08-04,90\n")
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr("data_en/items_en.csv", inventory)
        output.writestr("data_en/interactions.csv", "".join(rows))
    archive.seek(0)
    return archive


def smoke(run, config):
    device = torch.device("cpu")
    base = replace(config, dimensions=4, layers=2, rank=2, batch_size=8, anchor_budget=0,
                   query_block=3, candidate_block=5, epochs=2, patience=2, lambda_cl=0.02)
    stage = perf_counter()
    train, splits, counts = read_kion(smoke_archive())
    load_seconds = perf_counter() - stage
    changed_train, changed_splits, _ = read_kion(smoke_archive(future_offset=1))
    assert counts["train_interactions"] == 32 and counts["train_items"] == 16
    assert splits["validation"].watch != changed_splits["validation"].watch
    assert splits["test"].watch != changed_splits["test"].watch
    for field in TrainData.__dataclass_fields__:
        np.testing.assert_array_equal(getattr(train, field), getattr(changed_train, field))
    for original, changed in zip(factors_from_train(train, base, device),
                                 factors_from_train(changed_train, base, device)):
        torch.testing.assert_close(original, changed)
    for triples in Triples(train, base.seed, device).epoch(base.batch_size):
        users, positives, negatives = triples.numpy().reshape(3, -1)
        for user, positive, negative in zip(users, positives, negatives):
            seen = train.item_rows[train.user_indptr[user]:train.user_indptr[user + 1]]
            assert positive - len(train.user_ids) in seen and negative - len(train.user_ids) not in seen
    graph = normalized_adjacency(train, device)
    tied = LightGCL(graph, len(train.user_ids), base)
    with torch.no_grad():
        tied.initial.zero_()
    tied_rank = top10(tied, train, splits["validation"], 3)
    for user, ranked in zip(splits["validation"].user_rows, tied_rank):
        seen = train.item_rows[train.user_indptr[user]:train.user_indptr[user + 1]]
        eligible = sorted(set(range(len(train.item_ids))) - set(seen),
                          key=lambda item: (-train.item_counts[item], train.item_ids[item]))
        np.testing.assert_array_equal(ranked, train.item_ids[eligible[:K]])
    signature_value = input_signature(train, counts, splits["validation"])
    fit(run, [base, replace(base, lambda_cl=0.2)], train, splits["validation"], signature_value,
        load_seconds, device, 4)
    evaluate_test(run, train, splits["test"], signature_value, device)
    for name, split in splits.items():
        with np.load(run / f"{name}_top10.npz", allow_pickle=False) as artifact:
            assert set(artifact.files) == {"user_ids", "recommendations"}
            np.testing.assert_array_equal(artifact["user_ids"], train.user_ids[split.user_rows])
            recommendations = artifact["recommendations"]
            assert recommendations.dtype == np.int64
            assert recommendations.shape == (len(split.user_rows), K)
            for user, ranked in zip(split.user_rows, recommendations):
                seen = train.item_rows[train.user_indptr[user]:train.user_indptr[user + 1]]
                assert len(set(ranked)) == K and not np.isin(ranked, train.item_ids[seen]).any()
            scores = np.zeros((len(train.user_ids), len(train.item_ids)))
            scores[split.user_rows[:, None], np.searchsorted(train.item_ids, recommendations)] = np.arange(K, 0, -1)
            reference = evaluate_ranking(train, split, scores.__getitem__, 4)
            actual = ranking_metrics(train, split, recommendations)
            for label in ("watch", "deep"):
                for metric in ("users", "ndcg_at_10", "recall_at_10"):
                    expected = reference[label][metric]
                    measured = actual[label]["all"][metric]
                    assert (measured is None if expected is None else math.isclose(measured, expected))
    profile(run, replace(base, anchor_budget=3), train, signature_value, load_seconds, device, 2)
    first = run / "trial_01" / "trial.json"
    write_json(run / "smoke.json", {"status": "passed", "dataset": "synthetic", "input": signature_value,
               "tests": ["train-only SVD", "unseen BPR negatives", "deterministic ties",
                         "validation selection", "test reload", "NPZ contract", "shared metric parity",
                         "sampled-anchor profile"],
               "completed_exact_steps_first_trial": json.loads(first.read_text(encoding="utf-8"))["epochs"][-1]["steps"]})


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("toy", "smoke", "profile", "fit", "test"))
    parser.add_argument("--run", help="New run name, or existing fit run name for test")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--dimensions", type=int, default=32)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--rank", type=int, default=5)
    parser.add_argument("--power-iterations", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--lambda-cl", type=float, nargs="+", default=[0.2])
    parser.add_argument("--lambda-l2", type=float, default=1e-7)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--query-block", type=int, default=256)
    parser.add_argument("--candidate-block", type=int, default=8192)
    parser.add_argument("--anchor-budget", type=int, default=0, help="Occurrences per side; 0 is exact")
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batches", type=int, choices=(1, 2, 3), default=1, help="Profile step limit")
    args = parser.parse_args()
    positive = (args.threads, args.dimensions, args.layers, args.rank, args.temperature, args.learning_rate,
                args.batch_size, args.query_block, args.candidate_block, args.eval_batch_size, args.epochs, args.patience)
    nonnegative = (args.anchor_budget, args.power_iterations, args.seed, args.lambda_l2, *args.lambda_cl)
    if any(not math.isfinite(value) or value <= 0 for value in positive) or any(
        not math.isfinite(value) or value < 0 for value in nonnegative
    ):
        parser.error("Invalid numeric configuration.")
    if args.action != "toy" and (not args.run or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.run)):
        parser.error("--run requires a single name made of letters, digits, underscores or hyphens.")
    if args.action != "fit" and len(args.lambda_cl) != 1:
        parser.error("Multiple --lambda-cl values are supported only by fit.")
    if len(args.lambda_cl) > 1 and (0 in args.lambda_cl or len(set(args.lambda_cl)) != len(args.lambda_cl)):
        parser.error("Use distinct positive grid values; run lambda-cl=0 as a separate control.")
    if args.action in {"toy", "smoke"} and args.device != "cpu":
        parser.error("Toy and smoke are CPU checks.")
    return args


def main():
    args = parse_args()
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable in this PyTorch environment; use --device cpu.")
    config_fields = {field: getattr(args, field) for field in Config.__dataclass_fields__ if field != "lambda_cl"}
    configs = [Config(**config_fields, lambda_cl=weight) for weight in args.lambda_cl]
    if args.action == "toy":
        toy(configs[0])
        return
    run = OUT / args.run
    if not run.resolve().is_relative_to(OUT.resolve()):
        raise ValueError("Run path must be inside results/lightgcl.")
    if args.action == "test":
        if not (run / "selection.json").is_file():
            raise SystemExit("Test requires selection.json from a finished fit.")
        if (run / "test.json").exists() or (run / "smoke.json").exists():
            raise SystemExit("This run has already been scored.")
    else:
        run.mkdir(parents=True, exist_ok=False)
    if args.action == "smoke":
        smoke(run, configs[0])
        return
    stage = perf_counter()
    train, splits, counts = read_kion(DATA)
    if len(train.item_ids) != 11531 or any(len(split.user_rows) != 3000 for split in splits.values()):
        raise ValueError("Kion data did not match the expected 11,531 films and 3,000 users per split.")
    if {name: signature(train.user_ids[split.user_rows]) for name, split in splits.items()} != KION_COHORTS:
        raise ValueError("Kion cohorts differ from the original LightGCN diagnosis.")
    signature_value = input_signature(train, counts, splits["validation"])
    signature_value["archive_sha256"] = file_digest(DATA)
    load_seconds = perf_counter() - stage
    if args.action == "profile":
        profile(run, configs[0], train, signature_value, load_seconds, device, args.batches)
    elif args.action == "fit":
        fit(run, configs, train, splits["validation"], signature_value, load_seconds, device, args.eval_batch_size)
    else:
        evaluate_test(run, train, splits["test"], signature_value, device)


if __name__ == "__main__":
    main()
