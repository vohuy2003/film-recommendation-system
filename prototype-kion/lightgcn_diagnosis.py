"""Audit the Kion comparison and run a validation-selected 32D LightGCN ablation."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from time import perf_counter

import torch
from torch.nn import functional
import numpy as np

import evaluate as reference
from itemknn import ItemKNN
from lightgcn import DATA, HERE, LightGCN, Triples, normalized_adjacency, score_function
from lightgcn_data import K, TrainData, evaluate_ranking, read_kion
from ranking_core import rank_items


RESULTS = HERE / "results"
OUT = RESULTS / "lightgcn_diagnosis"
ORIGINAL = (
    "lightgcn/metrics.json", "lightgcn/embeddings.npz", "lightgcn/README.md",
    "evaluation_comparison.json", "evaluation.json", "itemknn_neighbors.npz", "itemknn_examples.json",
)
DEVICE = torch.device("cpu")
CONFIG = {
    "dimensions": 32, "layers": 2, "seed": 42, "batch_size": 65_536,
    "eval_batch_size": 128, "learning_rate": 0.005, "regularization": 0.0001,
    "epochs": 18, "patience": 4, "threads": 4,
}


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, content):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def fingerprints():
    return {name: digest(RESULTS / name) for name in ORIGINAL}


def toy_audit():
    train = TrainData(
        np.array([12, 77, 331]), np.array([4, 8, 90, 207, 510]),
        np.array([0, 0, 0, 1, 1, 2, 2, 2], dtype=np.int32),
        np.array([0, 1, 2, 1, 3, 1, 2, 4], dtype=np.int32),
        np.array([3, 2, 3]), np.array([1, 3, 2, 1, 1]), np.array([0, 3, 5, 8], dtype=np.int32),
    )
    raw = torch.zeros((8, 8), dtype=torch.float64)
    for user, movie in ((0, 3), (0, 4), (0, 5), (1, 4), (1, 6), (2, 4), (2, 5), (2, 7)):
        raw[user, movie] = raw[movie, user] = 1
    inverse_root = raw.sum(dim=1).rsqrt()
    dense = inverse_root[:, None] * raw * inverse_root[None, :]
    adjacency = normalized_adjacency(train, DEVICE).double()
    torch.testing.assert_close(adjacency.to_dense(), dense, rtol=1e-7, atol=1e-8)
    torch.testing.assert_close(adjacency.to_dense(), adjacency.to_dense().T, rtol=0, atol=0)
    torch.manual_seed(42)
    users = torch.tensor([0, 0, 1, 2, 2])
    positives = torch.tensor([3, 4, 6, 7, 4])
    negatives = torch.tensor([7, 6, 5, 6, 3])
    triples = torch.cat((users, positives, negatives))
    regularization = 0.017
    rows = {}
    for layers in (1, 2, 3):
        model = LightGCN(adjacency, 5, layers).double()
        origin = model.initial.detach().clone().requires_grad_()
        propagated = [origin]
        for _ in range(layers):
            propagated.append(dense @ propagated[-1])
        expected = torch.stack(propagated).mean(dim=0)
        got = model()
        positions = (users, positives, negatives)
        positive_scores = (expected[users] * expected[positives]).sum(dim=1)
        negative_scores = (expected[users] * expected[negatives]).sum(dim=1)
        penalty = sum(origin[indices].square().sum() for indices in positions) / (2 * len(users))
        expected_loss = -functional.logsigmoid(positive_scores - negative_scores).mean() + regularization * penalty
        got_loss = model.loss(triples, regularization)
        expected_grad, = torch.autograd.grad(expected_loss, origin, retain_graph=True)
        got_grad, = torch.autograd.grad(got_loss, model.initial)
        upstream = torch.randn_like(got)
        expected_vjp, = torch.autograd.grad(expected, origin, upstream)
        got_vjp, = torch.autograd.grad(got, model.initial, upstream)
        pairs = {"forward": (got, expected), "loss": (got_loss, expected_loss),
                 "loss_gradient": (got_grad, expected_grad), "propagation_vjp": (got_vjp, expected_vjp)}
        for actual, expected_value in pairs.values():
            torch.testing.assert_close(actual, expected_value, rtol=1e-6, atol=8e-8)
        rows[str(layers)] = {name: float((actual - expected_value).detach().abs().max())
                             for name, (actual, expected_value) in pairs.items()}

    sampler = Triples(train, 42, DEVICE)
    history = [{0, 1, 2}, {1, 3}, {1, 2, 4}]
    positives_seen = []
    for batch in sampler.epoch(3):
        for user, positive, negative in zip(*batch.view(3, -1).tolist()):
            assert positive - 3 in history[user] and negative - 3 not in history[user]
            positives_seen.append((user, positive - 3))
    assert sorted(positives_seen) == [(user, item) for user, seen in enumerate(history) for item in sorted(seen)]
    frequencies = {}
    for user, seen in enumerate(history):
        negatives = sampler.negatives(np.full(12_000, user))
        unseen = sorted(set(range(5)) - seen)
        counts = np.bincount(negatives, minlength=5)
        assert counts[list(seen)].sum() == 0
        np.testing.assert_allclose(counts[unseen] / 12_000, 1 / len(unseen), atol=0.02, rtol=0)
        frequencies[str(user)] = counts.tolist()
    tied = rank_items(train.item_ids, np.array([3., 2., 1., 2., 2.]), exclude={4}, limit=2,
                      tie_break=np.array([1., 9., 4., 9., 10.]))
    assert tied.tolist() == [510, 8]
    return {
        "adjacency_max_abs_error": float((adjacency.to_dense() - dense).abs().max()),
        "symmetric_exact": True, "layers": rows,
        "unseen_draws_per_user": 12_000, "negative_counts_by_user_and_item": frequencies,
        "positive_epoch_visits_each_edge_once": True, "tie_and_seen_mask_case_passed": True,
    }


def cohorts(train, splits, comparison):
    hashes = {}
    for name, split in splits.items():
        ids = train.user_ids[split.user_rows].astype("<i8", copy=False)
        hashes[name] = hashlib.sha256(ids.tobytes()).hexdigest()
        expected = comparison["cohorts"][name]["3+"]
        assert hashes[name] == expected["sampled_user_ids_sha256"]
        assert len(ids) == expected["watch_users"]
        assert sum(map(len, split.watch)) == expected["watch_positives"]
        assert sum(map(len, split.deep)) == expected["deep_positives"]
    return hashes


def verify_original_input(train, splits):
    events, _ = reference.load_data()
    dates = events.last_watch_dt
    training = events.loc[dates.le(reference.TRAIN_END), ["user_id", "item_id"]]
    max_item = int(train.item_ids[-1]) + 1
    edges = training.user_id.to_numpy(dtype=np.int64) * max_item + training.item_id.to_numpy()
    edges.sort()
    np.testing.assert_array_equal(edges, train.user_ids[train.user_rows] * max_item + train.item_ids[train.item_rows])
    for name, flags in (
        ("validation", dates.gt(reference.TRAIN_END) & dates.le(reference.VAL_END)),
        ("test", dates.gt(reference.VAL_END)),
    ):
        split = splits[name]
        ids = train.user_ids[split.user_rows]
        eligible = events.loc[flags & events.user_id.isin(ids) & events.item_id.isin(train.item_ids)]
        watch = eligible.groupby("user_id").item_id.agg(set)
        deep = eligible.loc[eligible.watched_pct.ge(50)].groupby("user_id").item_id.agg(set)
        for index, user in enumerate(ids):
            assert {int(train.item_ids[item]) for item in split.watch[index]} == watch[user]
            assert {int(train.item_ids[item]) for item in split.deep[index]} == deep.get(user, set())


def popularity_scores(train):
    popularity = np.log1p(train.item_counts.astype(np.float32))
    return popularity / popularity.max()


def ranked_scores(train, split, score, popularity, *, compare_ties=False):
    ranks = []
    changes = 0
    for start in range(0, len(split.user_rows), CONFIG["eval_batch_size"]):
        users = split.user_rows[start:start + CONFIG["eval_batch_size"]]
        for user, scores in zip(users, score(users)):
            seen = train.item_rows[train.user_indptr[user]:train.user_indptr[user + 1]]
            ids = train.item_ids[seen]
            top = rank_items(train.item_ids, scores, exclude=ids, limit=K, tie_break=popularity)
            assert len(top) == K and not np.isin(top, ids).any()
            if compare_ties:
                scores[seen] = -np.inf
                old = np.argpartition(scores, -K)[-K:]
                old = old[np.argsort(scores[old])[::-1]]
                changes += int(not np.array_equal(train.item_ids[old], top))
            ranks.append(top)
    return ranks, changes


def summarize(train, split, ranks):
    labels = np.digitize(train.user_counts[split.user_rows], (6, 11))
    histories = []
    for user in split.user_rows:
        seen = train.item_rows[train.user_indptr[user]:train.user_indptr[user + 1]]
        histories.append(set(seen.tolist()))
    output = {"all": {}, "3-5": {}, "6-10": {}, "11+": {}}
    for name, truths in (("watch", split.watch), ("deep", split.deep)):
        rows = []
        for index, (rank, positives) in enumerate(zip(ranks, truths)):
            positives = {int(train.item_ids[item]) for item in positives - histories[index]}
            if positives:
                rows.append((labels[index], *reference.user_metrics(rank, positives)))
        table = np.asarray(rows).reshape(-1, 3)
        for index, group in enumerate(output):
            group_rows = table if index == 0 else table[table[:, 0] == index - 1]
            recall, ndcg = group_rows[:, 1:].mean(axis=0).tolist() if len(group_rows) else (None, None)
            output[group][name] = {"users": len(group_rows), "recall_at_10": recall, "ndcg_at_10": ndcg}
    return output


def check_metrics(actual, expected):
    for label in ("watch", "deep"):
        assert actual[label]["users"] == expected[label]["users"]
        for key in ("recall_at_10", "ndcg_at_10"):
            np.testing.assert_allclose(actual[label][key], expected[label][key], rtol=0, atol=1e-12)


def audit(train, splits, counts, comparison):
    started = perf_counter()
    before = fingerprints()
    toy = toy_audit()
    cohort_hashes = cohorts(train, splits, comparison)
    verify_original_input(train, splits)
    print("Toy forward/gradient and independent full train edge/cohort checks passed.", flush=True)
    old = read_json(RESULTS / "lightgcn/metrics.json")
    assert old["dataset_sha256"] == digest(DATA)
    assert old["artifact_sha256"] == before["lightgcn/embeddings.npz"]
    with np.load(RESULTS / "lightgcn/embeddings.npz", allow_pickle=False) as archive:
        for key, expected in (("item_ids", train.item_ids), ("user_ids", train.user_ids)):
            np.testing.assert_array_equal(archive[key], expected)
        for name, split in splits.items():
            np.testing.assert_array_equal(archive[f"{name}_user_ids"], train.user_ids[split.user_rows])
        embeddings = torch.from_numpy(np.concatenate((archive["user_embeddings"], archive["item_embeddings"])))
    knn = ItemKNN.load(RESULTS / "itemknn_neighbors.npz")
    np.testing.assert_array_equal(knn.item_ids, train.item_ids)
    popularity = popularity_scores(train)
    chosen_knn = next(trial for trial in comparison["validation"]["itemknn"] if trial["selected"])

    def knn_score(users):
        return [knn.score_history(train.item_ids[train.item_rows[train.user_indptr[user]:train.user_indptr[user + 1]]])
                for user in users]

    measured = {}
    for name, split in splits.items():
        legacy = evaluate_ranking(train, split, score_function(embeddings, len(train.user_ids)), CONFIG["eval_batch_size"])
        check_metrics(legacy, old[name]["lightgcn"])
        scores = score_function(embeddings, len(train.user_ids))
        light_ranks, tie_changes = ranked_scores(train, split, scores, popularity, compare_ties=True)
        knn_ranks, _ = ranked_scores(train, split, knn_score, popularity)
        pop_ranks, _ = ranked_scores(train, split, lambda users: [popularity] * len(users), popularity)
        shared = summarize(train, split, light_ranks)
        knn_metrics = summarize(train, split, knn_ranks)
        pop_metrics = summarize(train, split, pop_ranks)
        expected_knn = chosen_knn if name == "validation" else comparison["test"]["itemknn"]
        check_metrics(knn_metrics["all"], expected_knn["groups"]["3+"])
        check_metrics(pop_metrics["all"], comparison[name]["popularity"]["groups"]["3+"])
        measured[name] = {
            "lightgcn_legacy": {key: legacy[key] for key in ("watch", "deep")},
            "lightgcn_shared_rank": shared, "lightgcn_top10_changed_users": tie_changes,
            "itemknn": knn_metrics, "popularity": pop_metrics,
        }
        print(f"{name}: LightGCN before={legacy['watch']['ndcg_at_10']:.9f}, "
              f"shared={shared['all']['watch']['ndcg_at_10']:.9f}, "
              f"changed top 10={tie_changes}, ItemKNN={knn_metrics['all']['watch']['ndcg_at_10']:.9f}", flush=True)
    activity = {}
    for name, mask in (
        ("1-2", train.user_counts < 3), ("3-5", (train.user_counts >= 3) & (train.user_counts < 6)),
        ("6-10", (train.user_counts >= 6) & (train.user_counts < 11)), ("11+", train.user_counts >= 11),
    ):
        activity[name] = {"train_users": int(mask.sum()), "train_edges": int(train.user_counts[mask].sum())}
    assert fingerprints() == before
    save_json(OUT / "audit.json", {
        "dates": comparison["dates"], "counts": counts, "dataset_sha256": digest(DATA),
        "original_sha256": before, "cohort_sha256": cohort_hashes,
        "all_train_edges_match_reference": True, "future_truth_matches_reference": True,
        "toy_audit": toy, "train_activity": activity, "measurements": measured,
        "elapsed_seconds": perf_counter() - started,
    })


def save_checkpoint(path, train, embeddings):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        matrix = embeddings.numpy()
        users = len(train.user_ids)
        np.savez(stream, user_ids=train.user_ids, item_ids=train.item_ids,
                 user_embeddings=matrix[:users], item_embeddings=matrix[users:])
    temporary.replace(path)


def read_watch_weights(train):
    events, _ = reference.load_data()
    training = events.loc[events.last_watch_dt.le(reference.TRAIN_END)]
    item_id_base = int(train.item_ids[-1]) + 1
    keys = training.user_id.to_numpy(dtype=np.int64) * item_id_base + training.item_id.to_numpy()
    order = np.argsort(keys)
    np.testing.assert_array_equal(keys[order],
                                  train.user_ids[train.user_rows] * item_id_base + train.item_ids[train.item_rows])
    percentage = training.watched_pct.to_numpy(dtype=np.float32)[order]
    raw_weights = 0.2 + 0.8 * (percentage / 100.0)
    mean_weight = float(raw_weights.mean(dtype=np.float64))
    metadata = {
        "formula": "(0.2 + 0.8 * clipped watched_pct / 100) / mean training weight",
        "missing_percentage": "treated as 0 using evaluate.load_data",
        "raw_weight_mean": mean_weight,
        "fraction_at_least_50_percent": float((percentage >= 50).mean()),
        "scope": "positive BPR term only; unchanged binary graph and regularization",
    }
    return torch.from_numpy(raw_weights / mean_weight), metadata


def ablate(train, splits, counts, comparison, *, watch_weighted=False):
    summary = read_json(OUT / "audit.json")
    assert fingerprints() == summary["original_sha256"]
    assert digest(DATA) == summary["dataset_sha256"]
    assert counts == summary["counts"] and cohorts(train, splits, comparison) == summary["cohort_sha256"]
    baseline = read_json(RESULTS / "lightgcn/metrics.json")
    for name, value in CONFIG.items():
        assert name == "dimensions" or baseline["config"][name] == value
    assert baseline["config"]["dimensions"] == 16
    started = perf_counter()
    edge_weights, weight_metadata = read_watch_weights(train) if watch_weighted else (None, None)
    trial_name = "d32_watch_weighted" if watch_weighted else "d32"
    torch.manual_seed(CONFIG["seed"])
    model = LightGCN(normalized_adjacency(train, DEVICE), CONFIG["dimensions"], CONFIG["layers"])
    optimizer = torch.optim.Adam([model.initial], lr=CONFIG["learning_rate"], fused=True)
    sampler = Triples(train, CONFIG["seed"], DEVICE)
    popularity = popularity_scores(train)
    checkpoint = OUT / f"embeddings_{trial_name}.npz"
    path = OUT / f"trial_{trial_name}.json"
    best_value = -math.inf
    best_epoch = 0
    history = []
    steps = 0
    trial = {
        "status": "running",
        "config": {**CONFIG, "device": str(DEVICE), "torch": torch.__version__, "numpy": np.__version__,
                   "optimizer": "fused Adam", "init": "normal 0, 0.1",
                   "positive_sampling": "all training edges once per epoch"},
        "optimizer_steps_per_full_epoch": math.ceil(len(train.item_rows) / CONFIG["batch_size"]),
        "counts": counts, "dates": summary["dates"],
        "cohort_sha256": summary["cohort_sha256"], "dataset_sha256": summary["dataset_sha256"],
        "validation_history": history,
    }
    if weight_metadata is not None:
        trial["watch_weighting"] = weight_metadata
    print(f"Training {trial_name}, 2 layers on CPU with {len(train.item_rows):,} edges.", flush=True)
    for epoch in range(1, CONFIG["epochs"] + 1):
        epoch_start = perf_counter()
        total_loss = torch.zeros(())
        for triples in sampler.epoch(CONFIG["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            weights = None
            if edge_weights is not None:
                users, positives, _ = triples.chunk(3)
                keys = users.numpy().astype(np.int64) * sampler.num_items + positives.numpy() - sampler.num_users
                rows = np.searchsorted(sampler.seen_keys, keys)
                weights = edge_weights[rows]
            loss = model.loss(triples, CONFIG["regularization"], watch_weights=weights)
            loss.backward()
            optimizer.step()
            steps += 1
            total_loss += loss.detach() * (len(triples) // 3)
        training_seconds = perf_counter() - epoch_start
        mean_loss = float(total_loss) / len(train.item_rows)
        if not math.isfinite(mean_loss):
            raise FloatingPointError(f"Training loss is non-finite at epoch {epoch}.")
        with torch.no_grad():
            embeddings = model()
            scores = score_function(embeddings, len(train.user_ids))
            ranks, _ = ranked_scores(train, splits["validation"], scores, popularity)
            metrics = summarize(train, splits["validation"], ranks)
            value = metrics["all"]["watch"]["ndcg_at_10"]
            if value > best_value:
                best_epoch, best_value = epoch, value
                save_checkpoint(checkpoint, train, embeddings)
            del scores, embeddings
        history.append({"epoch": epoch, "optimizer_steps": steps, "training_seconds": training_seconds,
                        "mean_regularized_bpr": mean_loss, "validation": metrics})
        trial.update(best_epoch=best_epoch, optimizer_steps=steps)
        save_json(path, trial)
        print(f"Epoch {epoch:2d}: loss {mean_loss:.5f}, validation NDCG@10 {value:.6f}, "
              f"{training_seconds:.1f}s", flush=True)
        if epoch - best_epoch >= CONFIG["patience"]:
            break
    trial.update(status="complete", completed_epochs=len(history), checkpoint_sha256=digest(checkpoint),
                 elapsed_seconds=perf_counter() - started)
    save_json(path, trial)
    assert fingerprints() == summary["original_sha256"]
    print(f"Completed {len(history)} epochs. Best validation epoch {best_epoch}: {best_value:.9f}.", flush=True)


def test_watch_weighted(train, splits, comparison):
    audit_result = read_json(OUT / "audit.json")
    trial = read_json(OUT / "trial_d32_watch_weighted.json")
    control = read_json(OUT / "trial_d32.json")
    control_test = read_json(OUT / "test_selected.json")
    checkpoint = OUT / "embeddings_d32_watch_weighted.npz"
    assert trial["status"] == "complete" and control_test["selected"] == "d32"
    assert trial["config"] == control["config"]
    assert trial["dataset_sha256"] == audit_result["dataset_sha256"] == digest(DATA)
    assert trial["cohort_sha256"] == control["cohort_sha256"] == cohorts(train, splits, comparison)
    assert trial["checkpoint_sha256"] == digest(checkpoint)
    assert fingerprints() == audit_result["original_sha256"]
    with np.load(checkpoint, allow_pickle=False) as artifact:
        np.testing.assert_array_equal(artifact["user_ids"], train.user_ids)
        np.testing.assert_array_equal(artifact["item_ids"], train.item_ids)
        embeddings = torch.from_numpy(np.concatenate((artifact["user_embeddings"], artifact["item_embeddings"])))
    ranks, _ = ranked_scores(train, splits["test"], score_function(embeddings, len(train.user_ids)),
                             popularity_scores(train))
    weighted = summarize(train, splits["test"], ranks)
    control_validation = control["validation_history"][control["best_epoch"] - 1]["validation"]
    weighted_validation = trial["validation_history"][trial["best_epoch"] - 1]["validation"]
    save_json(OUT / "test_d32_watch_weighted.json", {
        "checkpoint_selection": "best validation watch NDCG@10 before test",
        "config": trial["config"],
        "watch_weighting": trial["watch_weighting"],
        "weighted_epoch": trial["best_epoch"],
        "control_epoch": control["best_epoch"],
        "validation": {"control": control_validation, "weighted": weighted_validation},
        "test": {"control": control_test["lightgcn"], "weighted": weighted,
                 "itemknn": control_test["itemknn"]},
        "trial_sha256": digest(OUT / "trial_d32_watch_weighted.json"),
        "weighted_checkpoint_sha256": digest(checkpoint),
        "control_test_sha256": digest(OUT / "test_selected.json"),
    })
    for split_name, old, new in (("validation", control_validation, weighted_validation),
                                 ("test", control_test["lightgcn"], weighted)):
        print(split_name, "control", old["all"], "weighted", new["all"], flush=True)


def select_and_test(train, splits):
    audit_result = read_json(OUT / "audit.json")
    trial = read_json(OUT / "trial_d32.json")
    assert trial["status"] == "complete" and fingerprints() == audit_result["original_sha256"]
    checkpoint = OUT / "embeddings_d32.npz"
    assert digest(checkpoint) == trial["checkpoint_sha256"]
    control = audit_result["measurements"]["validation"]["lightgcn_shared_rank"]["all"]["watch"]["ndcg_at_10"]
    experimental = trial["validation_history"][trial["best_epoch"] - 1]["validation"]["all"]["watch"]["ndcg_at_10"]
    selected = "d32" if experimental > control else "d16"
    selection = {
        "rule": "maximum shared-rank validation watch NDCG@10; d16 on ties",
        "validation_ndcg_at_10": {"d16": control, "d32": experimental}, "selected": selected,
        "trial_sha256": digest(OUT / "trial_d32.json"),
        "audit_sha256": digest(OUT / "audit.json"),
    }
    save_json(OUT / "selection.json", selection)
    if selected == "d32":
        with np.load(checkpoint, allow_pickle=False) as artifact:
            np.testing.assert_array_equal(train.user_ids, artifact["user_ids"])
            np.testing.assert_array_equal(train.item_ids, artifact["item_ids"])
            embeddings = torch.from_numpy(np.concatenate((artifact["user_embeddings"], artifact["item_embeddings"])))
        ranks, _ = ranked_scores(train, splits["test"], score_function(embeddings, len(train.user_ids)),
                                 popularity_scores(train))
        test = summarize(train, splits["test"], ranks)
    else:
        test = audit_result["measurements"]["test"]["lightgcn_shared_rank"]
    save_json(OUT / "test_selected.json", {
        "selection_sha256": digest(OUT / "selection.json"), "selected": selected,
        "new_checkpoint_scored_on_test": selected == "d32",
        "lightgcn": test, "control_d16": audit_result["measurements"]["test"]["lightgcn_shared_rank"],
        "itemknn": audit_result["measurements"]["test"]["itemknn"],
    })
    assert fingerprints() == audit_result["original_sha256"]
    print(f"Selected {selected}; test NDCG@10 {test['all']['watch']['ndcg_at_10']:.9f}.", flush=True)


def ranking_diagnostics(train, splits):
    expected = read_json(OUT / "audit.json")
    selection = read_json(OUT / "selection.json")
    assert digest(OUT / "audit.json") == selection["audit_sha256"]
    assert digest(OUT / "trial_d32.json") == selection["trial_sha256"]
    assert fingerprints() == expected["original_sha256"]
    popularity = popularity_scores(train)
    heads = train.item_ids[np.argsort(-train.item_counts, kind="stable")[:100]]
    head_ids = set(heads.tolist())
    model_paths = {"d16": RESULTS / "lightgcn/embeddings.npz", "d32": OUT / "embeddings_d32.npz"}
    assert digest(model_paths["d32"]) == read_json(OUT / "trial_d32.json")["checkpoint_sha256"]
    knn = ItemKNN.load(RESULTS / "itemknn_neighbors.npz")
    np.testing.assert_array_equal(knn.item_ids, train.item_ids)

    def knn_score(users):
        return [knn.score_history(train.item_ids[train.item_rows[train.user_indptr[user]:train.user_indptr[user + 1]]])
                for user in users]

    results = {}
    for name, split in splits.items():
        knn_ranks, _ = ranked_scores(train, split, knn_score, popularity)
        rankings = {"itemknn": knn_ranks}
        for model, path in model_paths.items():
            if name == "test" and model == "d32" and selection["selected"] != "d32":
                continue
            with np.load(path, allow_pickle=False) as archive:
                np.testing.assert_array_equal(archive["item_ids"], train.item_ids)
                np.testing.assert_array_equal(archive["user_ids"], train.user_ids)
                embeddings = torch.from_numpy(np.concatenate((archive["user_embeddings"], archive["item_embeddings"])))
            ranks, _ = ranked_scores(train, split, score_function(embeddings, len(train.user_ids)), popularity)
            rankings[model] = ranks
            del embeddings
        positives = [{int(train.item_ids[item]) for item in truth} for truth in split.watch]
        profile = {}
        for method, ranks in rankings.items():
            recommendations = np.asarray(ranks).ravel()
            contributions = {}
            for name_part, use_head in (("top100", True), ("outside_top100", False)):
                recall, ndcg = np.mean([
                    reference.user_metrics(
                        [movie if (movie in head_ids) == use_head else None for movie in rank], truth
                    )
                    for rank, truth in zip(ranks, positives)
                ], axis=0).tolist()
                contributions[name_part] = {"recall_at_10": recall, "ndcg_at_10": ndcg}
            full_scores = np.mean([reference.user_metrics(rank, truth) for rank, truth in zip(ranks, positives)],
                                  axis=0)
            np.testing.assert_allclose(
                [sum(part[key] for part in contributions.values()) for key in ("recall_at_10", "ndcg_at_10")],
                full_scores, rtol=0, atol=1e-12,
            )
            profile[method] = {
                "distinct_recommended_movies": int(len(np.unique(recommendations))),
                "share_top100_popular": float(np.isin(recommendations, heads).mean()),
                "additive_watch_metric_contributions": contributions,
            }
            if method != "itemknn":
                diffs = [
                    reference.user_metrics(knn_rank, truth)[1] - reference.user_metrics(rank, truth)[1]
                    for rank, knn_rank, truth in zip(ranks, knn_ranks, positives)
                ]
                profile[method].update(
                    itemknn_higher_ndcg_users=sum(difference > 1e-12 for difference in diffs),
                    lightgcn_higher_ndcg_users=sum(difference < -1e-12 for difference in diffs),
                    tied_ndcg_users=sum(abs(difference) <= 1e-12 for difference in diffs),
                    mean_top10_overlap_with_itemknn=float(np.mean([
                        len(set(rank).intersection(knn_rank)) for rank, knn_rank in zip(ranks, knn_ranks)
                    ])),
                )
        positives_flat = [item for truth in positives for item in truth]
        results[name] = {
            "users": len(split.user_rows),
            "share_of_positives_in_top100_popular": float(np.isin(positives_flat, heads).mean()),
            "methods": profile,
        }
    save_json(OUT / "ranking_diagnostics.json", results)
    print("Completed ranking concentration and head/tail metric audit.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("audit", "train", "select-test", "profile", "train-watch", "test-watch"))
    args = parser.parse_args()
    torch.set_num_threads(CONFIG["threads"])
    torch.set_num_interop_threads(1)
    OUT.mkdir(exist_ok=True)
    train, splits, counts = read_kion(DATA)
    comparison = read_json(RESULTS / "evaluation_comparison.json")
    if args.stage == "audit":
        audit(train, splits, counts, comparison)
    elif args.stage in {"train", "train-watch"}:
        ablate(train, splits, counts, comparison, watch_weighted=args.stage == "train-watch")
    elif args.stage == "test-watch":
        test_watch_weighted(train, splits, comparison)
    elif args.stage == "select-test":
        assert cohorts(train, splits, comparison) == read_json(OUT / "audit.json")["cohort_sha256"]
        assert digest(DATA) == read_json(OUT / "audit.json")["dataset_sha256"]
        select_and_test(train, splits)
    else:
        assert cohorts(train, splits, comparison) == read_json(OUT / "audit.json")["cohort_sha256"]
        assert digest(DATA) == read_json(OUT / "audit.json")["dataset_sha256"]
        ranking_diagnostics(train, splits)


if __name__ == "__main__":
    main()
