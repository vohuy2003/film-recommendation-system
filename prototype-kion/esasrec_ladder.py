"""Step 2: eSASRec validation ladder (selection cut < 2021-08-05, films only, catalog 11,531).

Selection metric: val_full (66,747 users) NDCG@10; val3k logged every epoch. Max 40 epochs, early stop
after 5 epochs without val_full improvement, seed 42, deterministic. No test-period data is read
for training or selection (sequence_data asserts it).

Keep rule: a change replaces the current best if best val_full NDCG@10 improves by >= 0.001 AND the
paired bootstrap 95% CI of per-user NDCG@10 differences (benchmark_models.paired_interval) excludes 0.

Order: E0 Pop7 -> E2 base -> E3a softmax / E3b gBCE(t=0.75) / E3c sampled softmax 1024 -> E4 item cat
features -> E6 session_max_len 100 -> E7 popularity blend (no training) -> E9 watched_pct >= 15 inputs
-> E1 vanilla SASRec (ablation only). Then SUMMARY.md, candidate_config.json and val exports.

The ladder is resumable: run it again and finished steps are read back, an unfinished run resumes
from its last epoch. Graceful stop: create prototype-kion/results/esasrec/ladder/STOP (or Ctrl+C once);
the running epoch finishes and is saved.

    python -B prototype-kion/esasrec_ladder.py run
    python -B prototype-kion/esasrec_ladder.py status
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import datetime as dt
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import esasrec as E  # noqa: E402

LADDER = Path(os.environ.get("ESASREC_LADDER_DIR", E.RESULTS / "ladder")).resolve()
assert LADDER.is_relative_to(E.RESULTS.resolve())
DECISIONS = LADDER / "decisions.json"
STOP = LADDER / "STOP"
BASE = replace(E.ESASREC, epochs=40, patience=5, select_cohort="val_full", log_cohorts="val3k")
if os.environ.get("ESASREC_LADDER_DEBUG_STEPS"):      # code-path test only (tiny epochs)
    BASE = replace(BASE, epochs=2, patience=1, max_steps_per_epoch=int(os.environ["ESASREC_LADDER_DEBUG_STEPS"]))
LAMBDAS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0)
MIN_GAIN = 0.001


def log(message: str) -> None:
    line = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S} {message}"
    print(line, flush=True)
    with (LADDER / "ladder.log").open("a", encoding="utf-8") as target:
        target.write(line + "\n")


def paired(candidate: np.ndarray, baseline: np.ndarray) -> dict:
    from benchmark_models import paired_interval
    return paired_interval(candidate, baseline)


def per_user(step: dict, cohort: str = "val_full") -> tuple[np.ndarray, np.ndarray]:
    with np.load(LADDER / step["dir"] / "best_per_user_ndcg.npz") as saved:
        return saved[f"{cohort}_user_ids"], saved[f"{cohort}_ndcg"]


def keep_decision(candidate: dict, current: dict) -> dict:
    users_c, ndcg_c = per_user(candidate)
    users_b, ndcg_b = per_user(current)
    assert np.array_equal(users_c, users_b)
    interval = paired(ndcg_c, ndcg_b)
    gain = candidate["val_full"]["ndcg_at_10"] - current["val_full"]["ndcg_at_10"]
    keep = gain >= MIN_GAIN and interval["ci_95"][0] > 0
    return {"vs": current["name"], "gain": gain, "paired": interval, "kept": bool(keep)}


class Ladder:
    def __init__(self):
        LADDER.mkdir(parents=True, exist_ok=True)
        self.decisions = (json.loads(DECISIONS.read_text(encoding="utf-8")) if DECISIONS.exists()
                          else {"protocol": __doc__.split("\n\n")[1], "steps": {}, "current": None,
                                "started": dt.datetime.now().isoformat(timespec="seconds")})
        self.control = E.StopControl(stop_file=STOP)
        self._prepared = {}
        self._frame = None
        self.device = torch.device("cuda")

    # ---- helpers
    def save(self) -> None:
        self.decisions["updated"] = dt.datetime.now().isoformat(timespec="seconds")
        E.write_json(DECISIONS, self.decisions)

    def prepared(self, item_features: bool = False, min_watched_pct: float | None = None) -> "E.Prepared":
        key = (item_features, min_watched_pct)
        if key not in self._prepared:
            base = self._prepared.get((False, None))
            if base is None:
                import sequence_data
                self._frame = sequence_data.read_films()
                base = E.Prepared("selection", self._frame)
                self._prepared[(False, None)] = base
            if key != (False, None):
                self._prepared[key] = E.Prepared("selection", item_features=item_features,
                                                 min_watched_pct=min_watched_pct, data=base.data)
        return self._prepared[key]

    def current(self) -> dict | None:
        name = self.decisions["current"]
        return self.decisions["steps"][name] if name else None

    def done(self, name: str) -> bool:
        return self.decisions["steps"].get(name, {}).get("status") in ("complete", "skipped")

    def stopping(self) -> bool:
        return self.control.requested or self.control.stop_file_present()

    # ---- a training step
    def train(self, name: str, config: "E.JobConfig", note: str) -> dict | None:
        if self.done(name):
            return self.decisions["steps"][name]
        if self.stopping():
            return None
        log(f"{name}: start ({note})")
        started = time.perf_counter()
        prepared = self.prepared(config.item_features, config.min_watched_pct)
        try:
            state = E.run_job(name, config, prepared, LADDER / name, self.control, None, self.device)
        except torch.OutOfMemoryError as error:
            torch.cuda.empty_cache()
            step = {"name": name, "dir": name, "status": "skipped", "note": note, "reason": f"CUDA OOM: {error}"[:400],
                    "config": asdict(config)}
            self.decisions["steps"][name] = step
            self.save()
            log(f"{name}: SKIPPED (CUDA OOM)")
            return step
        model = state.pop("_model")
        del model
        torch.cuda.empty_cache()
        if state["status"] != "complete":
            log(f"{name}: stopped ({state.get('stop_reason')}); rerun the ladder to resume")
            return None
        best = state["best"]
        history = state["history"]
        step = {"name": name, "dir": name, "status": "complete", "note": note, "config": asdict(config),
                "best_epoch": best["epoch"], "epochs_run": len(history), "early_stopped": state.get("early_stopped"),
                "val_full": best["val"]["val_full"], "val3k": best["val"]["val3k"],
                "minutes": round(sum(h["fit_seconds"] + h.get("val_seconds", 0) for h in history) / 60, 1),
                "seconds_per_epoch_fit": float(np.median([h["fit_seconds"] for h in history])),
                "peak_reserved_mib": max(h.get("peak_reserved_mib", 0) for h in history),
                "input_filter": prepared.input_filter, "wall_minutes_this_process":
                    round((time.perf_counter() - started) / 60, 1)}
        self.decisions["steps"][name] = step
        self.save()
        log(f"{name}: done | best val_full NDCG@10 {step['val_full']['ndcg_at_10']:.5f} "
            f"(val3k {step['val3k']['ndcg_at_10']:.5f}) at epoch {step['best_epoch']} of {step['epochs_run']} "
            f"| {step['minutes']} min")
        return step

    def decide(self, name: str, select: bool = True) -> None:
        step = self.decisions["steps"][name]
        if step["status"] != "complete" or "decision" in step:
            return
        current = self.current()
        if current is None:
            step["decision"] = {"kept": True, "reason": "first model (base)"}
            self.decisions["current"] = name
        else:
            decision = keep_decision(step, current)
            if not select:
                decision = {**decision, "kept": False, "reason": "ablation only, not used for selection"}
            step["decision"] = decision
            if decision["kept"]:
                self.decisions["current"] = name
        self.save()
        d = step["decision"]
        log(f"{name}: {'KEPT' if d['kept'] else 'not kept'}"
            + (f" (gain {d['gain']:+.5f}, CI {d['paired']['ci_95'][0]:+.5f}..{d['paired']['ci_95'][1]:+.5f} "
               f"vs {d['vs']})" if "gain" in d else "") + f"; current best = {self.decisions['current']}")

    # ---- E0
    def pop7(self) -> None:
        if self.done("E0"):
            return
        log("E0: Popular-7-days")
        prepared = self.prepared()
        data, train = prepared.data, prepared.data.train
        out = LADDER / "E0"
        out.mkdir(exist_ok=True)
        results, arrays = {}, {}
        for cohort in ("val_full", "val3k"):
            split = data.cohorts[cohort]
            scores = np.broadcast_to(data.pop7.astype(np.float64), (len(split.user_rows), len(train.item_ids)))
            ranks = E.rank_rows(train, split.user_rows, scores)
            metrics = E.extended_metrics(train, split, ranks)
            arrays[f"{cohort}_user_ids"] = train.user_ids[split.user_rows]
            arrays[f"{cohort}_ndcg"] = metrics.pop("per_user_ndcg")
            results[cohort] = metrics
        np.savez(out / "best_per_user_ndcg.npz", **arrays)
        self.decisions["steps"]["E0"] = {"name": "E0", "dir": "E0", "status": "complete",
                                         "note": "Popular-7-days [2021-07-29, 2021-08-05), exclude seen, "
                                                 "tie_break item_counts", **results, "minutes": 0}
        self.save()
        log(f"E0: val_full NDCG@10 {results['val_full']['ndcg_at_10']:.5f}, val3k {results['val3k']['ndcg_at_10']:.5f}")

    # ---- E7
    def blend(self) -> None:
        if self.done("E7") or self.stopping():
            return
        current = self.current()
        log(f"E7: popularity blend on {current['name']} best checkpoint")
        config = E.JobConfig(**current["config"])
        prepared = self.prepared(config.item_features, config.min_watched_pct)
        model = self.load_best(current, prepared)
        data, train = prepared.data, prepared.data.train
        log_pop = np.log1p(data.pop7.astype(np.float64))
        split = data.cohorts["val_full"]
        ranks = {lam: np.empty((len(split.user_rows), E.K), dtype=np.int64) for lam in LAMBDAS}
        started = time.perf_counter()
        for start, rows, scores in model.score_batches(prepared, split.user_rows, config.eval_batch_size):
            z = zscore(scores)
            for lam in LAMBDAS:
                ranks[lam][start:start + len(rows)] = E.rank_rows(train, rows, z + lam * log_pop)
        metrics = {lam: E.extended_metrics(train, split, ranks[lam]) for lam in LAMBDAS}
        order = np.random.default_rng(42).permutation(len(split.user_rows))
        half_a, half_b = np.sort(order[: len(order) // 2]), np.sort(order[len(order) // 2:])
        table = {str(lam): {"half_a": float(np.nanmean(m["per_user_ndcg"][half_a])),
                            "half_b": float(np.nanmean(m["per_user_ndcg"][half_b])),
                            "val_full": m["ndcg_at_10"]} for lam, m in metrics.items()}
        best_lam = max(LAMBDAS, key=lambda lam: (table[str(lam)]["half_a"], -lam))
        b_interval = paired(metrics[best_lam]["per_user_ndcg"][half_b], metrics[0.0]["per_user_ndcg"][half_b])
        b_gain = table[str(best_lam)]["half_b"] - table["0.0"]["half_b"]
        kept = best_lam > 0 and b_gain >= MIN_GAIN and b_interval["ci_95"][0] > 0
        # val3k with the chosen lambda (all metrics)
        transform = blend_transform(best_lam, log_pop)
        val3k = model.evaluate(prepared, "val3k", config.eval_batch_size, progress_bar=False, transform=transform)
        out = LADDER / "E7"
        out.mkdir(exist_ok=True)
        np.savez(out / "per_user_ndcg_by_lambda.npz", user_ids=train.user_ids[split.user_rows],
                 half_a=half_a, half_b=half_b, **{f"lambda_{lam}": m["per_user_ndcg"] for lam, m in metrics.items()})
        strip = lambda m: {k: v for k, v in m.items() if k != "per_user_ndcg"}  # noqa: E731
        self.decisions["steps"]["E7"] = {
            "name": "E7", "dir": "E7", "status": "complete", "base_step": current["name"],
            "note": "score = per-user z-score of model scores (over the catalog) + lambda * log(1 + pop7); "
                    "lambda chosen on half A of val_full (seed 42), reported on half B and full val_full",
            "table": table, "chosen_lambda": best_lam, "half_b_gain_vs_lambda0": b_gain,
            "half_b_paired": b_interval, "val_full": strip(metrics[best_lam]), "val3k": strip(val3k),
            "val_full_lambda0": strip(metrics[0.0]),
            "decision": {"kept": bool(kept), "rule": ">= 0.001 gain and CI excluding 0 on held-out half B"},
            "minutes": round((time.perf_counter() - started) / 60, 1)}
        if kept:
            self.decisions["blend_lambda"] = best_lam
        self.save()
        log(f"E7: lambda*={best_lam} | half B gain {b_gain:+.5f} CI {b_interval['ci_95']} | "
            f"val_full NDCG@10 {metrics[best_lam]['ndcg_at_10']:.5f} (lambda 0: {metrics[0.0]['ndcg_at_10']:.5f}) "
            f"| {'KEPT' if kept else 'not kept'}")
        del model
        torch.cuda.empty_cache()

    def load_best(self, step: dict, prepared) -> "E.Model":
        config = E.JobConfig(**step["config"])
        model = E.Model(config, prepared, self.device)
        checkpoint = torch.load(LADDER / step["dir"] / "best.pt", map_location="cpu", weights_only=False)
        assert checkpoint["item_map_external"] == [str(v) for v in model.item_map_external]
        model.net.load_state_dict(checkpoint["model"])
        return model

    # ---- final outputs
    def finish(self) -> None:
        if self.stopping() or self.decisions.get("finished"):
            return
        current = self.current()
        lam = self.decisions.get("blend_lambda", 0.0)
        candidate = {"step": current["name"], "config": current["config"], "blend_lambda": lam,
                     "best_epoch": current["best_epoch"], "val_full": current["val_full"], "val3k": current["val3k"],
                     "locked": False, "written": dt.datetime.now().isoformat(timespec="seconds")}
        if lam:
            candidate["val_full_blended"] = self.decisions["steps"]["E7"]["val_full"]
            candidate["val3k_blended"] = self.decisions["steps"]["E7"]["val3k"]
        E.write_json(LADDER / "candidate_config.json", candidate)
        self.export(current, lam)
        write_summary(self.decisions, candidate)
        self.decisions["finished"] = dt.datetime.now().isoformat(timespec="seconds")
        self.save()
        log("ladder finished: SUMMARY.md, candidate_config.json and exports written")

    def export(self, step: dict, lam: float) -> None:
        out = LADDER / "exports"
        out.mkdir(exist_ok=True)
        config = E.JobConfig(**step["config"])
        prepared = self.prepared(config.item_features, config.min_watched_pct)
        model = self.load_best(step, prepared)
        data, train = prepared.data, prepared.data.train
        transform = blend_transform(lam, np.log1p(data.pop7.astype(np.float64))) if lam else None
        full = data.cohorts["val_full"]
        val15k_ids = np.sort(np.random.default_rng(42).choice(train.user_ids[full.user_rows], 15_000, replace=False))
        cohorts = {"val3k": data.cohorts["val3k"].user_rows,
                   "val15k": np.searchsorted(train.user_ids, val15k_ids)}
        meta = {"step": step["name"], "blend_lambda": lam, "seen": "-inf", "item_order": "train catalog item_ids"}
        # val_full top-100
        path = out / "val_full_top100.npz"
        if not path.exists():
            ids = np.empty((len(full.user_rows), 100), dtype=np.int64)
            vals = np.empty((len(full.user_rows), 100), dtype=np.float32)
            for start, rows, scores in model.score_batches(prepared, full.user_rows, config.eval_batch_size):
                if transform is not None:
                    scores = transform(scores, rows)
                top = E.rank_rows(train, rows, scores, 100)
                ids[start:start + len(rows)] = top
                cols = np.searchsorted(train.item_ids, top)
                vals[start:start + len(rows)] = np.take_along_axis(scores, cols, 1)
            np.savez(path.with_suffix(".tmp.npz"), user_ids=train.user_ids[full.user_rows], top100_ids=ids,
                     top100_scores=vals, meta=json.dumps(meta))
            path.with_suffix(".tmp.npz").replace(path)
        for name, rows_all in cohorts.items():
            path = out / f"{name}_scores.npz"
            if path.exists():
                continue
            matrix = np.empty((len(rows_all), len(train.item_ids)), dtype=np.float32)
            for start, rows, scores in model.score_batches(prepared, rows_all, config.eval_batch_size):
                if transform is not None:
                    scores = transform(scores, rows)
                block = scores.astype(np.float32)
                for i, row in enumerate(rows):
                    block[i, train.item_rows[train.user_indptr[row]:train.user_indptr[row + 1]]] = -np.inf
                matrix[start:start + len(rows)] = block
            np.savez(path.with_suffix(".tmp.npz"), user_ids=train.user_ids[rows_all], item_ids=train.item_ids,
                     scores=matrix, meta=json.dumps(meta))
            path.with_suffix(".tmp.npz").replace(path)
        del model
        torch.cuda.empty_cache()

    # ---- the ladder
    def run(self, include_optional: bool = True) -> None:
        log(f"ladder run (pid {os.getpid()})")
        self.pop7()
        steps = [("E2", lambda c: BASE, "eSASRec base: LiGR, sampled softmax 256, d256, 2x2, len 50")]
        for name, fn, note in steps:
            if self.train(name, fn(None), note) is None:
                return
            self.decide(name)
        base = E.JobConfig(**self.decisions["steps"]["E2"]["config"])
        for name, config, note in (("E3a", replace(base, loss="softmax"), "loss = full softmax"),
                                   ("E3b", replace(base, loss="gBCE", gbce_t=0.75), "loss = gBCE t=0.75, 256 neg"),
                                   ("E3c", replace(base, n_negatives=1024), "sampled softmax, 1024 negatives")):
            if self.train(name, config, note) is None:
                return
            self.decide(name)
        for name, change, note in (("E4", {"item_features": True}, "+ CatFeaturesItemNet (static metadata)"),
                                   ("E6", {"session_max_len": 100}, "session_max_len 100")):
            config = replace(E.JobConfig(**self.current()["config"]), **change)
            if self.train(name, config, note) is None:
                return
            self.decide(name)
        self.blend()
        if include_optional:
            config = replace(E.JobConfig(**self.current()["config"]), min_watched_pct=15.0)
            if self.train("E9", config, "inputs without watched_pct < 15 events (labels unchanged)") is None:
                return
            self.decide("E9")
            if self.decisions["current"] == "E9" and self.decisions.get("blend_lambda"):
                log("E9 replaced the model the blend was tuned on; blend lambda reset to 0 (re-run E7 if needed)")
                self.decisions["blend_lambda"] = 0.0
        config = replace(base, layers="sasrec")
        if self.train("E1", config, "ablation: vanilla SASRec layers, sampled softmax 256, IDs only") is None:
            return
        self.decide("E1", select=False)
        self.finish()


def zscore(scores: np.ndarray) -> np.ndarray:
    mean = scores.mean(axis=1, keepdims=True, dtype=np.float64)
    std = scores.std(axis=1, keepdims=True, dtype=np.float64)
    return (scores - mean) / np.maximum(std, 1e-12)


def blend_transform(lam: float, log_pop: np.ndarray):
    return lambda scores, rows: zscore(scores) + lam * log_pop


def write_summary(decisions: dict, candidate: dict) -> None:
    lines = ["# eSASRec validation ladder (selection cut < 2021-08-05)", "",
             "Selection: val_full (66,747 users) NDCG@10. Keep rule: gain >= 0.001 and paired bootstrap 95% CI > 0.",
             "", "| step | change | val_full NDCG@10 | Recall@10 | MAP@10 | HR@10 | Cov@10 | Nov@10 | val3k NDCG@10 "
             "| best epoch | minutes | decision |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, step in decisions["steps"].items():
        if step["status"] != "complete":
            lines.append(f"| {name} | {step.get('note', '')} | {step['status']} | | | | | | | | | {step.get('reason', '')} |")
            continue
        f, t = step["val_full"], step["val3k"]
        d = step.get("decision", {})
        verdict = ("baseline" if name == "E0" else "KEPT" if d.get("kept") else "dropped") + (
            f" ({d['gain']:+.4f}, CI {d['paired']['ci_95'][0]:+.4f}..{d['paired']['ci_95'][1]:+.4f})" if "gain" in d else "")
        if name == "E7":
            verdict = f"lambda={step['chosen_lambda']}: " + ("KEPT" if d.get("kept") else "dropped")
        lines.append(f"| {name} | {step.get('note', '')} | {f['ndcg_at_10']:.5f} | {f['recall_at_10']:.4f} | "
                     f"{f['map_at_10']:.4f} | {f['hit_rate_at_10']:.4f} | {f['coverage_at_10']:.4f} | "
                     f"{f['novelty_at_10']:.2f} | {t['ndcg_at_10']:.5f} | {step.get('best_epoch', '-')} | "
                     f"{step.get('minutes', '-')} | {verdict} |")
    lines += ["", f"Chosen (not locked): step {candidate['step']}, blend lambda {candidate['blend_lambda']}, "
              f"best epoch {candidate['best_epoch']}. Config in candidate_config.json; exports in exports/."]
    (LADDER / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def status() -> None:
    if not DECISIONS.exists():
        print("ladder not started")
        return
    decisions = json.loads(DECISIONS.read_text(encoding="utf-8"))
    for name, step in decisions["steps"].items():
        f = step.get("val_full", {})
        print(f"{name}: {step['status']} val_full NDCG@10 {f.get('ndcg_at_10')} best_epoch {step.get('best_epoch')} "
              f"decision {step.get('decision', {}).get('kept')}")
    print("current best:", decisions["current"], "| blend lambda:", decisions.get("blend_lambda", 0.0))
    E.stage_status(LADDER)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("run", "status"))
    parser.add_argument("--skip-optional", action="store_true", help="skip E9")
    args = parser.parse_args()
    if args.stage == "status":
        status()
        return
    E.quiet_lightning()
    E.set_determinism(42)
    Ladder().run(include_optional=not args.skip_optional)


if __name__ == "__main__":
    main()
