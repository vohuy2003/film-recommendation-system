"""Tuning helpers: per-fold component caches, linear combinations, coordinate ascent, trial log."""

from __future__ import annotations

import json
import time

import numpy as np

from common import OUT, TUNE_FOLDS, build_phase
from evalcold import evaluate
from features import TYPES, build_attributes
from scorers import Context

TRIALS = OUT / "trials.jsonl"
GRID = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)


def log_trial(stage: str, config: dict, result: dict) -> None:
    TRIALS.parent.mkdir(parents=True, exist_ok=True)
    with TRIALS.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "stage": stage, "config": config,
                             "result": result}, ensure_ascii=False, default=float) + "\n")


class Fold:
    """Context + cold cohort rows + cached score components for one phase."""

    def __init__(self, name: str, candidates: str = "optimistic", attrs=None):
        self.name = name
        self.phase = build_phase(name, verbose=False)
        self.ctx = Context(self.phase, attrs or build_attributes(), candidates)
        self.rows = self.phase.cold_cohort
        self._cache = {}

    def components(self, half_life=None, idf_power=1.0, pct="none") -> dict:
        key = ("m1", half_life, idf_power, pct)
        if key not in self._cache:
            self._cache[key] = self.ctx.metapath_by_type(self.rows, half_life, idf_power, pct)
        return self._cache[key]

    def cached(self, key, fn):
        if key not in self._cache:
            self._cache[key] = fn()
        return self._cache[key]

    def m1(self, weights: dict, half_life=None, idf_power=1.0, pct="none", norm=0.5) -> np.ndarray:
        comp = self.components(half_life, idf_power, pct)
        s = sum(weights.get(t, 0.0) * c for t, c in comp.items())
        if not isinstance(s, np.ndarray):
            s = np.zeros((len(self.rows), len(self.ctx.cand)), np.float32)
        return s / np.power(np.maximum(self.ctx.n_attr[self.ctx.cand], 1.0), norm)[None, :]

    def ndcg(self, scores: np.ndarray) -> float:
        return evaluate(self.ctx, scores, self.rows)["ndcg_at_10"]


def macro(folds, score_fn) -> tuple[float, dict]:
    per = {f.name: f.ndcg(score_fn(f)) for f in folds}
    return float(np.mean(list(per.values()))), per


def coordinate_ascent(folds, start: dict, keys, score_fn_of, grid=GRID, rounds=3, stage="m1", extra=None):
    """Maximise the macro NDCG over folds by changing one key at a time over `grid`."""
    best = dict(start)
    best_val, best_per = macro(folds, score_fn_of(best))
    log_trial(stage, {**best, **(extra or {})}, {"macro_ndcg": best_val, **best_per})
    for _ in range(rounds):
        improved = False
        for key in keys:
            for value in grid:
                if best.get(key) == value:
                    continue
                trial = {**best, key: value}
                val, per = macro(folds, score_fn_of(trial))
                log_trial(stage, {**trial, **(extra or {})}, {"macro_ndcg": val, **per})
                if val > best_val + 1e-5:
                    best, best_val, best_per, improved = trial, val, per, True
        if not improved:
            break
    return best, best_val, best_per


def load_folds(names=TUNE_FOLDS, candidates="optimistic"):
    attrs = build_attributes()
    return [Fold(n, candidates, attrs) for n in names]
