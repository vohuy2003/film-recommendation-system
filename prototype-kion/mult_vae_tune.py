"""Mult-VAE hyper-parameter study on the Kion film protocol (validation only; test is never opened here).

Stages:  check | stage0 | bench | search | confirm | status | export
  check    toy-data sanity run of the evaluator + one tiny training (no real data needed with --toy)
  stage0   old config trained for 40 epochs, full val_full scored every epoch (reference curve)
  bench    seconds/epoch for hidden {200,1000} x batch {128,1024}, plus scoring time on 20k / full val_full
  search   Optuna TPE (seed 42, 10 startup trials) + MedianPruner(n_warmup_steps=6), SQLite study, 60 trials
  confirm  top-3 Optuna configs + old config, seeds 42-44, full val_full scored every epoch -> final_config.json
  status   progress of a running/stopped study
  export   winner's 3 seeds on the validation phase: top100 (val_full) and full scores (val15k) .npz + README_scores.json

Run control (long stages): first Ctrl+C / Ctrl+Break finishes the current epoch, saves and exits; the second exits
immediately; a file named STOP in the output folder does the same as the first. Re-running the same command resumes.
Examples:
    python -B mult_vae_tune.py search --device cuda
    python -B mult_vae_tune.py status
"""

from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import hashlib
import json
import math
import os
import pickle
import signal
import statistics
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

import mult_vae_eval as ev
from lightgcn_data import K
from mult_vae import (DATA, Config, MultVAE, beta_at, dense_batch, environment, file_hash, fit_batch, load_weights,
                      memory, toy_data, toy_split, write_json)

HERE = Path(__file__).resolve().parent
TUNING = HERE / "results" / "mult_vae_tuning"
EVAL_BATCH = 512
OLD_PARAMS = {"hidden": 200, "latent": 64, "dropout": 0.5, "batch_size": 512, "learning_rate": 0.001,
              "beta_cap": 0.2, "warmup_epochs": 3, "weight_decay": 0.0}
SPACE = {"hidden": [200, 400, 600, 1000], "latent": [32, 64, 128, 200], "dropout": [0.3, 0.5, 0.6, 0.7, 0.8],
         "beta_cap": [0.05, 0.1, 0.2, 0.3, 0.5], "warmup_epochs": [0, 3, 6, 10],
         "batch_size": [128, 256, 512, 1024], "weight_decay": [0.0, 1e-6, 1e-5]}
LR_RANGE = (3e-4, 3e-3)
MAX_EPOCHS = 60
PATIENCE = 5
SEEDS = (42, 43, 44)
TIE_MARGIN = 0.0005


class Interrupted(Exception):
    pass


def free_ram_mib() -> float:
    """Available physical memory (free + reclaimable cache) in MiB; inf if unknown."""
    if sys.platform != "win32":
        try:
            with open("/proc/meminfo") as handle:
                for line in handle:
                    if line.startswith("MemAvailable"):
                        return int(line.split()[1]) / 1024
        except OSError:
            pass
        return float("inf")
    from ctypes import wintypes

    class MemStatus(ctypes.Structure):
        _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD), ("total", ctypes.c_uint64),
                    ("avail", ctypes.c_uint64), ("total_page", ctypes.c_uint64), ("avail_page", ctypes.c_uint64),
                    ("total_virtual", ctypes.c_uint64), ("avail_virtual", ctypes.c_uint64),
                    ("avail_ext", ctypes.c_uint64)]

    status = MemStatus()
    status.length = ctypes.sizeof(status)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return status.avail / 2**20


# ----------------------------------------------------------------------------- run control
class Control:
    def __init__(self, folder: Path, stop_at: str | None, stop_after_epochs: int | None = None,
                 min_free_mib: float = 250.0):
        self.folder, self.requests, self.epochs_done, self.stop_after_epochs = folder, 0, 0, stop_after_epochs
        self.min_free_mib, self.low_memory = min_free_mib, False
        self.stop_file = folder / "STOP"
        self.deadline = None
        if stop_at:
            hour, minute = map(int, stop_at.split(":"))
            now = dt.datetime.now()
            self.deadline = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
            if self.deadline <= now:
                self.deadline += dt.timedelta(days=1)
        for name in ("SIGINT", "SIGBREAK"):
            if hasattr(signal, name):
                signal.signal(getattr(signal, name), self._signal)
        if self.stop_file.exists():
            self.stop_file.unlink()
            print("Removed a stale STOP file.", flush=True)
        if sys.platform == "win32":            # keep the machine awake while running
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)

    def _signal(self, *_):
        self.requests += 1
        if self.requests >= 2:
            print("\nSecond interrupt: exiting immediately.", flush=True)
            os._exit(130)
        print("\nInterrupt received: finishing the current epoch, saving, then exiting "
              "(press again to exit immediately).", flush=True)

    def epoch_done(self):
        self.epochs_done += 1

    def should_stop(self) -> bool:
        free = free_ram_mib()
        if free < self.min_free_mib:
            if not self.low_memory:
                print(f"LOW MEMORY: only {free:.0f} MiB available (< {self.min_free_mib:.0f}). State is saved; stopping "
                      f"gracefully. Free some RAM and re-run the same command to resume.", flush=True)
            self.low_memory = True
            return True
        if self.requests or self.stop_file.exists():
            return True
        if self.deadline and dt.datetime.now() >= self.deadline:
            return True
        return bool(self.stop_after_epochs and self.epochs_done >= self.stop_after_epochs)


def gpu_busy() -> str | None:
    """Busy = real load from another process (memory > 600 MiB or utilisation > 20%); an idle compute context
    that holds no memory (e.g. a desktop app's on-device model service) does not count."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout.strip().split(",")
        used, util = float(out[0]), float(out[1])
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,name,used_memory", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=20).stdout.strip()
        if used > 600 or util > 20:
            return f"GPU memory {used:.0f} MiB, utilisation {util:.0f}%, processes: {apps or 'none listed'}"
    except Exception:                        # nvidia-smi unavailable -> let torch decide
        return None
    return None

# ----------------------------------------------------------------------------- context
class Ctx:
    def __init__(self, train, cohorts, device, toy=False, counts=None):
        self.train, self.cohorts, self.device, self.toy, self.counts = train, cohorts, device, toy, counts or {}

    @property
    def val_full(self):
        return self.cohorts["val_full"]


def load_ctx(args, device) -> Ctx:
    if args.toy:
        train = toy_data(300, 200, 6)
        full = ev.make_cohort("val_full", train, toy_split(train, np.arange(300), 0))
        cohorts = {"val_full": full, "val_subset20k": ev.subset(full, ev.sample_user_ids(full.user_ids, 100), "s"),
                   "val15k": ev.subset(full, ev.sample_user_ids(full.user_ids, 150), "v15")}
        return Ctx(train, cohorts, device, toy=True)
    started = time.perf_counter()
    train, cohorts, counts = ev.build_val_context()
    print(f"Validation context ready in {time.perf_counter() - started:.0f}s: train users {len(train.user_ids)}, "
          f"items {len(train.item_ids)}, val_full {len(cohorts['val_full'].user_ids)}, "
          f"subset {len(cohorts['val_subset20k'].user_ids)}", flush=True)
    return Ctx(train, cohorts, device, counts=counts)


def make_config(params: dict, seed: int, train_users: int, max_epochs: int = MAX_EPOCHS, patience: int = PATIENCE):
    updates = (train_users + params["batch_size"] - 1) // params["batch_size"]
    return Config(params["hidden"], params["latent"], params["dropout"], params["batch_size"], EVAL_BATCH,
                  params["learning_rate"], params["beta_cap"], params["warmup_epochs"] * updates, max_epochs,
                  patience, seed)


def vram(device) -> float:
    return torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0.0


# ----------------------------------------------------------------------------- resumable training
def _atomic_save(obj, path: Path):
    pending = path.with_name(path.name + ".tmp")
    torch.save(obj, pending)
    pending.replace(path)


def train_run(ctx: Ctx, params: dict, seed: int, folder: Path, select_cohort, ctl: Control, args, label: str,
              on_epoch=None, max_epochs: int = MAX_EPOCHS, patience: int = PATIENCE, fixed_epochs: bool = False):
    """Train one (params, seed) with per-epoch selection scoring; resumes from folder/last.pt.

    on_epoch(epoch, value, history) may raise optuna.TrialPruned. Returns the final trial.json dict.
    """
    train, device = ctx.train, ctx.device
    folder.mkdir(parents=True, exist_ok=True)
    config = make_config(params, seed, len(train.user_ids), max_epochs, patience)
    write_json(folder / "config.json", {"params": params, "seed": seed, "config": asdict(config)})
    torch.manual_seed(seed)                       # BEFORE building the model: initial weights depend on the seed
    model = MultVAE(len(train.item_ids), config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=params["weight_decay"],
                                 foreach=False)
    state = {"epoch": 0, "update": 0, "history": [], "best_value": -1.0, "best_epoch": 0, "stale": 0,
             "fit_seconds_total": 0.0}
    last, best_path = folder / "last.pt", folder / "best.pt"
    if last.exists():
        saved = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        generator = np.random.default_rng()
        generator.bit_generator.state = saved["numpy_state"]
        torch.set_rng_state(saved["torch_cpu_state"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["torch_cuda_state"].cpu(), device)
        state = saved["state"]
        print(f"[{label}] resumed from epoch {state['epoch']}", flush=True)
    else:
        generator = np.random.default_rng(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    log_path = folder / "trial.json"
    user_count = len(train.user_ids)
    stop_reason = "max_epochs"
    if on_epoch and state["history"]:
        on_epoch(None, None, state["history"])           # replay history to the pruner
    for epoch in range(state["epoch"] + 1, max_epochs + 1):
        model.train()
        started = time.perf_counter()
        order = generator.permutation(user_count)
        totals = torch.zeros(3, device=device)
        first_beta = beta_at(state["update"], config.beta_cap, config.warmup_steps)
        batches = range(0, user_count, config.batch_size)
        for offset in tqdm(batches, desc=f"  {label} ep{epoch}", leave=False, disable=None, mininterval=2.0):
            users = order[offset:offset + config.batch_size]
            beta = beta_at(state["update"], config.beta_cap, config.warmup_steps)
            totals += fit_batch(model, optimizer, dense_batch(train, users, device), beta) * len(users)
            state["update"] += 1
        losses = (totals / user_count).cpu().tolist()
        fit_seconds = time.perf_counter() - started
        if not np.isfinite(losses).all():
            write_json(log_path, {**_log(state, params, seed, label), "status": "diverged"})
            raise FloatingPointError(f"non-finite loss in {label} epoch {epoch}")
        eval_started = time.perf_counter()
        value = ev.quick_ndcg([model], train, select_cohort, device, EVAL_BATCH)
        eval_seconds = time.perf_counter() - eval_started
        row = {"epoch": epoch, "value": value, "beta_first": first_beta, "beta_last": beta, "loss": losses[0],
               "reconstruction": losses[1], "kl": losses[2], "fit_seconds": fit_seconds,
               "eval_seconds": eval_seconds, "vram_mib": vram(device)}
        if value > state["best_value"]:
            _atomic_save(model.state_dict(), best_path)
            state.update(best_value=value, best_epoch=epoch, stale=0)
        elif first_beta == config.beta_cap:
            state["stale"] += 1
        state["history"].append(row)
        state["epoch"] = epoch
        state["fit_seconds_total"] += fit_seconds
        _atomic_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "state": state,
                      "numpy_state": generator.bit_generator.state, "torch_cpu_state": torch.get_rng_state(),
                      "torch_cuda_state": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}, last)
        write_json(log_path, {**_log(state, params, seed, label), "status": "running"})
        print(f"{label} ep {epoch:2d} | NDCG@10 {value:.5f} | best {state['best_value']:.5f} @{state['best_epoch']} "
              f"| stale {state['stale']} | beta {beta:.3f} | fit {fit_seconds:.1f}s eval {eval_seconds:.1f}s "
              f"| VRAM {row['vram_mib']:.0f}MiB", flush=True)
        ctl.epoch_done()
        heartbeat(label, epoch, state)
        if on_epoch:
            on_epoch(epoch, value, state["history"])
        if state["stale"] >= patience and not fixed_epochs:
            stop_reason = "patience"
            break
        if ctl.should_stop() and epoch < max_epochs:
            write_json(log_path, {**_log(state, params, seed, label), "status": "interrupted"})
            raise Interrupted(label)
    final = {**_log(state, params, seed, label), "status": "complete", "stop": stop_reason,
             "checkpoint_sha256": file_hash(best_path)}
    write_json(log_path, final)
    return final


def _log(state, params, seed, label):
    return {"label": label, "params": params, "seed": seed, "epochs": state["history"],
            "best_epoch": state["best_epoch"], "best_value": state["best_value"],
            "fit_seconds_total": state["fit_seconds_total"]}


def heartbeat(label, epoch, state):
    write_json(TUNING_OUT["path"] / "heartbeat.json",
               {"time": dt.datetime.now().isoformat(timespec="seconds"), "label": label, "epoch": epoch,
                "best_value": state["best_value"], "best_epoch": state["best_epoch"]})


TUNING_OUT = {"path": TUNING}


def full_val_metrics(ctx: Ctx, params, seed, best_path: Path, label="main"):
    config = make_config(params, seed, len(ctx.train.user_ids))
    model = load_weights(best_path, len(ctx.train.item_ids), config, ctx.device)
    metrics, _, _ = ev.evaluate([model], ctx.train, ctx.val_full, ctx.device, label, EVAL_BATCH)
    return metrics


# ----------------------------------------------------------------------------- search
def import_optuna():
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    return optuna


def search(args, ctx: Ctx, ctl: Control):
    optuna = import_optuna()
    out = args.out
    db = out / "optuna.db"
    sampler_path = out / "sampler.pkl"
    sampler = pickle.loads(sampler_path.read_bytes()) if sampler_path.exists() else \
        optuna.samplers.TPESampler(seed=42, n_startup_trials=10)
    study = optuna.create_study(study_name="mult_vae", storage=f"sqlite:///{db.as_posix()}", direction="maximize",
                                sampler=sampler, pruner=optuna.pruners.MedianPruner(n_warmup_steps=6),
                                load_if_exists=True)
    states = optuna.trial.TrialState
    if not study.trials:
        study.enqueue_trial({**OLD_PARAMS}, user_attrs={"note": "old config"})
    for t in list(study.trials):                      # crash / interrupt recovery
        if t.state == states.RUNNING:
            study.tell(t.number, state=states.FAIL)
    for t in study.trials:
        folder = t.user_attrs.get("folder")
        if t.state == states.FAIL and folder and (out / folder / "trial.json").exists():
            log_path = out / folder / "trial.json"
            log = json.loads(log_path.read_text(encoding="utf-8"))
            if log.get("status") in ("running", "interrupted"):      # not finished, not diverged: resume it
                write_json(log_path, {**log, "status": "requeued"})
                study.enqueue_trial(t.params, user_attrs={"resume_folder": folder})
                print(f"Re-queued trial {t.number} ({folder}) to resume.", flush=True)
    errors = 0
    done = lambda: sum(t.state in (states.COMPLETE, states.PRUNED) for t in study.trials)
    outer = tqdm(total=args.trials, initial=done(), desc="trials", disable=None, mininterval=5.0)
    while done() < args.trials and not ctl.should_stop():
        trial = study.ask()
        params = {name: trial.suggest_categorical(name, choices) for name, choices in SPACE.items() if name != "warmup_epochs"}
        params["warmup_epochs"] = trial.suggest_categorical("warmup_epochs", SPACE["warmup_epochs"])
        params["learning_rate"] = trial.suggest_float("learning_rate", *LR_RANGE, log=True)
        sampler_path.write_bytes(pickle.dumps(study.sampler))     # after the draws: resume keeps the RNG in step
        folder_name = trial.user_attrs.get("resume_folder")
        if not folder_name:
            folder_name = f"trial_{len([p for p in out.glob('trial_*') if p.is_dir()]):03d}"
        set_attr(study, trial.number, "folder", folder_name)
        folder = out / folder_name
        label = f"[{done() + 1}/{args.trials}] {folder_name}"
        print(f"=== {label} params {json.dumps(params)}", flush=True)

        def on_epoch(epoch, value, history):
            if epoch is None:                              # replay
                for row in history:
                    trial.report(row["value"], row["epoch"])
                return
            trial.report(value, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        try:
            result = train_run(ctx, params, 42, folder, ctx.cohorts["val_subset20k"], ctl, args, folder_name, on_epoch,
                               args.max_epochs, args.patience)
        except Interrupted:
            study.tell(trial, state=states.FAIL)
            break
        except optuna.TrialPruned:
            log = json.loads((folder / "trial.json").read_text(encoding="utf-8"))
            write_json(folder / "trial.json", {**log, "status": "pruned"})
            study.tell(trial, state=states.PRUNED)
            outer.update(1)
            print(f"{label} PRUNED at epoch {log['epochs'][-1]['epoch']}", flush=True)
            continue
        except Exception as error:                          # diverged / OOM
            errors += 1
            print(f"{label} FAILED: {error!r}", flush=True)
            log_path = folder / "trial.json"
            if log_path.exists():
                log = json.loads(log_path.read_text(encoding="utf-8"))
                write_json(log_path, {**log, "status": "error", "error": repr(error)})
            study.tell(trial, state=states.FAIL)
            if errors > 5:
                raise
            continue
        full = full_val_metrics(ctx, params, 42, folder / "best.pt")
        result.update(val_full=full, subset_best=result["best_value"])
        write_json(folder / "trial.json", result)
        set_attr(study, trial.number, "metrics", full)
        set_attr(study, trial.number, "best_epoch", result["best_epoch"])
        set_attr(study, trial.number, "subset_ndcg", result["best_value"])
        study.tell(trial, full["ndcg_at_10"])
        outer.update(1)
        best = max(t.value for t in study.trials if t.state == states.COMPLETE)
        print(f"{label} DONE val_full NDCG@10 {full['ndcg_at_10']:.5f} (subset {result['best_value']:.5f}, best epoch "
              f"{result['best_epoch']}) | study best {best:.5f}", flush=True)
    outer.close()
    sampler_path.write_bytes(pickle.dumps(study.sampler))
    print(f"search stopped: {done()}/{args.trials} trials finished.", flush=True)


def set_attr(study, number, key, value):
    storage = study._storage
    storage.set_trial_user_attr(storage.get_trial_id_from_study_id_trial_number(study._study_id, number), key, value)


def completed(study, optuna):
    return sorted((t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE),
                  key=lambda t: -t.value)


def status(args):
    optuna = import_optuna()
    out = args.out
    if not (out / "optuna.db").exists():
        print("No study yet.")
        return
    study = optuna.load_study(study_name="mult_vae", storage=f"sqlite:///{(out / 'optuna.db').as_posix()}")
    states = optuna.trial.TrialState
    counts = {state.name: sum(t.state == state for t in study.trials) for state in states}
    print("trials:", counts)
    finished = completed(study, optuna)
    for t in finished[:5]:
        print(f"  trial {t.number:3d} val_full NDCG@10 {t.value:.5f} epoch {t.user_attrs.get('best_epoch')} {t.params}")
    seconds = [row["fit_seconds"] for p in out.glob("trial_*/trial.json")
               for row in json.loads(p.read_text(encoding="utf-8"))["epochs"]]
    if seconds:
        print(f"seconds/epoch (median over {len(seconds)} epochs): {statistics.median(seconds):.1f}")
    beat = out / "heartbeat.json"
    if beat.exists():
        info = json.loads(beat.read_text(encoding="utf-8"))
        age = (dt.datetime.now() - dt.datetime.fromisoformat(info["time"])).total_seconds()
        print(f"last epoch: {info['label']} ep {info['epoch']} best {info['best_value']:.5f} "
              f"({age / 60:.1f} min ago -> {'RUNNING' if age < 600 else 'not running'})")


# ----------------------------------------------------------------------------- stage0 / bench
def stage0(args, ctx, ctl):
    out = args.out / "stage0_old_config"
    result = train_run(ctx, OLD_PARAMS, 42, out, ctx.val_full, ctl, args, "stage0", None, 40, 10**6, fixed_epochs=True)
    write_json(args.out / "stage0_summary.json", {"best_epoch": result["best_epoch"], "best_val_full_ndcg": result["best_value"],
                                                  "curve": [(r["epoch"], r["value"]) for r in result["epochs"]]})
    print(f"stage0 done: best epoch {result['best_epoch']} NDCG@10 {result['best_value']:.5f}", flush=True)


def bench(args, ctx, ctl):
    device, train = ctx.device, ctx.train
    rows = []
    for hidden in (200, 1000):
        for batch in (128, 1024):
            params = {**OLD_PARAMS, "hidden": hidden, "batch_size": batch}
            config = make_config(params, 42, len(train.user_ids))
            torch.manual_seed(42)
            model = MultVAE(len(train.item_ids), config).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, foreach=False)
            generator = np.random.default_rng(42)
            order = generator.permutation(len(train.user_ids))
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            warm, timed = 10, args.bench_steps
            for step in range(warm + timed):
                if step == warm:
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    started = time.perf_counter()
                users = order[step * batch:(step + 1) * batch]
                fit_batch(model, optimizer, dense_batch(train, users, device), 0.2)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            per_step = (time.perf_counter() - started) / timed
            steps = (len(train.user_ids) + batch - 1) // batch
            rows.append({"hidden": hidden, "batch": batch, "seconds_per_step": per_step, "steps_per_epoch": steps,
                         "epoch_seconds": per_step * steps, "vram_mib": vram(device)})
            print(f"bench hidden {hidden} batch {batch}: {per_step * 1000:.1f} ms/step -> "
                  f"{per_step * steps:.1f} s/epoch, VRAM {vram(device):.0f} MiB", flush=True)
            del model, optimizer
    config = make_config(OLD_PARAMS, 42, len(train.user_ids))
    model = MultVAE(len(train.item_ids), config).to(device)
    timings = {}
    for name in ("val_subset20k", "val_full"):
        started = time.perf_counter()
        ev.quick_ndcg([model], train, ctx.cohorts[name], device, EVAL_BATCH)
        timings[f"ndcg_only_{name}_seconds"] = time.perf_counter() - started
    started = time.perf_counter()
    ev.evaluate([model], train, ctx.val_full, device, "main", EVAL_BATCH)
    timings["all_metrics_val_full_seconds"] = time.perf_counter() - started
    print("scoring seconds:", json.dumps(timings), flush=True)
    write_json(args.out / "bench.json", {"training": rows, "scoring": timings, "bench_steps": args.bench_steps,
                                         "environment": environment(device)})


# ----------------------------------------------------------------------------- confirm
def config_label(index: int, name: str) -> str:
    return f"{index:02d}_{name}"


def confirm(args, ctx, ctl):
    optuna = import_optuna()
    out, folder = args.out, args.out / "confirm"
    study = optuna.load_study(study_name="mult_vae", storage=f"sqlite:///{(out / 'optuna.db').as_posix()}")
    pool, seen = [], set()
    for t in completed(study, optuna):
        key = json.dumps(t.params, sort_keys=True)
        if key not in seen and t.params != {**OLD_PARAMS}:
            seen.add(key)
            pool.append((f"optuna_trial_{t.user_attrs['folder'][-3:]}", {**t.params}))
        if len(pool) == args.top:
            break
    candidates = pool + [("old_config", {**OLD_PARAMS})]
    write_json(out / "confirm_candidates.json", {name: params for name, params in candidates})
    summary = {}
    for name, params in candidates:
        runs = {}
        for seed in args.seeds:
            run_folder = folder / name / f"seed_{seed}"
            result_path = run_folder / "trial.json"
            if result_path.exists() and json.loads(result_path.read_text(encoding="utf-8")).get("status") == "complete":
                runs[seed] = json.loads(result_path.read_text(encoding="utf-8"))
                continue
            if ctl.should_stop():
                print("confirm stopped.", flush=True)
                return
            try:
                runs[seed] = train_run(ctx, params, seed, run_folder, ctx.val_full, ctl, args, f"{name}/s{seed}",
                                       None, args.max_epochs, args.patience)
            except Interrupted:
                print("confirm interrupted; rerun to resume.", flush=True)
                return
        epoch_cost = statistics.mean(r["fit_seconds_total"] / len(r["epochs"]) for r in runs.values())
        median_epoch = int(statistics.median(r["best_epoch"] for r in runs.values()))
        summary[name] = {"params": params, "best_epochs": {s: r["best_epoch"] for s, r in runs.items()},
                         "ndcg_by_seed": {s: r["best_value"] for s, r in runs.items()},
                         "mean_ndcg": statistics.mean(r["best_value"] for r in runs.values()),
                         "std_ndcg": statistics.pstdev(r["best_value"] for r in runs.values()),
                         "median_best_epoch": median_epoch, "seconds_per_epoch": epoch_cost,
                         "cost_seconds": median_epoch * epoch_cost}
        print(f"confirm {name}: mean val_full NDCG@10 {summary[name]['mean_ndcg']:.5f} "
              f"(+-{summary[name]['std_ndcg']:.5f}), median best epoch {median_epoch}", flush=True)
    top = max(item["mean_ndcg"] for item in summary.values())
    near = [(item["cost_seconds"], name) for name, item in summary.items() if item["mean_ndcg"] >= top - TIE_MARGIN]
    winner = min(near)[1] if len(near) > 1 else max(summary, key=lambda n: summary[n]["mean_ndcg"])
    write_json(folder / "summary.json", {"winner": winner, "tie_margin": TIE_MARGIN, "candidates": summary})
    freeze(args, ctx, winner, summary[winner])


def freeze(args, ctx, winner, item):
    out = args.out
    final_path = out / "final_config.json"
    if final_path.exists():
        raise FileExistsError(f"{final_path} already exists; it is frozen.")
    checkpoints = {}
    for seed in item["best_epochs"]:
        path = out / "confirm" / winner / f"seed_{seed}" / "best.pt"
        checkpoints[str(seed)] = file_hash(path)
    content = {
        "winner": winner, "params": item["params"], "final_epochs": item["median_best_epoch"],
        "selection": "max mean val_full NDCG@10 over seeds 42-44 (ties within 0.0005 -> cheaper config)",
        "confirm_mean_val_full_ndcg": item["mean_ndcg"], "confirm_std_val_full_ndcg": item["std_ndcg"],
        "confirm_best_epochs": item["best_epochs"], "seeds_final": [42, 43, 44, 45, 46],
        "max_epochs": args.max_epochs, "patience": args.patience, "eval_batch_size": EVAL_BATCH,
        "hashes": {"dataset_sha256": ev.file_hash(DATA) if not ctx.toy else "toy",
                   "val_full_user_sha256": ev.cohort_sha(ctx.train, ctx.val_full.user_rows),
                   "catalog_sha256": hashlib.sha256(ctx.train.item_ids.astype("<i8").tobytes()).hexdigest(),
                   "confirm_checkpoints_sha256": checkpoints},
        "frozen_at": dt.datetime.now().isoformat(timespec="seconds")}
    content["config_sha256"] = hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()
    write_json(final_path, content)
    log = {"final_config_file_sha256": file_hash(final_path), "config_sha256": content["config_sha256"],
           "frozen_at": content["frozen_at"], "test_opened": False}
    write_json(out / "freeze_log.json", log)
    print(f"final_config.json frozen. sha256 {log['final_config_file_sha256']} (winner {winner}, "
          f"{content['final_epochs']} epochs)", flush=True)


# ----------------------------------------------------------------------------- export (validation phase)
def readme_scores(path: Path, extra: dict):
    base = {
        "arrays": {"user_ids": "int64 user ids, ascending, rows of every other array",
                   "item_ids": "int64 catalog film ids; column j of `scores` is item_ids[j]",
                   "top100_ids": "int64 (U,100) film ids, best first (tie-break: score, train count, smaller id)",
                   "top100_scores": "float32 (U,100) scores of top100_ids (raw logits; z-score for *_zavg files)",
                   "scores": "float32 (U,N) full catalog scores, films in the user's history = -inf"},
        "seed_average": "zavg = mean over seeds of per-user z-scores computed over the NON-seen films "
                        "((logit - mean) / std); seen films stay -inf",
        "val15k_sampling_code": ev.SAMPLING_CODE,
        "val15k_call": "sample_user_ids(val_full_user_ids, 15000, seed=42)",
        "val_subset20k_call": "sample_user_ids(val_full_user_ids, 20000, seed=42)  (per-epoch pruning subset)",
        "scoring": "full catalog ranking, seen films excluded, eval batch size 512, model in eval mode"}
    write_json(path, {**base, **extra})


def export_val(args, ctx, ctl):
    out = args.out
    final = json.loads((out / "final_config.json").read_text(encoding="utf-8"))
    params, device, train = final["params"], ctx.device, ctx.train
    folder = out / "export_val"
    folder.mkdir(exist_ok=True)
    models = []
    for seed in (42, 43, 44):
        config = make_config(params, seed, len(train.user_ids))
        models.append(load_weights(out / "confirm" / final["winner"] / f"seed_{seed}" / "best.pt",
                                   len(train.item_ids), config, device))
    hashes = {}
    jobs = [(f"seed{seed}", [model]) for seed, model in zip((42, 43, 44), models)] + [("zavg", models)]
    for tag, group in jobs:
        if (folder / f"val15k_scores_{tag}.npz").exists():
            print(f"skip {tag}: already exported", flush=True)
            continue
        if ctl.should_stop():
            print("export stopped (stop request or low memory); re-run to continue.", flush=True)
            return
        top_rows, top_scores, _, _ = ev.score_cohort(group, train, ctx.val_full.user_rows, device, EVAL_BATCH)
        hashes[f"val_full_top100_{tag}.npz"] = ev.export_npz(folder / f"val_full_top100_{tag}.npz", train,
                                                              ctx.val_full.user_rows, top_rows, top_scores)
        v15 = ctx.cohorts["val15k"]
        temp = folder / f"_scores_{tag}.npy"
        sink = ev.scores_memmap(temp, len(v15.user_rows), len(train.item_ids))
        top_rows, top_scores, _, _ = ev.score_cohort(group, train, v15.user_rows, device, EVAL_BATCH, scores_sink=sink)
        sink.flush()
        hashes[f"val15k_scores_{tag}.npz"] = ev.export_npz(folder / f"val15k_scores_{tag}.npz", train, v15.user_rows,
                                                            top_rows, top_scores, sink)
        del sink
        temp.unlink()
        print(f"exported {tag}", flush=True)
    if (folder / "README_scores.json").exists():
        raise FileExistsError("README_scores.json already exists; export_val is write-once.")
    for tag, _ in jobs:                                  # hashes of files exported in an earlier (interrupted) run
        for name in (f"val_full_top100_{tag}.npz", f"val15k_scores_{tag}.npz"):
            hashes.setdefault(name, file_hash(folder / name))
    readme_scores(folder / "README_scores.json",
                  {"phase": "validation", "winner": final["winner"], "params": params,
                   "final_config_sha256": final["config_sha256"],
                   "val_full_users": len(ctx.val_full.user_ids),
                   "val15k_users": len(ctx.cohorts["val15k"].user_ids),
                   "val15k_user_ids_sha256": ev.cohort_sha(train, ctx.cohorts["val15k"].user_rows),
                   "val_full_user_ids_sha256": ev.cohort_sha(train, ctx.val_full.user_rows),
                   "files_sha256": hashes})
    print("export_val done.", flush=True)


# ----------------------------------------------------------------------------- main
def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("check", "stage0", "bench", "search", "confirm", "status", "export"))
    parser.add_argument("--out", type=Path, default=TUNING)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--trials", type=int, default=60)
    parser.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--top", type=int, default=3)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--bench-steps", type=int, default=100)
    parser.add_argument("--stop-at", help="HH:MM local time; stop gracefully at the end of the epoch after it")
    parser.add_argument("--stop-after-epochs", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--toy", action="store_true", help="synthetic data for the smoke test")
    parser.add_argument("--force-gpu", action="store_true")
    parser.add_argument("--min-free-mib", type=float, default=250.0, help="stop gracefully if available RAM drops below")
    args = parser.parse_args()
    args.out = args.out.resolve()
    if not args.out.is_relative_to(HERE / "results"):
        parser.error("--out must be inside prototype-kion/results")
    return args


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    TUNING_OUT["path"] = args.out
    if args.stage == "status":
        status(args)
        return
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; use --device cpu.")
        busy = None if args.force_gpu else gpu_busy()
        if busy:
            raise SystemExit(f"GPU is busy ({busy}). Not starting; use --device cpu or --force-gpu.")
    torch.use_deterministic_algorithms(True)
    ctl = Control(args.out, args.stop_at, args.stop_after_epochs, args.min_free_mib)
    ctx = load_ctx(args, device)
    started = time.perf_counter()
    if args.stage == "check":
        metrics, per_user, top = ev.evaluate([MultVAE(len(ctx.train.item_ids), make_config(OLD_PARAMS, 42, 300)).to(device)],
                                             ctx.train, ctx.val_full, device)
        print("check ok:", json.dumps(metrics))
    elif args.stage == "stage0":
        stage0(args, ctx, ctl)
    elif args.stage == "bench":
        bench(args, ctx, ctl)
    elif args.stage == "search":
        search(args, ctx, ctl)
    elif args.stage == "confirm":
        confirm(args, ctx, ctl)
    elif args.stage == "export":
        export_val(args, ctx, ctl)
    print(f"{args.stage} finished in {(time.perf_counter() - started) / 60:.1f} min", flush=True)
    if args.stage in ("stage0", "search", "confirm", "export") and ctl.should_stop():
        print("Stopped early on request / low memory -> exit code 3 (a chained run halts here).", flush=True)
        sys.exit(3)


if __name__ == "__main__":
    main()
