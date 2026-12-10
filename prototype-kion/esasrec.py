"""eSASRec (RecTools SASRecModel + LiGRLayers + sampled softmax) on Kion FILMS, scored with the
project's own ranking (ranking_core.rank_items) and metric code (mult_vae.watch_metrics).

The network, item net, data preparator, negative sampler and loss functions are RecTools'.
Only the optimisation loop is ours (instead of a Lightning Trainer) so that we control
progress bars, per-epoch checkpoints with RNG state, auto-resume, Ctrl+C and --stop-at.

Environment: .venv-rectools (see requirements-rectools.txt).

Stages:
    python -B prototype-kion/esasrec.py check
    python -B prototype-kion/esasrec.py smoke
    python -B prototype-kion/esasrec.py status
    python -B prototype-kion/esasrec.py train --out prototype-kion/results/esasrec/<run> [options]

Training behaviour (train / smoke):
  * tqdm bars: queue/epoch level (outer) and step level (inner); one summary line per epoch
    with validation NDCG@10, best epoch and peak VRAM.
  * <out>/last.pt is written after every epoch (weights, optimizer, RNG states, history) and a run
    resumes from it automatically when started again with the same --out and config.
  * First Ctrl+C (or Ctrl+Break): finish the current epoch, validate, save, exit cleanly.
    Second Ctrl+C: exit immediately (last completed epoch is on disk).
  * --stop-at HH:MM: do not start an epoch that is expected to end after HH:MM; if HH:MM passes
    inside an epoch, that partial epoch is dropped and the run exits (resume restarts it).
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import datetime as dt
import json
import logging
import platform
import random
import signal
import sys
import time
import warnings
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results" / "esasrec"
K = 10


# --------------------------------------------------------------------------------------------- config

@dataclass(frozen=True)
class JobConfig:
    n_factors: int = 256
    n_blocks: int = 2
    n_heads: int = 2
    dropout_rate: float = 0.1
    session_max_len: int = 50
    lr: float = 1e-3
    batch_size: int = 128
    loss: str = "sampled_softmax"
    n_negatives: int = 256
    gbce_t: float = 0.2
    layers: str = "ligr"                 # "ligr" (eSASRec) or "sasrec"
    use_key_padding_mask: bool = True
    train_min_user_interactions: int = 2
    epochs: int = 1
    max_steps_per_epoch: int | None = None   # None = full epoch (debug/smoke only otherwise)
    seed: int = 42
    cutoff: str = "selection"            # sequence_data cutoff name
    validate: bool = True                # score val cohort after every epoch
    select_cohort: str = "val3k"
    eval_batch_size: int = 512
    # "matmul_gather": pos/neg logits = gather(session @ all_items.T) -- same values as RecTools'
    # item_embs[candidates] @ session, without materialising [B, L, 1+n_neg, d] (1.7 GB at
    # B=128, L=50, 257 candidates, d=256, which spills a 4 GB GPU). "rectools": stock module.
    similarity: str = "matmul_gather"
    patience: int | None = None          # early stop after N epochs without select_cohort improvement
    log_cohorts: str = ""                # extra cohorts scored every epoch, comma separated
    item_features: bool = False          # add CatFeaturesItemNet with static items_en metadata
    min_watched_pct: float | None = None  # drop input events below this watched_pct (labels/seen unchanged)


ESASREC = JobConfig()


def model_kwargs(config: JobConfig) -> dict:
    from rectools.models.nn.item_net import CatFeaturesItemNet, IdEmbeddingsItemNet
    from rectools.models.nn.transformers.ligr import LiGRLayers
    from rectools.models.nn.transformers.sasrec import SASRecTransformerLayers

    layers = {"ligr": LiGRLayers, "sasrec": SASRecTransformerLayers}[config.layers]
    item_nets = (IdEmbeddingsItemNet, CatFeaturesItemNet) if config.item_features else (IdEmbeddingsItemNet,)
    return dict(n_factors=config.n_factors, n_blocks=config.n_blocks, n_heads=config.n_heads,
                dropout_rate=config.dropout_rate, session_max_len=config.session_max_len, lr=config.lr,
                batch_size=config.batch_size, loss=config.loss, n_negatives=config.n_negatives,
                gbce_t=config.gbce_t, transformer_layers_type=layers,
                use_key_padding_mask=config.use_key_padding_mask,
                train_min_user_interactions=config.train_min_user_interactions,
                item_net_block_types=item_nets, data_preparator_type=full_catalog_preparator(),
                similarity_module_type=similarity_module(config.similarity),
                epochs=config.epochs, deterministic=True, verbose=0, dataloader_num_workers=0)


_SIMILARITY = None


def similarity_module(name: str):
    from rectools.models.nn.transformers.similarity import DistanceSimilarityModule
    if name == "rectools":
        return DistanceSimilarityModule
    if name != "matmul_gather":
        raise ValueError(name)
    global _SIMILARITY
    if _SIMILARITY is None:
        class MatmulGatherSimilarityModule(DistanceSimilarityModule):
            """Same logits as DistanceSimilarityModule._get_pos_neg_logits, computed as one GEMM
            over the catalog followed by a gather (memory O(B*L*N) instead of O(B*L*C*d))."""

            def _get_pos_neg_logits(self, session_embs, item_embs, candidate_item_ids):
                full = session_embs @ item_embs.T                      # [B, L, n_items]
                return torch.gather(full, -1, candidate_item_ids)      # [B, L, n_candidates]

        MatmulGatherSimilarityModule.__module__ = __name__
        _SIMILARITY = MatmulGatherSimilarityModule
    return _SIMILARITY


_PREPARATOR = None


def full_catalog_preparator():
    """SASRecDataPreparator whose item map is the WHOLE train catalog (Mult-VAE catalog).

    RecTools builds the model item map only from the filtered training sequences (users with >= 2
    films, last session_max_len + 1 events). Films outside that window would get no embedding and
    could not be scored. We append them (sorted by id) so every catalog film has an embedding;
    they are trained only as uniformly sampled negatives.
    """
    global _PREPARATOR
    if _PREPARATOR is not None:
        return _PREPARATOR
    from rectools.dataset import Dataset
    from rectools.models.nn.transformers.sasrec import SASRecDataPreparator

    from rectools.dataset.features import DenseFeatures, SparseFeatures
    from scipy import sparse

    class FullCatalogSASRecDataPreparator(SASRecDataPreparator):
        n_added_items = 0
        catalog: np.ndarray | None = None    # set by Model; default = items of the given dataset

        def process_dataset_train(self, dataset):
            super().process_dataset_train(dataset)
            source = self.catalog if self.catalog is not None else dataset.item_id_map.external_ids
            catalog = pd.Index(np.sort(np.asarray(source).astype(np.int64)))
            known = pd.Index(self.item_id_map.external_ids[self.n_item_extra_tokens:].astype(np.int64))
            missing = catalog[~catalog.isin(known)].to_numpy()
            self.n_added_items = len(missing)
            if len(missing):
                item_id_map = self.item_id_map.add_ids(missing)
                features = self.train_dataset.item_features
                if features is not None:
                    # rows for appended items: their dataset features if present, else empty
                    in_dataset = pd.Index(dataset.item_id_map.external_ids.astype(np.int64))
                    width = features.values.shape[1]
                    if isinstance(features, SparseFeatures):
                        rows = []
                        for item in missing:
                            if item in in_dataset:
                                internal = dataset.item_id_map.convert_to_internal([item])
                                rows.append(dataset.item_features.take(internal).values)
                            else:
                                rows.append(sparse.csr_matrix((1, width), dtype=features.values.dtype))
                        values = sparse.vstack([features.values, *rows], format="csr")
                        features = SparseFeatures(values, features.names)
                    else:
                        raise NotImplementedError("dense item features")
                self.train_dataset = Dataset(self.train_dataset.user_id_map, item_id_map,
                                             self.train_dataset.interactions, item_features=features)
                self.item_id_map = item_id_map
                self._init_extra_token_ids()

    FullCatalogSASRecDataPreparator.__module__ = __name__
    _PREPARATOR = FullCatalogSASRecDataPreparator
    return _PREPARATOR


# ------------------------------------------------------------------------------------- environment

def set_determinism(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def quiet_lightning() -> None:
    import pytorch_lightning  # noqa: F401  (import first: it sets its own logger levels)
    for name in ("pytorch_lightning", "lightning", "lightning.pytorch", "lightning_fabric"):
        logging.getLogger(name).setLevel(logging.ERROR)
    warnings.filterwarnings("ignore", message=".*does not have many workers.*")
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message=".*Pydantic serializer warnings.*")


def versions() -> dict:
    import pytorch_lightning
    import rectools
    import tqdm
    info = {"python": platform.python_version(), "executable": sys.executable, "numpy": np.__version__,
            "pandas": pd.__version__, "torch": str(torch.__version__), "torch_cuda": torch.version.cuda,
            "rectools": rectools.__version__, "pytorch_lightning": pytorch_lightning.__version__,
            "tqdm": tqdm.__version__, "os": platform.platform(), "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "gpu_total_mib": (torch.cuda.get_device_properties(0).total_memory / 2**20
                              if torch.cuda.is_available() else None),
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}
    return info


def write_json(path: Path, value) -> None:
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + "\n", encoding="utf-8")
    pending.replace(path)


def mib(value: int) -> float:
    return round(value / 2**20, 1)


# ------------------------------------------------------------------------------------ stop control

class StopControl:
    """First Ctrl+C/Ctrl+Break: stop after the current epoch. Second: exit immediately."""

    def __init__(self, stop_at: dt.datetime | None = None, stop_after_epochs: int | None = None,
                 stop_file: Path | None = None):
        self.stop_file = stop_file
        self.stop_at = stop_at
        self.stop_after_epochs = stop_after_epochs
        self.requested = False
        self.reason: str | None = None
        self.epochs_done_this_process = 0
        signal.signal(signal.SIGINT, self._handler)
        if hasattr(signal, "SIGBREAK"):
            signal.signal(signal.SIGBREAK, self._handler)

    def _handler(self, signum, frame):
        if self.requested:
            print("\n[stop] second interrupt: exiting immediately (last finished epoch is saved).", flush=True)
            os._exit(130)
        self.requested = True
        self.reason = "interrupt"
        print("\n[stop] interrupt received: finishing this epoch, then saving and exiting. "
              "Press Ctrl+C again to exit immediately.", flush=True)

    def deadline_passed(self) -> bool:
        return self.stop_at is not None and dt.datetime.now() >= self.stop_at

    def stop_file_present(self) -> bool:
        """A STOP file acts like a first Ctrl+C (checked at epoch boundaries)."""
        if self.stop_file is not None and self.stop_file.exists() and not self.requested:
            self.requested, self.reason = True, f"stop file {self.stop_file.name}"
        return self.requested

    def may_start_epoch(self, expected_seconds: float | None) -> bool:
        if self.requested or self.stop_file_present():
            return False
        if self.stop_after_epochs is not None and self.epochs_done_this_process >= self.stop_after_epochs:
            self.requested, self.reason = True, f"stop_after_epochs={self.stop_after_epochs}"
            return False
        if self.stop_at is not None:
            expected_end = dt.datetime.now() + dt.timedelta(seconds=expected_seconds or 0)
            if expected_end > self.stop_at:
                self.requested, self.reason = True, f"stop_at {self.stop_at:%Y-%m-%d %H:%M}"
                return False
        return True


def parse_stop_at(text: str | None) -> dt.datetime | None:
    if not text:
        return None
    hour, minute = map(int, text.split(":"))
    now = dt.datetime.now()
    target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    return target if target > now else target + dt.timedelta(days=1)


# ------------------------------------------------------------------------------------- data/model

class Prepared:
    """Data for one cutoff: sequence data, rectools dataset, time-ordered histories for scoring."""

    def __init__(self, cutoff: str, frame: pd.DataFrame | None = None, item_features: bool = False,
                 min_watched_pct: float | None = None, data=None):
        import sequence_data
        started = time.perf_counter()
        self.data = data if data is not None else sequence_data.load(cutoff, frame)
        train = self.data.train
        events = self.data.events
        users, counts = np.unique(events.user_id.to_numpy(np.int64), return_counts=True)
        if not (np.array_equal(users, train.user_ids) and np.array_equal(counts, train.user_counts)):
            raise AssertionError("Sequence users differ from Mult-VAE TrainData.")
        self.input_filter = None
        if min_watched_pct is not None:
            # Drop low-watched_pct events from model inputs (training sequences and scoring histories).
            # Users left with nothing keep their full history. Seen-filtering and labels are unchanged.
            keep = events.watched_pct.to_numpy() >= min_watched_pct
            any_kept = pd.Series(keep).groupby(events.user_id.to_numpy()).transform("any").to_numpy()
            keep |= ~any_kept
            events = events.loc[keep]
            self.input_filter = {"min_watched_pct": min_watched_pct, "events_kept": int(keep.sum()),
                                 "events_dropped": int((~keep).sum()),
                                 "users_fallback_full_history": int(pd.Series(~any_kept).groupby(
                                     self.data.events.user_id.to_numpy()).any().sum())}
        self.dataset = sequence_data.build_dataset(self.data, events if min_watched_pct is not None else None,
                                                   item_features)
        # events are sorted by (user, time, row): one block per user in train.user_ids order.
        users, counts = np.unique(events.user_id.to_numpy(np.int64), return_counts=True)
        assert np.array_equal(users, train.user_ids)
        self.seq_items = np.searchsorted(train.item_ids, events.item_id.to_numpy(np.int64))
        self.seq_indptr = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
        self.item_features, self.min_watched_pct = item_features, min_watched_pct
        self.seconds = time.perf_counter() - started


class Model:
    """RecTools SASRecModel (built, not fitted by Lightning) plus our optimizer."""

    def __init__(self, config: JobConfig, prepared: Prepared, device: torch.device):
        from rectools.models import SASRecModel
        set_determinism(config.seed)
        self.config = config
        self.device = device
        if (config.item_features, config.min_watched_pct) != (prepared.item_features, prepared.min_watched_pct):
            raise ValueError("Prepared data does not match item_features / min_watched_pct of the config.")
        self.rt = SASRecModel(**model_kwargs(config))
        self.rt.data_preparator.catalog = prepared.data.train.item_ids   # full Mult-VAE catalog
        self.rt._build_model_from_dataset(prepared.dataset)        # RecTools preparator + torch model
        self.lm = self.rt.lightning_model
        self.net = self.lm.torch_model
        self.lm._xavier_normal_init()                               # what on_train_start does
        self.net.to(device)
        self.optimizer = self.lm.configure_optimizers()             # Adam(lr, betas=(0.9, 0.98))
        prep = self.rt.data_preparator
        self.item_map_external = prep.item_id_map.external_ids
        catalog = prepared.data.train.item_ids
        self.catalog_internal = prep.item_id_map.convert_to_internal(catalog)
        self.n_added_items = prep.n_added_items
        self.train_users = prep.train_dataset.user_id_map.size
        self.train_loader = prep.get_dataloader_train()
        self.steps_per_epoch = len(self.train_loader)
        if config.max_steps_per_epoch:
            self.steps_per_epoch = min(self.steps_per_epoch, config.max_steps_per_epoch)
        self.n_parameters = sum(p.numel() for p in self.net.parameters())

    def train_step(self, batch: dict) -> torch.Tensor:
        batch = {key: value.to(self.device, non_blocking=True) for key, value in batch.items()}
        self.optimizer.zero_grad(set_to_none=True)
        logits = self.lm.get_batch_logits(batch)
        loss = self.lm.loss_calculator(logits, batch["y"], batch["yw"])
        loss.backward()
        self.optimizer.step()
        return loss.detach()

    def history_batch(self, prepared: Prepared, rows: np.ndarray) -> np.ndarray:
        """Model input for scoring: last session_max_len train films (time order), left-padded with 0."""
        L = self.config.session_max_len
        x = np.zeros((len(rows), L), dtype=np.int64)
        for i, row in enumerate(rows):
            seq = prepared.seq_items[prepared.seq_indptr[row]:prepared.seq_indptr[row + 1]][-L:]
            x[i, L - len(seq):] = self.catalog_internal[seq]
        return x

    @torch.inference_mode()
    def score_batches(self, prepared: Prepared, user_rows: np.ndarray, batch_size: int):
        """Yield (start, rows, scores[len(rows), catalog]) raw model scores in train.item_ids order."""
        self.net.eval()
        try:
            item_embs = self.net.item_model.get_all_embeddings()
            catalog_embs = self.net.similarity_module.item_tower_forward(item_embs)[
                torch.as_tensor(self.catalog_internal, device=self.device)]           # [catalog, d]
            for start in range(0, len(user_rows), batch_size):
                rows = user_rows[start:start + batch_size]
                x = self.history_batch(prepared, rows)
                batch = {"x": torch.from_numpy(x).to(self.device)}
                session = self.net.encode_sessions(batch, item_embs)[:, -1, :]
                session = self.net.similarity_module.session_tower_forward(session)
                scores = (session @ catalog_embs.T).float().cpu().numpy()
                if not np.isfinite(scores).all():
                    raise RuntimeError("Non-finite scores.")
                yield start, rows, scores
        finally:
            self.net.train()

    def top10(self, prepared: Prepared, user_rows: np.ndarray, batch_size: int, progress=None,
              transform=None, limit: int = K) -> np.ndarray:
        """Top-`limit` film ids per user via ranking_core.rank_items (exclude seen, tie_break=item_counts).
        transform(scores, rows) -> scores is an optional score post-processing (e.g. popularity blend)."""
        train = prepared.data.train
        out = np.empty((len(user_rows), limit), dtype=np.int64)
        for start, rows, scores in self.score_batches(prepared, user_rows, batch_size):
            if transform is not None:
                scores = transform(scores, rows)
            out[start:start + len(rows)] = rank_rows(train, rows, scores, limit)
            if progress is not None:
                progress.update(len(rows))
        return out

    def evaluate(self, prepared: Prepared, cohort: str, batch_size: int, progress_bar: bool = True,
                 transform=None) -> dict:
        from tqdm import tqdm
        split = prepared.data.cohorts[cohort]
        started = time.perf_counter()
        with tqdm(total=len(split.user_rows), desc=f"score {cohort}", unit="user", leave=False,
                  position=1, dynamic_ncols=True, disable=not progress_bar) as bar:
            ranks = self.top10(prepared, split.user_rows, batch_size, bar, transform)
        result = extended_metrics(prepared.data.train, split, ranks)
        result.update(cohort=cohort, seconds=round(time.perf_counter() - started, 2))
        return result

    # ---- checkpoint
    def state(self, epoch: int, history: list, best: dict | None) -> dict:
        return {"config": asdict(self.config), "epoch": epoch, "model": self.net.state_dict(),
                "optimizer": self.optimizer.state_dict(), "history": history, "best": best,
                "item_map_external": [str(v) for v in self.item_map_external],
                "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                        "torch": torch.get_rng_state(),
                        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}}

    def load(self, checkpoint: dict) -> None:
        if checkpoint["item_map_external"] != [str(v) for v in self.item_map_external]:
            raise ValueError("Checkpoint item map differs from the current data.")
        self.net.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        rng = checkpoint["rng"]
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"])
        if rng["cuda"] is not None:
            torch.cuda.set_rng_state_all(rng["cuda"])


def save_atomic(obj, path: Path) -> None:
    pending = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, pending)
    pending.replace(path)


def seen_ids(train, row) -> np.ndarray:
    return train.item_ids[train.item_rows[train.user_indptr[row]:train.user_indptr[row + 1]]]


def rank_rows(train, rows: np.ndarray, scores: np.ndarray, limit: int = K) -> np.ndarray:
    """ranking_core.rank_items per user: exclude the user's < cutoff films, tie_break = train item_counts."""
    from ranking_core import rank_items
    out = np.empty((len(rows), limit), dtype=np.int64)
    for i, row in enumerate(rows):
        ranked = rank_items(train.item_ids, scores[i], exclude=seen_ids(train, row), limit=limit,
                            tie_break=train.item_counts)
        if len(ranked) != limit:
            raise ValueError("Fewer eligible films than the ranking limit.")
        out[i] = ranked
    return out


def extended_metrics(train, split, ranks: np.ndarray) -> dict:
    """mult_vae_trainval.metrics (NDCG@10, recall old / min-K, precision) + MAP@10, HitRate@10,
    Coverage@10 (distinct recommended / catalog), Novelty@10 (mean -log2 training popularity share).
    Labels = cohort watch sets minus seen (= all window films in the phase catalog not in history).
    Also returns per-user NDCG@10 aligned with split.user_rows (for paired comparisons)."""
    from mult_vae_trainval import DISCOUNTS, metrics as base_metrics
    labels = [set(train.item_ids[sorted(t - set(train.item_rows[train.user_indptr[r]:train.user_indptr[r + 1]]
                                                .tolist()))].tolist())
              for r, t in zip(split.user_rows, split.watch, strict=True)]
    base = base_metrics(ranks, labels)
    per_user_ndcg = np.full(len(labels), np.nan)
    ap = np.full(len(labels), np.nan)
    ranks_positions = np.arange(1, K + 1)
    for i, (ranked, truth) in enumerate(zip(ranks[:, :K], labels)):
        if not truth:
            continue
        hits = np.isin(ranked, tuple(truth)).astype(np.float64)
        denominator = min(K, len(truth))
        per_user_ndcg[i] = hits @ DISCOUNTS / DISCOUNTS[:denominator].sum()
        ap[i] = (np.cumsum(hits) / ranks_positions * hits).sum() / denominator
    share = train.item_counts / train.item_counts.sum()
    positions = np.searchsorted(train.item_ids, ranks[:, :K])
    return {"users": base["users"], "ndcg_at_10": base["ndcg_at_10"],
            "recall_at_10_old": base["recall_at_10_old"], "recall_at_10_min_k": base["recall_at_10_min_k"],
            "recall_at_10": base["recall_at_10_old"], "precision_at_10": base["precision_at_10"],
            "map_at_10": float(np.nanmean(ap)), "hit_rate_at_10": base["users_with_hit"] / base["users"],
            "coverage_at_10": len(np.unique(ranks[:, :K])) / len(train.item_ids),
            "novelty_at_10": float(np.mean(-np.log2(share[positions]))),
            "per_user_ndcg": per_user_ndcg}


# ----------------------------------------------------------------------------------------- train

def early_stopped(config: JobConfig, history: list, best: dict | None) -> bool:
    return bool(config.patience and history and best and history[-1]["epoch"] - best["epoch"] >= config.patience)


def run_job(name: str, config: JobConfig, prepared: Prepared, out: Path, control: StopControl,
            queue_bar=None, device: torch.device | None = None) -> dict:
    """Train with per-epoch checkpoints; resumes from out/last.pt. Returns the job state dict."""
    from tqdm import tqdm
    device = device or torch.device("cuda")
    out.mkdir(parents=True, exist_ok=True)
    state_path, last_path = out / "state.json", out / "last.pt"
    model = Model(config, prepared, device)
    history, best, start_epoch = [], None, 1
    resumed_from = None
    if last_path.exists():
        checkpoint = torch.load(last_path, map_location="cpu", weights_only=False)
        if checkpoint["config"] != asdict(config):
            raise ValueError(f"{last_path} was written with a different config; use a new --out.")
        model.load(checkpoint)
        history, best, start_epoch = checkpoint["history"], checkpoint["best"], checkpoint["epoch"] + 1
        resumed_from = checkpoint["epoch"]
        print(f"[{name}] resumed from epoch {resumed_from}", flush=True)
        if queue_bar is not None:
            queue_bar.update(resumed_from)
    state = {"name": name, "config": asdict(config), "status": "running", "epoch": start_epoch - 1,
             "epochs": config.epochs, "steps_per_epoch": model.steps_per_epoch,
             "full_steps_per_epoch": len(model.train_loader), "train_sequences": model.train_users,
             "model_items": int(len(model.item_map_external)), "items_added_outside_train_window": model.n_added_items,
             "parameters": model.n_parameters, "history": history, "best": best, "resumed_from": resumed_from,
             "pid": os.getpid(), "updated": dt.datetime.now().isoformat(timespec="seconds")}
    write_json(state_path, state)

    model.net.train()
    stop_reason = None
    for epoch in range(start_epoch, config.epochs + 1):
        if early_stopped(config, history, best):
            break
        expected = np.median([h["fit_seconds"] + h.get("val_seconds", 0) for h in history]) if history else None
        if not control.may_start_epoch(expected):
            stop_reason = control.reason
            break
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        total, steps, abandoned = torch.zeros((), device=device), 0, False
        with tqdm(total=model.steps_per_epoch, desc=f"{name} ep {epoch}/{config.epochs}", unit="step",
                  leave=False, position=1, dynamic_ncols=True, mininterval=1.0) as bar:
            for batch in model.train_loader:
                total += model.train_step(batch)
                steps += 1
                bar.update(1)
                if steps % 50 == 0:
                    bar.set_postfix(loss=f"{(total / steps).item():.4f}")
                    if control.deadline_passed():
                        abandoned = True
                        break
                if steps >= model.steps_per_epoch:
                    break
        if abandoned:
            stop_reason = f"stop_at {control.stop_at:%H:%M} passed inside epoch {epoch} (partial epoch dropped)"
            break
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        fit_seconds = time.perf_counter() - started
        loss = (total / steps).item()
        if not np.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at epoch {epoch}.")
        row = {"epoch": epoch, "steps": steps, "loss": loss, "fit_seconds": round(fit_seconds, 2),
               "seconds_per_step": fit_seconds / steps}
        if device.type == "cuda":
            row["train_peak_reserved_mib"] = mib(torch.cuda.max_memory_reserved(device))
            row["train_peak_allocated_mib"] = mib(torch.cuda.max_memory_allocated(device))
        if config.validate:
            cohorts = [config.select_cohort] + [c for c in config.log_cohorts.split(",")
                                                if c and c != config.select_cohort]
            results = {c: model.evaluate(prepared, c, config.eval_batch_size) for c in cohorts}
            result = results[config.select_cohort]
            row.update(val_cohort=result["cohort"], val_ndcg_at_10=result["ndcg_at_10"],
                       val_recall_at_10=result["recall_at_10"],
                       val_seconds=round(sum(r["seconds"] for r in results.values()), 2),
                       val={c: {k: v for k, v in r.items() if k != "per_user_ndcg"} for c, r in results.items()})
            if best is None or result["ndcg_at_10"] > best["val_ndcg_at_10"]:
                best = {"epoch": epoch, "val_ndcg_at_10": result["ndcg_at_10"],
                        "val_recall_at_10": result["recall_at_10"], "val": row["val"]}
                save_atomic({"config": asdict(config), "epoch": epoch, "model": model.net.state_dict(),
                             "item_map_external": [str(v) for v in model.item_map_external]}, out / "best.pt")
                pending = out / "best_per_user_ndcg.tmp.npz"
                train = prepared.data.train
                np.savez(pending, epoch=epoch, **{f"{c}_user_ids": train.user_ids[prepared.data.cohorts[c].user_rows]
                                                  for c in results},
                         **{f"{c}_ndcg": r["per_user_ndcg"] for c, r in results.items()})
                pending.replace(out / "best_per_user_ndcg.npz")
        if device.type == "cuda":
            row["peak_reserved_mib"] = mib(torch.cuda.max_memory_reserved(device))
        history.append(row)
        control.epochs_done_this_process += 1
        save_atomic(model.state(epoch, history, best), last_path)
        state.update(epoch=epoch, history=history, best=best, updated=dt.datetime.now().isoformat(timespec="seconds"))
        write_json(state_path, state)
        write_json(out / "epochs.json", {"name": name, "config": asdict(config), "best": best, "epochs": history})
        val_text = (" ".join(f"{c} NDCG@10 {r['ndcg_at_10']:.5f}" for c, r in row["val"].items()) +
                    f" (recall {row['val_recall_at_10']:.4f}) | "
                    f"best epoch {best['epoch']} ({best['val_ndcg_at_10']:.5f}) | " if config.validate else "")
        vram = f"VRAM peak {row.get('peak_reserved_mib', 0):.0f} MiB | " if device.type == "cuda" else ""
        message = (f"[{name}] epoch {epoch}/{config.epochs} | loss {loss:.4f} | {val_text}{vram}"
                   f"fit {fit_seconds:.0f}s ({steps} steps, {fit_seconds / steps * 1000:.0f} ms/step)")
        (queue_bar.write if queue_bar is not None else print)(message)
        if queue_bar is not None:
            queue_bar.update(1)
        if early_stopped(config, history, best):
            break
        if control.requested or control.stop_file_present():
            stop_reason = control.reason or "stop file"
            break
    early = early_stopped(config, history, best)
    finished = bool(history) and (history[-1]["epoch"] == config.epochs or early)
    if early:
        stop_reason = None
    state.update(status="complete" if finished else "stopped", stop_reason=stop_reason,
                 early_stopped=early, updated=dt.datetime.now().isoformat(timespec="seconds"))
    write_json(state_path, state)
    if stop_reason:
        print(f"[{name}] stopped cleanly: {stop_reason}. Run again with the same --out to resume.", flush=True)
    state["_model"] = model
    return state


# ---------------------------------------------------------------------------------------- stages

def stage_check() -> dict:
    quiet_lightning()
    info = versions()
    from rectools.models import SASRecModel
    from rectools.models.nn.transformers.ligr import LiGRLayers
    from rectools.models.nn.transformers.lightning import TransformerLightningModule
    losses = {loss: TransformerLightningModule.requires_negatives(loss) for loss in
              ("softmax", "sampled_softmax", "gBCE", "BCE")}
    assert all(value is not None for value in losses.values()), losses
    info["imports"] = {"SASRecModel": SASRecModel.__module__, "LiGRLayers": LiGRLayers.__module__,
                       "losses_requires_negatives": losses}
    # Tiny end-to-end check: toy sequences -> full-catalog preparator -> 3 steps -> scores.
    from rectools import Columns
    from rectools.dataset import Dataset
    rng = np.random.default_rng(0)
    rows = [(u, i, pd.Timestamp("2021-08-01") + pd.Timedelta(seconds=s))
            for u in range(40) for s, i in enumerate(rng.choice(30, size=int(rng.integers(1, 8)), replace=False))]
    frame = pd.DataFrame(rows, columns=[Columns.User, Columns.Item, Columns.Datetime])
    frame[Columns.Weight] = 1.0
    frame.loc[len(frame)] = [999, 77, pd.Timestamp("2021-08-01"), 1.0]   # item only in a 1-event user
    dataset = Dataset.construct(frame)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for loss in ("sampled_softmax", "gBCE", "softmax"):
        config = replace(ESASREC, n_factors=16, n_negatives=5, session_max_len=5, batch_size=8, loss=loss)
        set_determinism(0)
        model = SASRecModel(**model_kwargs(config))
        model._build_model_from_dataset(dataset)
        prep = model.data_preparator
        assert set(map(str, prep.get_known_item_ids())) == set(map(str, dataset.item_id_map.external_ids)), \
            "full-catalog preparator lost items"
        net = model.lightning_model.torch_model.to(device)
        opt = model.lightning_model.configure_optimizers()
        for _, batch in zip(range(3), prep.get_dataloader_train()):
            batch = {k: v.to(device) for k, v in batch.items()}
            opt.zero_grad()
            value = model.lightning_model.loss_calculator(model.lightning_model.get_batch_logits(batch),
                                                          batch["y"], batch["yw"])
            value.backward()
            opt.step()
        assert torch.isfinite(value)
        info.setdefault("toy_losses", {})[loss] = value.item()
    info["toy_added_items"] = int(prep.n_added_items)
    # matmul_gather similarity == RecTools similarity (values and gradients).
    gen = torch.Generator().manual_seed(1)
    session = torch.randn(4, 6, 32, generator=gen, dtype=torch.float64, requires_grad=True)
    items = torch.randn(50, 32, generator=gen, dtype=torch.float64, requires_grad=True)
    cands = torch.randint(1, 50, (4, 6, 9), generator=gen)
    grads = []
    for name in ("rectools", "matmul_gather"):
        logits = similarity_module(name)()(session, items, cands)
        session.grad = items.grad = None
        (logits.sin().sum()).backward()
        grads.append((logits.detach().clone(), session.grad.clone(), items.grad.clone()))
    assert all(torch.allclose(a, b, rtol=1e-12, atol=1e-12) for a, b in zip(*grads)), "similarity mismatch"
    info["matmul_gather_equals_rectools"] = True
    print(json.dumps(info, indent=2, default=str))
    return info


def stage_status(root: Path) -> None:
    states = sorted(root.rglob("state.json"))
    if not states:
        print(f"No runs under {root}")
        return
    for path in states:
        state = json.loads(path.read_text(encoding="utf-8"))
        history = state.get("history") or []
        last = history[-1] if history else {}
        best = state.get("best") or {}
        sec = np.median([h["fit_seconds"] for h in history]) if history else None
        remaining = (state["epochs"] - state["epoch"]) * (sec + (last.get("val_seconds") or 0)) if sec else None
        print(f"{path.parent.relative_to(root)}: {state['status']} epoch {state['epoch']}/{state['epochs']}"
              f" | last val NDCG@10 {last.get('val_ndcg_at_10')} | best {best.get('val_ndcg_at_10')} @ "
              f"{best.get('epoch')} | {sec and round(sec)} s/epoch"
              f" | ETA {remaining and str(dt.timedelta(seconds=int(remaining)))} | updated {state['updated']}"
              f"{' | ' + state['stop_reason'] if state.get('stop_reason') else ''}")


def compare_weights(a: Path, b: Path) -> bool:
    left = torch.load(a, map_location="cpu", weights_only=False)["model"]
    right = torch.load(b, map_location="cpu", weights_only=False)["model"]
    return left.keys() == right.keys() and all(torch.equal(left[k], right[k]) for k in left)


def stage_smoke(args) -> None:
    from tqdm import tqdm
    quiet_lightning()
    out = RESULTS / "smoke"
    report_path = out / "run.json"
    if report_path.exists():
        raise FileExistsError(f"{report_path} exists; smoke results are not overwritten.")
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    started = time.perf_counter()
    report = {"stage": "smoke", "started": dt.datetime.now().isoformat(timespec="seconds"),
              "versions": versions(), "notes": []}
    prepared = Prepared("selection")
    report["data"] = {**prepared.data.counts, "prepare_seconds": round(prepared.seconds, 1)}
    write_json(out / "run.partial.json", report)
    control = StopControl(parse_stop_at(args.stop_at))
    parts = args.parts

    jobs_total = 0
    with tqdm(total=len(parts), desc="smoke queue", unit="job", position=0, dynamic_ncols=True) as queue:
        # A) eSASRec, sampled softmax, exactly one full epoch, then both validation cohorts.
        if "esasrec" in parts:
            config = replace(ESASREC, epochs=1)
            state = run_job("esasrec_1ep", config, prepared, out / "esasrec_1ep", control, None, device)
            model = state.pop("_model")
            full = model.evaluate(prepared, "val_full", config.eval_batch_size)
            report["esasrec_1ep"] = {
                "config": asdict(config), "status": state["status"], "history": state["history"],
                "train_sequences": state["train_sequences"], "model_items": state["model_items"],
                "items_added_outside_train_window": state["items_added_outside_train_window"],
                "parameters": state["parameters"], "full_steps_per_epoch": state["full_steps_per_epoch"],
                "val_full": {k: v for k, v in full.items() if k != "per_user_ndcg"}}
            del model
            torch.cuda.empty_cache()
            write_json(out / "run.partial.json", report)
            queue.update(1)
            if control.requested:
                report["notes"].append(f"stopped early: {control.reason}")
        # B) full softmax, ~300 steps: VRAM and speed only.
        if "softmax" in parts and not control.requested:
            config = replace(ESASREC, loss="softmax", epochs=1, max_steps_per_epoch=args.softmax_steps,
                             validate=False)
            try:
                state = run_job("softmax_300", config, prepared, out / "softmax_300", control, None, device)
                state.pop("_model")
                report["softmax_300"] = {"config": asdict(config), "history": state["history"]}
            except torch.OutOfMemoryError as error:
                report["softmax_300"] = {"config": asdict(config), "error": f"CUDA OOM: {error}"[:500]}
            torch.cuda.empty_cache()
            write_json(out / "run.partial.json", report)
            queue.update(1)
        # C) resume: 3 short epochs uninterrupted vs (stop after 1 epoch -> resume) must give identical weights.
        if "resume" in parts and not control.requested:
            config = replace(ESASREC, epochs=3, max_steps_per_epoch=args.resume_steps)
            straight = run_job("resume_ref", config, prepared, out / "resume_ref", StopControl(), None, device)
            straight.pop("_model")
            first = run_job("resume_test", config, prepared, out / "resume_test",
                            StopControl(stop_after_epochs=1), None, device)
            first.pop("_model")
            second = run_job("resume_test", config, prepared, out / "resume_test", StopControl(), None, device)
            second.pop("_model")
            control = StopControl(parse_stop_at(args.stop_at))   # restore the main handler
            same = compare_weights(out / "resume_ref" / "last.pt", out / "resume_test" / "last.pt")
            same_ndcg = [h["val_ndcg_at_10"] for h in straight["history"]] == \
                        [h["val_ndcg_at_10"] for h in second["history"]]
            report["resume"] = {"config": asdict(config), "first_run_status": first["status"],
                                "first_run_stop_reason": first.get("stop_reason"),
                                "resumed_from": second["resumed_from"], "final_status": second["status"],
                                "weights_identical_to_uninterrupted": same,
                                "val_ndcg_identical_to_uninterrupted": same_ndcg,
                                "ref_history": straight["history"], "resumed_history": second["history"]}
            write_json(out / "run.partial.json", report)
            queue.update(1)
    for probe in ("probe", "probe_gather"):     # earlier 200-step probes (stock vs matmul_gather similarity)
        path = out / probe / "state.json"
        if path.exists():
            probe_state = json.loads(path.read_text(encoding="utf-8"))
            report[probe] = {"config": probe_state["config"], "history": [
                {k: v for k, v in h.items() if k != "val_watch"} for h in probe_state["history"]]}
    report["total_seconds"] = round(time.perf_counter() - started, 1)
    report["finished"] = dt.datetime.now().isoformat(timespec="seconds")
    write_json(report_path, report)
    (out / "run.partial.json").unlink()
    print(json.dumps({k: v for k, v in report.items() if k not in ("versions",)}, indent=1, default=str)[:6000])


def stage_audit(args) -> None:
    """Leakage audit for validation scoring (selection cutoff)."""
    import sequence_data
    from mult_vae import watch_metrics
    from ranking_core import rank_items
    quiet_lightning()
    out = RESULTS / "smoke" / "leakage_audit.json"
    if out.exists():
        raise FileExistsError(out)
    cutoff = pd.Timestamp(sequence_data.CUTOFFS["selection"])
    frame = sequence_data.read_films()
    prepared = Prepared("selection", frame)
    data, train = prepared.data, prepared.data.train
    report = {"cutoff": str(cutoff.date())}

    # (3) offsets never cross a day (hence never the cutoff); order matches (date, original row).
    ev = data.events
    same_day = (ev.datetime.dt.normalize() == ev.last_watch_dt).all()
    report["offsets"] = {"max_offset_seconds": int((ev.datetime - ev.last_watch_dt).dt.total_seconds().max()),
                         "all_offsets_within_same_day": bool(same_day),
                         "max_event_datetime": str(ev.datetime.max()), "max_event_date": str(ev.last_watch_dt.max())}
    assert same_day and ev.datetime.max() < cutoff

    # Model-side datasets: the RecTools dataset and the preparator's train dataset.
    device = torch.device(args.device or "cpu")
    checkpoint_path = RESULTS / "smoke" / "esasrec_1ep" / "best.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = JobConfig(**checkpoint["config"])
    model = Model(config, prepared, device)
    model.net.load_state_dict(checkpoint["model"])
    raw = prepared.dataset.get_raw_interactions()
    prep_train = model.rt.data_preparator.train_dataset.get_raw_interactions()
    report["datasets"] = {"rectools_dataset_max_datetime": str(raw["datetime"].max()),
                          "preparator_train_max_datetime": str(prep_train["datetime"].max())}
    assert raw["datetime"].max() < cutoff and prep_train["datetime"].max() < cutoff

    # (1) The actual scoring tensors: map every non-pad input back to (user, film) and look up its real date
    #     in the FULL film log (all periods). Every one must be dated before the cutoff.
    dates = frame.set_index(["user_id", "item_id"]).last_watch_dt
    assert dates.index.is_unique
    internal_to_catalog = {int(i): c for c, i in enumerate(model.catalog_internal)}
    event_items = ev.item_id.to_numpy()
    checked = {}
    for cohort in ("val3k", "val_full"):
        split = data.cohorts[cohort]
        n_inputs, latest = 0, pd.Timestamp.min
        for start in range(0, len(split.user_rows), 4096):
            rows = split.user_rows[start:start + 4096]
            x = model.history_batch(prepared, rows)
            users = np.repeat(train.user_ids[rows], x.shape[1]).reshape(x.shape)
            mask = x != 0
            films = train.item_ids[[internal_to_catalog[int(v)] for v in x[mask]]]
            looked = dates.reindex(pd.MultiIndex.from_arrays([users[mask], films]))
            assert not looked.isna().any(), "scoring input not found in the film log"
            n_inputs += int(mask.sum())
            latest = max(latest, looked.max())
            # input = last <= L films of the < cutoff history, exactly
            offsets = np.concatenate(([0], np.cumsum(mask.sum(1))))
            for i, row in enumerate(rows):
                hist = event_items[train.user_indptr[row]:train.user_indptr[row + 1]][-config.session_max_len:]
                assert np.array_equal(films[offsets[i]:offsets[i + 1]], hist)
        # (2) labels exclude seen films; seen = exactly the < cutoff history
        overlap = sum(len(t & set(train.item_rows[train.user_indptr[r]:train.user_indptr[r + 1]].tolist()))
                      for r, t in zip(split.user_rows, split.watch))
        checked[cohort] = {"users": len(split.user_rows), "scoring_inputs_checked": n_inputs,
                           "latest_input_date": str(latest), "label_seen_overlap": overlap}
        assert latest < cutoff and overlap == 0
    report["scoring_inputs"] = checked

    # (2) Re-score Mult-VAE's saved validation top-10 with this scorer.
    with np.load(HERE / "results" / "mult_vae" / "kion" / "validation_top10.npz") as saved:
        split = data.cohorts["val3k"]
        assert np.array_equal(saved["user_ids"], train.user_ids[split.user_rows])
        mv = watch_metrics(train, split, saved["recommendations"])["3+"]
    report["mult_vae_val3k_rescored"] = {"ndcg_at_10": mv["ndcg_at_10"], "recall_at_10": mv["recall_at_10"],
                                         "expected_ndcg_at_10": 0.10631086455058562}
    assert abs(mv["ndcg_at_10"] - 0.10631086455058562) < 1e-12

    # (4) Popular-7-days baseline with the same ranking/metric code.
    pop = {}
    for cohort in ("val3k", "val_full"):
        split = data.cohorts[cohort]
        ranks = np.stack([rank_items(train.item_ids, data.pop7.astype(np.float64),
                                     exclude=train.item_ids[train.item_rows[train.user_indptr[r]:train.user_indptr[r + 1]]],
                                     limit=K, tie_break=train.item_counts) for r in split.user_rows])
        metrics = watch_metrics(train, split, ranks)["3+"]
        pop[cohort] = {"ndcg_at_10": metrics["ndcg_at_10"], "recall_at_10": metrics["recall_at_10"]}
    report["pop7"] = pop

    # Re-score the saved 1-epoch checkpoint (reproducibility of the reported number).
    result = model.evaluate(prepared, "val3k", config.eval_batch_size, progress_bar=False)
    report["esasrec_1ep_rescored_val3k"] = {"device": str(device), "ndcg_at_10": result["ndcg_at_10"],
                                            "recall_at_10": result["recall_at_10"],
                                            "logged_ndcg_at_10": checkpoint_ndcg(RESULTS / "smoke" / "esasrec_1ep")}
    write_json(out, report)
    print(json.dumps(report, indent=2, default=str))


def checkpoint_ndcg(folder: Path):
    state = json.loads((folder / "state.json").read_text(encoding="utf-8"))
    return state["best"]["val_ndcg_at_10"]


def stage_train(args) -> None:
    from tqdm import tqdm
    quiet_lightning()
    out = args.out.resolve()
    if not out.is_relative_to(RESULTS.resolve()):
        raise SystemExit(f"--out must be inside {RESULTS}")
    overrides = {f.name: getattr(args, f.name) for f in fields(JobConfig)
                 if getattr(args, f.name, None) is not None}
    config = replace(ESASREC, **overrides)
    if config.cutoff != "selection" and config.validate:
        raise SystemExit("Validation scoring needs the selection cutoff (final cutoff has no val cohort).")
    control = StopControl(parse_stop_at(args.stop_at), args.stop_after_epochs)
    prepared = Prepared(config.cutoff)
    with tqdm(total=config.epochs, desc=out.name, unit="epoch", position=0, dynamic_ncols=True) as queue:
        state = run_job(out.name, config, prepared, out, control, queue)
    state.pop("_model")
    print(f"[{out.name}] {state['status']} at epoch {state['epoch']}; best {state['best']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("check", "smoke", "status", "train", "audit"))
    parser.add_argument("--device", help="audit: cpu or cuda (default cpu)")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--stop-at", help="HH:MM local time")
    parser.add_argument("--stop-after-epochs", type=int, help="graceful stop after N epochs in this process")
    parser.add_argument("--parts", nargs="+", default=["esasrec", "softmax", "resume"])
    parser.add_argument("--softmax-steps", type=int, default=300)
    parser.add_argument("--resume-steps", type=int, default=60)
    for f in fields(JobConfig):
        kind = {"int": int, "float": float, "str": str, "bool": lambda v: v.lower() in ("1", "true", "yes"),
                "int | None": int, "float | None": float}[str(f.type)]
        parser.add_argument("--" + f.name.replace("_", "-"), dest=f.name, type=kind)
    args = parser.parse_args()
    sys.path.insert(0, str(HERE))
    if args.stage == "check":
        stage_check()
    elif args.stage == "status":
        stage_status(RESULTS)
    elif args.stage == "smoke":
        stage_smoke(args)
    elif args.stage == "audit":
        stage_audit(args)
    else:
        if args.out is None:
            parser.error("train needs --out")
        stage_train(args)


if __name__ == "__main__":
    main()
