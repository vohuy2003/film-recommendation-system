"""Co-watch ItemKNN with a NumPy-only serving path."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from ranking_core import rank_items


@dataclass(frozen=True)
class KNNConfig:
    neighbors: int
    shrink: float


@dataclass(frozen=True)
class ItemKNN:
    item_ids: np.ndarray
    indptr: np.ndarray
    neighbor_ids: np.ndarray
    scores: np.ndarray
    _neighbor_rows: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        arrays = (self.item_ids, self.indptr, self.neighbor_ids, self.scores)
        if any(array.ndim != 1 for array in arrays):
            raise ValueError("ItemKNN arrays must be one-dimensional")
        if self.item_ids.size and np.any(self.item_ids[1:] <= self.item_ids[:-1]):
            raise ValueError("item_ids must be strictly increasing")
        if (
            self.indptr.size != self.item_ids.size + 1
            or self.indptr[0] != 0
            or self.indptr[-1] != self.neighbor_ids.size
            or np.any(self.indptr[1:] < self.indptr[:-1])
            or self.neighbor_ids.shape != self.scores.shape
        ):
            raise ValueError("Invalid ItemKNN row offsets or neighbor arrays")
        if any(array.dtype.kind not in "iu" for array in arrays[:3]):
            raise ValueError("Item IDs and row offsets must be integers")
        if not np.all(np.isfinite(self.scores) & (self.scores > 0)):
            raise ValueError("Similarities must be finite and positive")
        neighbor_rows = np.searchsorted(self.item_ids, self.neighbor_ids)
        if (neighbor_rows >= self.item_ids.size).any() or not np.array_equal(
            self.item_ids[neighbor_rows], self.neighbor_ids
        ):
            raise ValueError("Neighbor IDs must belong to the catalog")
        object.__setattr__(self, "_neighbor_rows", neighbor_rows)

    @classmethod
    def load(cls, path: Path) -> ItemKNN:
        with np.load(path, allow_pickle=False) as archive:
            return cls(*(archive[key] for key in ("item_ids", "indptr", "neighbor_ids", "scores")))

    def save(self, path: Path) -> None:
        with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as temporary:
            temporary_path = Path(temporary.name)
        try:
            np.savez_compressed(
                temporary_path,
                item_ids=self.item_ids,
                indptr=self.indptr,
                neighbor_ids=self.neighbor_ids,
                scores=self.scores,
            )
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)

    def score_history(self, watched_ids: Iterable[int]) -> np.ndarray:
        """Sum retained similarities from distinct known seed IDs, aligned to item_ids."""
        history = np.asarray(sorted(set(watched_ids)), dtype=np.int64)
        rows = np.searchsorted(self.item_ids, history)
        in_range = rows < self.item_ids.size
        rows = rows[in_range]
        scores = np.zeros(self.item_ids.size, dtype=np.float32)
        for row in rows[self.item_ids[rows] == history[in_range]]:
            start, stop = self.indptr[row : row + 2]
            scores[self._neighbor_rows[start:stop]] += self.scores[start:stop]
        return scores


def fit_itemknn(
    user_ids: np.ndarray,
    watched_item_ids: np.ndarray,
    item_ids: np.ndarray,
    configs: tuple[KNNConfig, ...],
    *,
    min_co_watch: int = 2,
    block_size: int = 192,
) -> dict[KNNConfig, ItemKNN]:
    """Fit each config from binary user/item pairs with blocked sparse co-counts.

    Similarity is cosine times co_count / (co_count + shrink). The row for
    each seed stores its strongest neighbors in ranking order.
    """
    from scipy.sparse import csr_matrix

    if min_co_watch < 1 or block_size < 1 or any(
        config.neighbors < 1 or config.shrink < 0 or not np.isfinite(config.shrink)
        for config in configs
    ):
        raise ValueError("Invalid ItemKNN training configuration")
    watched_item_ids = np.asarray(watched_item_ids)
    if watched_item_ids.ndim != 1 or watched_item_ids.shape != np.shape(user_ids):
        raise ValueError("Expected aligned one-dimensional user and item IDs")
    item_ids = np.asarray(item_ids, dtype=np.int64)
    if not item_ids.size or np.any(item_ids[1:] <= item_ids[:-1]):
        raise ValueError("Expected a nonempty sorted catalog of distinct IDs")
    item_rows = np.searchsorted(item_ids, watched_item_ids)
    if (item_rows >= item_ids.size).any() or not np.array_equal(item_ids[item_rows], watched_item_ids):
        raise ValueError("Every training item must appear in the catalog")
    _, user_rows = np.unique(user_ids, return_inverse=True)
    matrix = csr_matrix(
        (np.ones(user_rows.size, dtype=np.int32), (user_rows, item_rows)),
        shape=(int(user_rows.max()) + 1 if user_rows.size else 0, item_ids.size),
    )
    matrix.data.fill(1)
    del user_rows, item_rows
    transposed = matrix.T.tocsr()
    norm = np.sqrt(np.diff(transposed.indptr).astype(np.float32))
    neighborhoods = {config: ([], [], [0]) for config in configs}
    for start in range(0, item_ids.size, block_size):
        counts = transposed[start : start + block_size] @ matrix
        score_by_column = np.empty(item_ids.size, dtype=np.float32)
        for local, row in enumerate(range(start, min(start + block_size, item_ids.size))):
            left, right = counts.indptr[local : local + 2]
            columns, co_counts = counts.indices[left:right], counts.data[left:right]
            keep = (columns != row) & (co_counts >= min_co_watch)
            columns, co_counts = columns[keep], co_counts[keep].astype(np.float32)
            cosine = co_counts / (norm[row] * norm[columns])
            for config, (neighbors, similarities, indptr) in neighborhoods.items():
                scores = cosine * (co_counts / (co_counts + config.shrink))
                chosen = rank_items(item_ids[columns], scores, limit=config.neighbors)
                score_by_column[columns] = scores
                neighbors.append(chosen)
                similarities.append(score_by_column[np.searchsorted(item_ids, chosen)])
                indptr.append(indptr[-1] + chosen.size)
    return {
        config: ItemKNN(item_ids, np.asarray(indptr), np.concatenate(neighbors), np.concatenate(similarities))
        for config, (neighbors, similarities, indptr) in neighborhoods.items()
    }
