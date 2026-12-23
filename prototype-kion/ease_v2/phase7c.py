"""Phase 7c: choose the 3rd ('diverse') locked config by validation only: which candidate adds most to a z-score average of
Mult-VAE (val15k, 3-seed z-avg export) + EASE-best?  Equal weights; NDCG@10 on val15k (seed-42 sample, same users as Mult-VAE file)."""
import json, sys, zipfile, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from threadpoolctl import threadpool_limits
import core, engine as E, runner as R, pipeline as PL, phase6 as P6
import mult_vae_eval as ev
from data import OUT, load_fold, read_films

MVF = OUT.parent / "mult_vae_tuning" / "export_val" / "val15k_scores_zavg.npz"
cur = json.load(open(OUT / "current_best.json"))
B = cur["base"]
CANDS = {
    "future_only": {"base": B, "future": dict(cur["future"], mix=1.0)},
    "old_hist_weighted": {"base": {"h": 14, "wmin": 0.1, "train": False, "hist": True, "lam_abs": 2000.0, "lam_rel": 6.9}, "future": None},
    "window30": {"base": {"h": None, "wmin": 0.0, "win": 30, "train": True, "hist": False, "lam_abs": 642.808, "lam_rel": 5.0}, "future": None},
    "binary_ease": {"base": {"h": None, "wmin": 0.0, "train": False, "hist": False, "lam_abs": 2000.0, "lam_rel": 6.9}, "future": None},
}
BEST = {"base": B, "future": cur["future"]}


def z_chunks(spec, fold, pairs, rows, tag):
    mat = PL.materialize(spec, fold, pairs, tag, lam_mode="abs")
    for start, S in E.dense_chunks(mat["w"], fold, mat["H"], rows, chunk=1500):
        fin = np.isfinite(S)
        yield start, P6.normalise(S, "z"), fin


def mv_reader(path, chunk=1500):
    with zipfile.ZipFile(path) as z:
        ids = np.load(z.open("item_ids.npy")); users = np.load(z.open("user_ids.npy"))
        f = z.open("scores.npy")
        ver = np.lib.format.read_magic(f); shape, fortran, dtype = (np.lib.format.read_array_header_1_0(f) if ver == (1, 0) else np.lib.format.read_array_header_2_0(f))
        n, m = shape
        for start in range(0, n, chunk):
            k = min(chunk, n - start)
            yield start, np.frombuffer(f.read(k * m * 4), dtype=np.float32).reshape(k, m)


def ndcg_of(T, rank, cohort, positions, n_items):
    chosen = core.topk_exact(T, rank, 10)
    return ev.user_metrics(chosen, cohort.labels["main"].take(positions), n_items)["ndcg"]


def dump_z(spec, fold, pairs, rows, tag, path):
    """z-score (over non-seen films) of one config for `rows`, to a float32 memmap (seen = -inf)."""
    mm = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(len(rows), len(fold.train.item_ids)))
    for start, Z, fin in z_chunks(spec, fold, pairs, rows, tag):
        Z[~fin] = -np.inf
        mm[start:start + len(Z)] = Z
    mm.flush(); del mm
    for f in E.CACHE.glob(f"*{tag}*"):
        f.unlink()


def main():
    frame = read_films()
    train, cohorts, _ = ev.build_val_context(frame)
    v15 = cohorts["val15k"]; fold = load_fold("A", frame); pairs = E.Pairs(frame, fold, "2021-08-05")
    n_items = len(train.item_ids); rank, _ = core.tie_ranks(train.item_counts)
    with zipfile.ZipFile(MVF) as z:
        assert np.array_equal(np.load(z.open("user_ids.npy")), v15.user_ids) and np.array_equal(np.load(z.open("item_ids.npy")), train.item_ids)
    allspec = {"best": BEST, **CANDS}
    paths = {}
    for name, spec in allspec.items():
        paths[name] = E.CACHE / f"_z15k_{name}.npy"
        if not paths[name].exists():
            dump_z(spec, fold, pairs, v15.user_rows, f"p7c_{name}", paths[name])
            print("dumped", name, flush=True)
    mms = {n: np.load(p, mmap_mode="r") for n, p in paths.items()}
    names = ["best_alone", "mv_alone", "mv+best"] + [f"mv+best+{c}" for c in CANDS]
    nd = {n: [] for n in names}
    for s, mv in mv_reader(MVF):
        sl = slice(s, s + len(mv)); pos = np.arange(s, s + len(mv))
        zb = np.asarray(mms["best"][sl])
        T = {"best_alone": zb, "mv_alone": mv, "mv+best": (zb + mv) / 2}
        for c in CANDS:
            T[f"mv+best+{c}"] = (zb + mv + np.asarray(mms[c][sl])) / 3
        for n_, t in T.items():
            nd[n_].append(ndcg_of(t, rank, v15, pos, n_items))
        print("chunk", s, flush=True)
    res = {n_: float(np.nanmean(np.concatenate(v))) for n_, v in nd.items()}
    best = max((c for c in CANDS), key=lambda c: res[f"mv+best+{c}"])
    out = {"val15k_ndcg": res, "chosen_diverse": best, "candidates": CANDS}
    (OUT / "phase7c_diverse.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1), "chosen:", best)


if __name__ == "__main__":
    with threadpool_limits(4, user_api="blas"):
        main()
