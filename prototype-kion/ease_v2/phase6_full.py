"""Phase 6b: re-score the val15k winner (hot blend) on the whole val_full (fold A) and on fold B 'full'; paired CI vs no-hot."""
import json, sys
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
sys.path.insert(0, str(Path(__file__).resolve().parent))
import core, engine as E, runner as R, pipeline as PL, phase6 as P6
from data import OUT, load_fold, read_films


def hot_topn(fold, pairs, mat, users, hp, rank, by_rank, n=10):
    feat = P6.hot_feature(pairs, hp["window"], hp["func"])
    ids = np.empty((len(users), n), dtype=np.int64)
    for start, S in E.dense_chunks(mat["w"], fold, mat["H"], users, chunk=1500):
        Sn = P6.normalise(S, hp["norm"]); fin = np.isfinite(Sn)
        T = Sn + np.float32(hp["w"]) * feat[None, :]
        T[~fin] = -np.inf
        i, _ = E.topn_from_dense(T, rank, by_rank, fold.train.item_ids, n)
        ids[start:start + len(S)] = i
    return ids


def run(name):
    best = json.loads((OUT / "phase6_best.json").read_text(encoding="utf-8"))
    hp = {k: best["best"][k] for k in ("window", "func", "norm", "w")}
    spec = json.loads((OUT / "current_best.json").read_text(encoding="utf-8"))
    frame = read_films(); fold = load_fold(name, frame)
    pairs = E.Pairs(frame, fold, P6.CUT[name])
    mat = PL.materialize(spec, fold, pairs, "p6f", lam_mode="abs" if name == "A" else "rel")
    coh = fold.cohorts["val_full" if name == "A" else "full"]
    rank, by_rank = core.tie_ranks(fold.train.item_counts)
    ids = hot_topn(fold, pairs, mat, coh.user_rows, hp, rank, by_rank)
    res = core.score(ids, coh.labels, per_user=True)
    s = {"phase": "phase6", "hot": hp, "base_spec": spec}
    R.log_trial(s, name, "val_full" if name == "A" else "full", res)
    ref = next(r for r in core.read_jsonl(R.TRIALS) if r["phase"] == "phase7b" and r["fold"] == name
               and r["spec"]["lam_rel"] == 7.0 and r["spec"]["mix"] == 0.25 and r["cohort"] in ("val_full", "full"))
    print(name, "hot", res["ndcg_at_10"], "no-hot", ref["ndcg_at_10"], E.paired_ci(res["per_user_ndcg"], R.load_peruser(ref)), flush=True)


if __name__ == "__main__":
    with threadpool_limits(4, user_api="blas"):
        for n in sys.argv[1:]:
            run(n)
