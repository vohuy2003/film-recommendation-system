"""Phase 3: watched_pct / total_dur. EASE component alone (phase-2 winner), common scorer; seen films always excluded.
python -B ease_v2/phase3.py A
"""
from __future__ import annotations
import json, sys, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core, engine as E, runner as R, pipeline as PL
from data import OUT, load_fold, read_films
from sequence_data import DATA

CUT = {"A": "2021-08-05", "B": "2021-07-26"}


def load_dur():
    with zipfile.ZipFile(DATA) as z, z.open("data_en/interactions.csv") as f:
        return pd.read_csv(f, usecols=["total_dur"])["total_dur"].to_numpy(dtype=np.float64)


def quality(pairs, dur):
    p = pairs.pct
    d = dur[pairs.row]
    q = {"edges": int(len(p)), "pct_nan": int(np.isnan(p).sum()), "pct_gt100": int((p > 100).sum()), "pct_lt0": int((p < 0).sum()),
         "pct_eq0": int((p == 0).sum()), "pct_quantiles": np.nanpercentile(p, [5, 25, 50, 75, 95]).tolist(),
         "dur_zero": int((d <= 0).sum()), "dur_nan": int(np.isnan(d).sum()), "dur_quantiles": np.nanpercentile(d, [5, 25, 50, 75, 95]).tolist()}
    (OUT / "phase3_quality.json").write_text(json.dumps(q, indent=1), encoding="utf-8")
    return q


def variants(pairs, dur):
    p = np.nan_to_num(np.clip(pairs.pct, 0, 100), nan=0.0).astype(np.float32)
    d = dur[pairs.row]
    out = {}
    for t in (5, 10, 20, 30, 50, 80):
        out[f"filter_{t}"] = (np.ones_like(p), p >= t)
    for a in (0.1, 0.3, 0.5):
        out[f"lin_{a}"] = (a + (1 - a) * p / 100, None)
    out["sqrt"] = (np.sqrt(p / 100), None)
    out["sqrt_floor0.1"] = (np.maximum(np.sqrt(p / 100), 0.1), None)
    logd = np.log1p(np.maximum(d, 0)); out["logdur"] = ((logd / np.median(logd)).astype(np.float32), None)
    out["nearfull_0.5"] = (np.where(p >= 90, 1.0, 0.5).astype(np.float32), None)
    return out


def run(fold_name="A"):
    frame = read_films()
    fold = load_fold(fold_name, frame)
    pairs = E.Pairs(frame, fold, CUT[fold_name])
    dur = load_dur()
    print("quality:", quality(pairs, dur), flush=True)
    cur = json.loads((OUT / "current_best.json").read_text(encoding="utf-8"))
    base = cur["base"]
    cohorts = ("val3k", "val_full") if fold_name == "A" else ("full",)
    wc = cohorts[-1]
    done = R.done_set()
    decay = E.decay_weights(pairs.age, base["h"], base["wmin"])
    W0 = None
    for name, (pw, keep) in variants(pairs, dur).items():
        specs = {m: {"phase": "phase3", "name": name, "use": m, "base": base} for m in ("train", "hist", "both")}
        if all(R.spec_key({**s, "fold": fold_name, "cohort": wc}) in done for s in specs.values()):
            continue
        Xt = pairs.matrix(decay * pw, keep)
        gram = R.GramCache(fold, f"p3_{name}", Xt)
        md = gram.ensure()
        lam = round(base["lam_rel"] * md, 3)
        wpath, info = R.fit_weights(fold, gram, np.full(Xt.shape[1], lam), tag="W3")
        gram.drop()
        Hp = pairs.matrix(pw, keep)
        for m, H in (("train", fold.matrix), ("both", Hp)):
            s = specs[m]
            if R.spec_key({**s, "fold": fold_name, "cohort": wc}) not in done:
                R.run_eval_log(s, fold, H, wpath, cohorts, info, extra={"lam_abs": lam})
                print("  ", name, m, flush=True)
        s = specs["hist"]
        if R.spec_key({**s, "fold": fold_name, "cohort": wc}) not in done:
            if W0 is None:  # base EASE weights, scored with weighted history only
                X0, _ = PL.build_XH(pairs, base)
                g0 = R.GramCache(fold, "p3_base", X0)
                W0, _ = R.fit_weights(fold, g0, np.full(X0.shape[1], base["lam_abs"]), tag="W3b")
                g0.drop()
            R.run_eval_log(s, fold, Hp, W0, cohorts)
            print("  ", name, "hist", flush=True)
    print(f"phase3 {fold_name} done", flush=True)


if __name__ == "__main__":
    with threadpool_limits(4, user_api="blas"):
        run(sys.argv[1])
