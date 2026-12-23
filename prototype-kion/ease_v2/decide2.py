import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import core, engine as E, runner as R
from data import OUT

rows = [r for r in core.read_jsonl(R.TRIALS) if r["phase"] == "phase2"]
A = [r for r in rows if r["fold"] == "A" and r["cohort"] == "val_full"]
B = {(json.dumps(r["spec"], sort_keys=True)): r for r in rows if r["fold"] == "B"}
def cfg(r): s = r["spec"]; return (s["mode"], s["h"], s["wmin"], s["win"])
best = {}
for r in A:
    k = cfg(r)
    if k not in best or r["ndcg_at_10"] > best[k]["ndcg_at_10"]: best[k] = r
ranked = sorted(best.values(), key=lambda r: -r["ndcg_at_10"])
base_a = R.base_peruser("A"); base_b = R.base_peruser("B")
print("base A", np.nanmean(base_a), "base B", np.nanmean(base_b))
out = None
for r in ranked[:6]:
    m, h, wm, win = cfg(r)
    pa = R.load_peruser(r); d, lo, hi = E.paired_ci(pa, base_a)
    # fold B record for same config (lambda relative -> abs differs): match by mode/h/wmin/win
    rb = [x for x in rows if x["fold"] == "B" and cfg(x) == cfg(r)]
    db = None
    if rb:
        pb = R.load_peruser(rb[0]); db = float(np.nanmean(pb) - np.nanmean(base_b))
    print(cfg(r), r["spec"]["lam"], round(r["ndcg_at_10"], 6), "diff", round(d, 5), (round(lo, 5), round(hi, 5)), "B diff", db)
    if out is None and lo > 0 and db is not None and db > 0:
        out = r
if out:
    m, h, wm, win = cfg(out)
    rec = {"mode": m, "h": h, "wmin": wm, "win": win, "train": m in ("a", "c"), "hist": m in ("b", "c"),
           "lam_abs": out["spec"]["lam"], "lam_rel": out.get("lam_rel", out["spec"]["lam"] / 290.0),
           "ndcg_val_full": out["ndcg_at_10"]}
    if m == "b":
        rec["lam_rel"] = 2000.0 / 1.0; rec["lam_abs"] = 2000.0
    (OUT / "phase2_best.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print("ACCEPT", rec)
else:
    print("no config passes")
