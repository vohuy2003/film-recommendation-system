"""Re-derive the val numbers on this machine (no training of other models, CPU only, ~5-10 min).

Checks: protocol catalog sizes, val_full size, cold cohort, and the locked member's cold-only NDCG@10
on val against the value recorded in results/coldstart/final/val_results.json (tolerance 1e-4).
Writes nothing except cache files under results/coldstart/cache/.
"""
import json
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from common import OUT, build_phase  # noqa: E402
from evalcold import evaluate  # noqa: E402
from features import build_attributes  # noqa: E402
from member import member_scores  # noqa: E402
from scorers import Context  # noqa: E402

ref = json.loads((OUT / "final" / "val_results.json").read_text(encoding="utf-8"))
ph = build_phase("val")
assert ph.counts["warm"] == 11531 and ph.counts["full_cohort_users"] == ref["counts"]["full_cohort_users"]
assert ph.counts["cohort_sha256"] == ref["counts"]["cohort_sha256"], "val_full cohort differs"
ctx = Context(ph, build_attributes(), "optimistic")
cc = ph.cold_cohort
got = evaluate(ctx, member_scores(ctx, cc)[0], cc)["ndcg_at_10"]
want = ref["cold_only"]["FINAL M1+M2+pop"]["ndcg_at_10"]
print(json.dumps({"val_full_users": len(ph.user_ids), "cold_cohort": len(cc), "ndcg_here": float(got), "ndcg_recorded": float(want),
                  "match": bool(abs(got - want) < 1e-4)}))
sys.exit(0 if abs(got - want) < 1e-4 else 1)
