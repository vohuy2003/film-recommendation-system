"""One scoring table for the models the project uses (protocol: ease_v2/docs/GIAO_THUC_CHAM_DIEM.md).

Reads only exported top-100 files (and the raw events for labels / Pop7). No training, no tuning.
Writes only to prototype-kion/results/unified_eval/.

Run from anywhere:  ../.venv-coldstart/Scripts/python.exe unified_eval/make_table.py
"""

from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

PROTO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROTO / "coldstart"))
sys.path.insert(0, str(PROTO))

from common import DISCOUNTS, K, build_phase, log, write_json  # noqa: E402
from ranking_core import rank_items  # noqa: E402

RES = PROTO / "results"
OUT = RES / "unified_eval"
SEEDS = range(42, 47)
FILES = {
    "Mult-VAE (tuned)": [RES / f"mult_vae/kion_tuned_trainval_seed_{s}/test_full_top100.npz" for s in SEEDS],
    "EASE (ease_best)": [RES / "ease_v2/export/ease_best/test_full_top100.npz"],
    "eSASRec": [RES / f"esasrec/final/seed_{s}/test_full_top100.npz" for s in SEEDS],
    "Ensemble": [RES / "ensemble/B/ensemble_test_full_top100.npz"],
}
ORDER = ["Pop7", *FILES]
PER_USER = ["ndcg", "recall", "recall_old", "precision", "map", "hit_rate"]
COLUMNS = [("ndcg", "NDCG@10"), ("recall", "Recall@10"), ("recall_old", "Recall@10 (cũ)"),
           ("precision", "Precision@10"), ("map", "MAP@10"), ("hit_rate", "HitRate@10"),
           ("coverage", "Coverage@10"), ("novelty", "Novelty@10")]


def top10(path: Path, users: np.ndarray) -> np.ndarray:
    z = np.load(path)
    u = z["user_ids"]
    pos = np.searchsorted(u, users)
    if pos.max() >= len(u) or not np.array_equal(u[pos], users):
        raise ValueError(f"{path}: cohort differs")
    return z["top100_ids"][pos][:, :K].astype(np.int64)


def per_user(rec: np.ndarray, labels: list) -> dict:
    n = len(labels)
    hits = np.zeros((n, K), bool)
    size = np.array([len(s) for s in labels])
    assert (size > 0).all()
    for i, (ranked, truth) in enumerate(zip(rec, labels)):
        hits[i] = [int(x) in truth for x in ranked]
    cap = np.minimum(size, K)
    h = hits.sum(1)
    return {"ndcg": (hits @ DISCOUNTS) / np.cumsum(DISCOUNTS)[cap - 1],
            "recall": h / cap, "recall_old": h / size, "precision": h / K,
            "map": (hits.cumsum(1) / np.arange(1, K + 1) * hits).sum(1) / cap,
            "hit_rate": (h > 0).astype(np.float64)}


def pop7_lists(ph) -> np.ndarray:
    warm_ids = ph.film_ids[ph.warm]
    recent = ph.history.loc[ph.history.last_watch_dt >= ph.cutoff - np.timedelta64(7, "D")]
    counts = recent.item_id.value_counts().reindex(warm_ids, fill_value=0).to_numpy(np.float64)
    order = rank_items(warm_ids, counts, limit=len(warm_ids))
    out = np.zeros((len(ph.user_ids), K), np.int64)
    for r in range(len(ph.user_ids)):
        seen = set(ph.film_ids[ph.hist_cols[ph.hist_ptr[r]:ph.hist_ptr[r + 1]]].tolist())
        k = 0
        for item in order:
            if int(item) not in seen:
                out[r, k] = item
                k += 1
                if k == K:
                    break
    return out


def boot(d: np.ndarray, n: int = 2000, seed: int = 0) -> list:
    rng = np.random.default_rng(seed)
    means = np.concatenate([d[rng.integers(0, len(d), (50, len(d)))].mean(1) for _ in range(n // 50)])
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def compare(a: np.ndarray, b: np.ndarray) -> dict:
    d = a - b
    nz = d[d != 0]
    return {"users": int(len(d)), "mean_diff": float(d.mean()), "ci95": boot(d),
            "wilcoxon_p": float(wilcoxon(nz).pvalue) if len(nz) else 1.0}


def fmt_p(p: float) -> str:
    return "< 1e-300" if p < 1e-300 else f"{p:.1e}"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ph = build_phase("test", verbose=False)
    users, labels = ph.user_ids, ph.labels_warm
    ids3k = np.load(RES / "esasrec/final/seed_42/test3k_top100.npz")["user_ids"]
    rows = {"test_full": np.arange(len(users)), "test3k": np.searchsorted(users, ids3k)}
    assert np.array_equal(users[rows["test3k"]], ids3k)

    warm_ids = ph.film_ids[ph.warm]
    pop = ph.history.item_id.value_counts().reindex(warm_ids, fill_value=0).to_numpy(np.float64)
    novelty_item = -np.log2(pop / pop.sum())

    lists = {"Pop7": [pop7_lists(ph)]}
    for name, files in FILES.items():
        lists[name] = [top10(p, users) for p in files]
        log("loaded", name, len(files))

    table: dict = {c: {} for c in rows}
    ndcg: dict = {c: {} for c in rows}
    for name in ORDER:
        for rec in lists[name]:
            # every list must be inside the warm catalogue, unique, and free of already-watched films
            assert np.isin(rec, warm_ids).all()
            assert (np.diff(np.sort(rec, 1), axis=1) > 0).all()
        stats = [per_user(rec, labels) for rec in lists[name]]
        for cohort, r in rows.items():
            seeds = []
            for rec, st in zip(lists[name], stats):
                m = {k: float(st[k][r].mean()) for k in PER_USER}
                shown = rec[r]
                m["coverage"] = float(len(np.unique(shown)) / len(warm_ids))
                m["novelty"] = float(novelty_item[np.searchsorted(warm_ids, shown)].mean())
                m["hits"] = float(st["precision"][r].sum() * K)
                seeds.append(m)
            table[cohort][name] = {
                "seeds": len(seeds),
                "mean": {k: float(np.mean([s[k] for s in seeds])) for k in seeds[0]},
                "sd": {k: float(np.std([s[k] for s in seeds], ddof=1)) if len(seeds) > 1 else 0.0
                       for k in seeds[0]},
            }
            ndcg[cohort][name] = np.mean([st["ndcg"][r] for st in stats], axis=0)
        log("scored", name, f"test_full NDCG@10 {table['test_full'][name]['mean']['ndcg']:.5f}")

    # reproduce the numbers already published by each thread before trusting the table
    checks = []

    def check(label: str, got: float, want: float, tol: float = 5e-5) -> None:
        checks.append({"check": label, "got": got, "reported": want, "ok": bool(abs(got - want) <= tol)})

    ens = json.loads((RES / "ensemble/B/test_results.json").read_text(encoding="utf-8"))
    extra = json.loads((RES / "ensemble/B/extra_metrics.json").read_text(encoding="utf-8"))
    base = json.loads((RES / "esasrec/final/results.json").read_text(encoding="utf-8"))["baselines"]
    for cohort in rows:
        t = table[cohort]
        for key, ref in (("ndcg", "ndcg_at_10"), ("recall", "recall_at_10_min_k"), ("map", "map_at_10"),
                         ("coverage", "coverage_at_10"), ("novelty", "novelty_at_10")):
            check(f"Pop7 {cohort} {key}", t["Pop7"]["mean"][key], base[f"pop7_{cohort}"][ref],
                  5e-3 if key == "novelty" else 5e-5)
            if key != "map":
                for name, block in (("Ensemble", ens["ensemble"]), ("EASE (ease_best)", ens["ease"])):
                    check(f"{name} {cohort} {key}", t[name]["mean"][key], block[cohort][ref],
                          5e-3 if key == "novelty" else 5e-5)
        check(f"Ensemble {cohort} map", t["Ensemble"]["mean"]["map"], extra[f"map_at_10_{cohort}"])
    check("eSASRec test_full ndcg", table["test_full"]["eSASRec"]["mean"]["ndcg"],
          ens["esasrec"]["test_full_mean"]["ndcg_at_10"])
    check("eSASRec test3k ndcg", table["test3k"]["eSASRec"]["mean"]["ndcg"], 0.1254, 6e-5)
    check("Mult-VAE test_full ndcg", table["test_full"]["Mult-VAE (tuned)"]["mean"]["ndcg"],
          ens["mvae"]["test_full_mean"]["ndcg_at_10"])
    failed = [c for c in checks if not c["ok"]]
    log(f"reproduction checks: {len(checks) - len(failed)}/{len(checks)} ok")
    for c in failed:
        log("MISMATCH", c)

    pairs = {}
    for cohort in rows:
        pairs[cohort] = []
        for low, high in combinations(ORDER, 2):
            pairs[cohort].append({"a": high, "b": low, **compare(ndcg[cohort][high], ndcg[cohort][low])})
        log("paired tests done", cohort)

    # cold-start (new films): separate cohort and labels, reported by the cold-start thread
    cold = json.loads((RES / "coldstart/final/test_results.json").read_text(encoding="utf-8"))
    crow = ph.cold_cohort
    crec = top10(RES / "coldstart/export/test_full_top100.npz", users)[crow]
    cst = per_user(crec, [ph.labels_new[r] for r in crow])
    cold_final = {k: float(cst[k].mean()) for k in PER_USER}
    cold_ok = abs(cold_final["ndcg"] - cold["cold_only"]["FINAL M1+M2+pop"]["ndcg_at_10"]) <= 5e-5
    log(f"cold member NDCG@10 from export {cold_final['ndcg']:.5f} "
        f"(reported {cold['cold_only']['FINAL M1+M2+pop']['ndcg_at_10']:.5f}) ok={cold_ok}")

    write_json(OUT / "metrics.json", {
        "users": {c: int(len(r)) for c, r in rows.items()}, "catalog": int(len(warm_ids)),
        "cohort_sha256": ph.cohort_hash(), "inputs": {k: [str(p.relative_to(PROTO)) for p in v]
                                                      for k, v in FILES.items()},
        "table": table, "paired_ndcg": pairs, "checks": checks,
        "cold": {"users": int(len(crow)), "final_from_export": cold_final, "export_matches": bool(cold_ok)},
    })
    np.savez_compressed(OUT / "per_user_ndcg.npz", user_ids=users, test3k_user_ids=ids3k,
                        **{f"{c}__{n.split()[0]}": v for c in ndcg for n, v in ndcg[c].items()})

    lines = ["# Bảng chấm chung các mô hình đang dùng", "",
             "Theo `ease_v2/docs/GIAO_THUC_CHAM_DIEM.md`. Một hàm chấm duy nhất, tính từ các file top-100 đã xuất; "
             "không train hay dò lại. Kho phim 11.718. Mã: `unified_eval/make_table.py`.", ""]
    for cohort, title in (("test_full", f"test_full ({len(users):,} user, số chính)"),
                          ("test3k", "test3k (3.000 user, để so số cũ)")):
        lines += [f"## {title}", "", "| Mô hình | " + " | ".join(h for _, h in COLUMNS) + " |",
                  "|---|" + "---:|" * len(COLUMNS)]
        for name in ORDER:
            m = table[cohort][name]["mean"]
            cells = [f"{m[k]:.2f}" if k == "novelty" else f"{m[k]:.4f}" for k, _ in COLUMNS]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        sds = [f"{n} {table[cohort][n]['sd']['ndcg']:.4f}" for n in ORDER if table[cohort][n]["seeds"] > 1]
        lines += ["", "Mult-VAE và eSASRec là trung bình chỉ số của 5 seed (độ lệch chuẩn NDCG@10: "
                  + ", ".join(sds) + ").", "",
                  "Chênh NDCG@10 ghép cặp theo user (A − B):", "",
                  "| A | B | Chênh | CI bootstrap 95% | Wilcoxon p |", "|---|---|---:|---|---:|"]
        for p in pairs[cohort]:
            lines.append(f"| {p['a']} | {p['b']} | {p['mean_diff']:+.4f} | "
                         f"[{p['ci95'][0]:+.4f}; {p['ci95'][1]:+.4f}] | {fmt_p(p['wilcoxon_p'])} |")
        lines.append("")

    lines += ["## Bảng phụ: phim mới (graph cold-start), test_full", "",
              f"Nhóm người dùng khác ({len(crow):,} user có xem phim mới), đáp án chỉ gồm phim mới. Chỉ xếp hạng trong "
              "95 phim lên kệ của tuần test (Kion không có ngày lên kệ nên lấy ngày xem đầu tiên thay thế), "
              "vì vậy không so với hai bảng trên.", "",
              "| Cách xếp | NDCG@10 | Recall@10 | Precision@10 | HitRate@10 | MAP@10 | Coverage@10 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for key, label in (("random", "Ngẫu nhiên"), ("newest", "Mới nhất"), ("genre_only (demo cũ)", "Theo thể loại"),
                       ("pop_prior", "Độ hot dự đoán"), ("M1 meta-path", "Graph meta-path"),
                       ("FINAL M1+M2+pop", "Mô hình phim mới (graph + bge + độ hot)")):
        m = cold["cold_only"][key]
        mp = f"{cold_final['map']:.4f}" if key == "FINAL M1+M2+pop" and cold_ok else "—"
        lines.append(f"| {label} | {m['ndcg_at_10']:.4f} | {m['recall_at_10_min_k']:.4f} | {m['precision_at_10']:.4f} | "
                     f"{m['hitrate_at_10']:.4f} | {mp} | {m['coverage_at_10']:.3f} |")
    lines += ["", "Chênh NDCG@10 của mô hình phim mới (CI bootstrap 95% lấy từ kết quả đã chạy):", ""]
    for key, label in (("paired_vs_pop", "độ hot dự đoán"), ("paired_vs_M1", "graph meta-path"),
                       ("paired_vs_genre", "theo thể loại")):
        d = cold[key]
        lines.append(f"- so với {label}: {d['mean_diff']:+.4f} [{d['ci95'][0]:+.4f}; {d['ci95'][1]:+.4f}]")
    lines += [f"- Wilcoxon so với theo thể loại: p = {fmt_p(cold['wilcoxon_vs_genre_p'])}", "",
              "Chưa có: MAP@10 của các mốc và Wilcoxon so với độ hot dự đoán / meta-path (file cũ không lưu điểm "
              "từng user của các mốc). Novelty@10 không xác định được vì phim mới có 0 lượt xem trong train.", "",
              "## Ghi chú", "",
              "- Recall@10 có mẫu số min(10, số phim đã xem); cột (cũ) chia cho toàn bộ số phim đã xem.",
              "- Novelty@10 = trung bình −log2(tỷ lệ lượt xem trong train+val) của phim được gợi ý.",
              "- Ensemble = 0,5 eSASRec + 0,5 EASE (Mult-VAE trọng số 0). eSASRec trong ensemble là điểm gộp 5 seed, "
              "còn dòng eSASRec là trung bình chỉ số từng seed.",
              f"- Kiểm tra tái lập với số đã báo trước đó: {len(checks) - len(failed)}/{len(checks)} khớp."]
    (OUT / "BANG_CHAM_CHUNG.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log("saved", OUT / "BANG_CHAM_CHUNG.md")


if __name__ == "__main__":
    main()
