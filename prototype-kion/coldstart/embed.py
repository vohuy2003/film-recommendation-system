"""Text embeddings of film descriptions (CPU only).

text = "passage: " + title + ". " + description + " Keywords: " + cleaned keywords (e5 needs the prefix;
bge gets the same text without it).  Output: results/coldstart/cache/emb_<model>.npy (12,002 x 384,
L2-normalised, row order = common.load_items()), plus a .json with model name, text hash and timing.

Usage: python embed.py [e5|bge] [--batch 64]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # GPU stays free for eSASRec

import numpy as np

from common import CACHE, load_items, log
from features import keyword_tokens, split_list

MODELS = {"e5": ("intfloat/multilingual-e5-small", "passage: "), "bge": ("BAAI/bge-small-en-v1.5", "")}
QUERY_PREFIX = {"e5": "query: ", "bge": ""}


def film_texts() -> list[str]:
    films = load_items()
    countries = {t for v in films.countries for t in split_list(v)} | {"usa", "ussr", "uk"}
    texts = []
    for row in films.itertuples(index=False):
        title_words = set(re.findall(r"[a-z0-9]+", f"{row.title} {row.title_orig}".lower()))
        kws = keyword_tokens(row.keywords, title_words, countries)[:25]
        desc = row.description if isinstance(row.description, str) else ""
        texts.append(f"{row.title}. {desc} Keywords: {', '.join(kws)}")
    return texts


def text_for(title: str, description: str, keywords: list[str]) -> str:
    """Same recipe for a film added live in the demo."""
    return f"{title}. {description} Keywords: {', '.join(keywords[:25])}"


def load_model(key: str):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODELS[key][0], device="cpu")


def encode(model, key: str, texts: list[str], batch: int = 64) -> np.ndarray:
    prefix = MODELS[key][1]
    return model.encode([prefix + t for t in texts], batch_size=batch, normalize_embeddings=True,
                        show_progress_bar=True, convert_to_numpy=True).astype(np.float32)


def load_embeddings(key: str, center: bool = True) -> np.ndarray:
    """Centred + re-normalised by default: raw sentence embeddings are anisotropic (mean cosine ~0.77
    for e5 here), which lets a few 'central' films score high for everyone; centring removes that."""
    emb = np.load(CACHE / f"emb_{key}.npy")
    if center:
        emb = emb - emb.mean(axis=0)
        emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9)
    return emb.astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=sorted(MODELS))
    parser.add_argument("--batch", type=int, default=64)
    args = parser.parse_args()
    import torch
    torch.set_num_threads(max(1, (os.cpu_count() or 4)))
    texts = film_texts()
    digest = hashlib.sha256("\n".join(texts).encode()).hexdigest()
    meta_path = CACHE / f"emb_{args.model}.json"
    if meta_path.exists() and json.loads(meta_path.read_text())["text_sha256"] == digest:
        log("embeddings up to date, nothing to do")
        return
    start = time.perf_counter()
    model = load_model(args.model)
    emb = encode(model, args.model, texts, args.batch)
    np.save(CACHE / f"emb_{args.model}.npy", emb)
    meta = {"model": MODELS[args.model][0], "films": len(texts), "dim": int(emb.shape[1]),
            "text_sha256": digest, "seconds": round(time.perf_counter() - start, 1),
            "torch_threads": torch.get_num_threads()}
    meta_path.write_text(json.dumps(meta, indent=1))
    log(json.dumps(meta))


if __name__ == "__main__":
    main()
