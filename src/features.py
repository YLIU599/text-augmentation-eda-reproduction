"""Feature extraction utilities for TF-IDF and DistilBERT embeddings."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import List, Optional

import joblib
import numpy as np
from tqdm import tqdm


def _hash_texts(texts: List[str], model_name: str, pooling: str) -> str:
    h = hashlib.sha256()
    h.update(model_name.encode("utf-8"))
    h.update(pooling.encode("utf-8"))
    for t in texts:
        h.update(t.encode("utf-8", errors="ignore"))
        h.update(b"\0")
    return h.hexdigest()[:20]


def embed_distilbert(
    texts: List[str],
    model_name: str = "distilbert-base-uncased",
    batch_size: int = 32,
    max_length: int = 128,
    cache_dir: Optional[str] = "outputs/cache",
    device: Optional[str] = None,
    pooling: str = "mean",
) -> np.ndarray:
    """Compute frozen DistilBERT embeddings with optional disk caching."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    if pooling not in {"mean", "cls"}:
        raise ValueError("pooling must be 'mean' or 'cls'.")

    cache_path = None
    if cache_dir:
        cache_root = Path(cache_dir)
        cache_root.mkdir(parents=True, exist_ok=True)
        cache_path = cache_root / f"emb_{_hash_texts(texts, model_name, pooling)}.joblib"
        if cache_path.exists():
            return joblib.load(cache_path)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()
    model.to(device)

    all_embeddings = []
    with torch.no_grad():
        for start in tqdm(range(0, len(texts), batch_size), desc=f"Embedding on {device}"):
            batch = texts[start : start + batch_size]
            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            out = model(**enc).last_hidden_state
            if pooling == "cls":
                emb = out[:, 0, :]
            else:
                mask = enc["attention_mask"].unsqueeze(-1).expand(out.size()).float()
                summed = torch.sum(out * mask, dim=1)
                counts = torch.clamp(mask.sum(dim=1), min=1e-9)
                emb = summed / counts
            all_embeddings.append(emb.cpu().numpy())

    arr = np.vstack(all_embeddings)
    if cache_path is not None:
        metadata_path = cache_path.with_suffix(".json")
        joblib.dump(arr, cache_path)
        metadata_path.write_text(
            json.dumps(
                {
                    "model_name": model_name,
                    "n_texts": len(texts),
                    "batch_size": batch_size,
                    "max_length": max_length,
                    "pooling": pooling,
                    "shape": list(arr.shape),
                },
                indent=2,
            )
        )
    return arr
