"""Turn texts into vectors with a pretrained model, and remember the answers.

An embedding model reads a sentence and returns a list of numbers (a vector).
Sentences it considers similar get vectors that point in similar directions.

Running a model on a CPU is slow, so every vector is saved to disk under
`.cache/embeddings/<model>.npz`. The lookup key is a hash of the exact text,
so a text is only ever sent through a model once, and re-running the project
gives the same numbers quickly.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from rur import SEED

Encoder = Callable[[list[str]], np.ndarray]
CACHE_DIR = Path(".cache") / "embeddings"


@dataclass(frozen=True)
class ModelSpec:
    name: str  # short name used in tables and file names
    hf_id: str  # name on Hugging Face
    prefix: str = ""  # text the model card says to put before every input


MODELS = {
    spec.name: spec
    for spec in (
        ModelSpec("minilm", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"),
        ModelSpec("labse", "sentence-transformers/LaBSE"),
        # The e5 model card asks for "query: " before each input for similarity tasks.
        ModelSpec("e5-small", "intfloat/multilingual-e5-small", prefix="query: "),
    )
}


def text_key(spec: ModelSpec, text: str) -> str:
    """A fixed-length fingerprint of exactly what the model is given."""
    return hashlib.sha256((spec.prefix + text).encode("utf-8")).hexdigest()


def load_encoder(spec: ModelSpec) -> Encoder:
    """Load the model (downloads it on first use) and return a texts -> vectors function."""
    import torch
    from sentence_transformers import SentenceTransformer

    torch.manual_seed(SEED)
    model = SentenceTransformer(spec.hf_id, device="cpu")

    def encode(texts: list[str]) -> np.ndarray:
        return model.encode(texts, batch_size=32, show_progress_bar=len(texts) > 500)

    return encode


def _unit_length(vectors: np.ndarray) -> np.ndarray:
    """Scale every vector to length 1, so cosine similarity is just a dot product."""
    vectors = np.asarray(vectors, dtype=np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def _read_cache(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        return {}
    with np.load(path) as saved:
        return dict(zip(saved["keys"].tolist(), saved["vectors"]))


def _write_cache(path: Path, cache: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.npz")
    np.savez(temporary, keys=np.array(list(cache)), vectors=np.stack(list(cache.values())))
    os.replace(temporary, path)  # swap in one step, so a crash cannot leave half a file


def embed(
    texts: list[str],
    spec: ModelSpec,
    cache_dir: Path = CACHE_DIR,
    encoder: Encoder | None = None,
) -> np.ndarray:
    """Return one unit-length vector per text, in the same order.

    `encoder` exists so tests can pass a fake model; normally it is left out
    and the real model is loaded only if some text is not in the cache yet.
    """
    texts = list(texts)
    path = Path(cache_dir) / f"{spec.name}.npz"
    cache = _read_cache(path)

    keys = [text_key(spec, t) for t in texts]
    new = {k: t for k, t in zip(keys, texts) if k not in cache}  # also removes repeats
    if new:
        encoder = encoder or load_encoder(spec)
        vectors = _unit_length(encoder([spec.prefix + t for t in new.values()]))
        cache.update(zip(new.keys(), vectors))
        _write_cache(path, cache)

    return np.stack([cache[k] for k in keys])
