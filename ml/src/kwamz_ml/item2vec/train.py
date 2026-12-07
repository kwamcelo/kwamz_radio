"""Train item2vec (gensim Word2Vec, skip-gram with negative sampling) on sessions.

A trained model is a folder, `<models dir>/<version>/`:

    vectors.kv   gensim KeyedVectors: recording MBID -> vector, plus its training count
    meta.json    version, params, corpus window and stats

Folders are never overwritten, so every version is kept for rollback and comparison.
"""

import json
import logging
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from gensim.models import KeyedVectors, Word2Vec

from kwamz_core.embeddings import EMBEDDING_DIM
from kwamz_ml.item2vec.corpus import DEFAULT_CURATED_WEIGHT, SessionCorpus

log = logging.getLogger(__name__)

VECTORS_FILE = "vectors.kv"
META_FILE = "meta.json"


@dataclass(frozen=True)
class TrainParams:
    # Songs heard fewer times than this get no embedding, so they can never be picked.
    # Kept low so small artists' songs make it in; 1 would also admit one-off listens
    # whose vectors are mostly noise.
    min_count: int = 2
    # Co-listened songs up to this many tracks away count as context.
    window: int = 10
    epochs: int = 5
    negative: int = 10
    # Down-sampling of very frequent songs (gensim `sample`): hits are skipped more often,
    # which leaves more of the training signal to the long tail.
    sample: float = 1e-4
    # Shape of the negative-sampling distribution (gensim default 0.75).
    ns_exponent: float = 0.75
    # Cap on the vocabulary size (gensim `max_final_vocab`; None = no cap). Raises the
    # effective min_count instead of running out of memory on the full dump.
    max_vocab: int | None = None
    workers: int = 4
    seed: int = 1


@dataclass(frozen=True)
class TrainedModel:
    version: str
    vectors: KeyedVectors
    meta: dict[str, Any]


def default_version(now: datetime | None = None, corpus: SessionCorpus | None = None) -> str:
    """ "item2vec-<day>", plus "_mixes" with curated sessions ("_mixes-w3" when they don't
    count the default twice). Not "+": the API appends "+labels", "+replays"... to the
    model version, and the app splits it on "+"."""
    return f"item2vec-{(now or datetime.now(UTC)):%Y-%m-%d}" + curated_suffix(corpus)


def curated_suffix(corpus: SessionCorpus | None) -> str:
    if corpus is None or not corpus.curated_files:
        return ""
    if corpus.curated_weight == DEFAULT_CURATED_WEIGHT:
        return "_mixes"
    return f"_mixes-w{corpus.curated_weight:g}"


def curated_sources(corpus: SessionCorpus) -> list[dict[str, Any]]:
    """Each curated folder with its source and licence (from its report.json), so a
    model records what it owes attribution to."""
    sources: list[dict[str, Any]] = []
    for root in corpus.curated_roots:
        report_path = root / "report.json"
        report = json.loads(report_path.read_text()) if report_path.exists() else {}
        sources.append({"path": str(root.resolve()), "source": report.get("source"),
                        "licence": report.get("licence")})  # fmt: skip
    return sources


def train(corpus: SessionCorpus, params: TrainParams, version: str) -> TrainedModel:
    model = Word2Vec(
        vector_size=EMBEDDING_DIM,
        sg=1,
        min_count=params.min_count,
        window=params.window,
        negative=params.negative,
        sample=params.sample,
        ns_exponent=params.ns_exponent,
        max_final_vocab=params.max_vocab,
        workers=params.workers,
        seed=params.seed,
    )
    model.build_vocab(corpus)
    log.info("vocabulary: %d songs", len(model.wv))
    if len(model.wv) == 0:
        raise ValueError("no song reaches min_count; nothing to train")
    model.train(corpus, total_examples=model.corpus_count, epochs=params.epochs)
    meta: dict[str, Any] = {
        "version": version,
        "trained_at": datetime.now(UTC).isoformat(),
        "params": asdict(params) | {"vector_size": EMBEDDING_DIM, "sg": 1},
        "window": {
            "start": corpus.window.start.isoformat() if corpus.window.start else None,
            "end": corpus.window.end.isoformat() if corpus.window.end else None,
        },
        "curated": {
            "files": len(corpus.curated_files),
            "weight": corpus.curated_weight if corpus.curated_files else None,
            "sources": curated_sources(corpus),
        },
        "stats": {
            "files": len(corpus.files),
            "sessions": model.corpus_count,
            "listens": model.corpus_total_words,
            "vocab": len(model.wv),
        },
    }
    return TrainedModel(version, model.wv, meta)


def save(trained: TrainedModel, models_dir: Path) -> Path:
    folder = models_dir / trained.version
    folder.mkdir(parents=True, exist_ok=False)
    trained.vectors.save(str(folder / VECTORS_FILE))
    (folder / META_FILE).write_text(json.dumps(trained.meta, indent=2) + "\n")
    return folder


def load(folder: Path) -> TrainedModel:
    meta = json.loads((folder / META_FILE).read_text())
    vectors = KeyedVectors.load(str(folder / VECTORS_FILE))
    return TrainedModel(meta["version"], vectors, meta)
