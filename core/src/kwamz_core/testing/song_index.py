"""Write a small local song index (`kwamz_core.song_index`) for tests."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.parquet as pq

from kwamz_core.song_index import (
    ISRCS_FILE,
    ISRCS_SCHEMA,
    ITEMS_FILE,
    ITEMS_SCHEMA,
    LISTENERS_FILE,
    META_FILE,
    NAMES_FILE,
    VECTORS_FILE,
    listener_table,
    name_table,
)

ITEM_DEFAULTS: dict[str, Any] = {
    "mbid": None, "listens": 10, "title": None, "artist": None, "artist_mbid": None,
    "isrc": None, "apple_id": None, "duration_ms": None, "genres": [],
}  # fmt: skip


def write_index(
    folder: Path,
    items: Sequence[dict[str, Any]],
    vectors: npt.ArrayLike,
    *,
    isrcs: Sequence[tuple[str, int]] = (),
    version: str = "item2vec-test",
    names: bool = True,
    listeners: Sequence[int | None] | None = None,
) -> Path:
    """`items` need a "key"; other columns default (ITEM_DEFAULTS). Each item's own
    "isrc" is listed in isrcs.parquet too, plus any extra (isrc, row) pairs. `names=False`
    leaves out names.parquet, like an index built before it existed. `listeners`, one
    count per item (None = unknown), writes listeners.parquet."""
    folder.mkdir(parents=True, exist_ok=True)
    rows = [ITEM_DEFAULTS | item for item in items]
    pq.write_table(pa.Table.from_pylist(rows, schema=ITEMS_SCHEMA), folder / ITEMS_FILE)
    pairs = [(r["isrc"], i) for i, r in enumerate(rows) if r["isrc"]] + list(isrcs)
    pq.write_table(
        pa.table(
            {"isrc": [p[0] for p in pairs], "row": [p[1] for p in pairs]}, schema=ISRCS_SCHEMA
        ),
        folder / ISRCS_FILE,
    )
    if names:
        pq.write_table(name_table(r["title"] for r in rows), folder / NAMES_FILE)
    if listeners is not None:
        known = np.array([n is not None for n in listeners], dtype=bool)
        counts = np.array([n or 0 for n in listeners], dtype=np.int32)
        pq.write_table(listener_table(counts, known, version), folder / LISTENERS_FILE)
    np.save(folder / VECTORS_FILE, np.asarray(vectors, dtype=np.float32))
    (folder / META_FILE).write_text(json.dumps({"version": version, "storefront": "ca"}))
    return folder
