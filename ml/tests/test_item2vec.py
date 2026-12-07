"""item2vec training on synthetic sessions: corpus reading, clustering, publishing."""

import json
import random
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import psycopg
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from kwamz_core.embeddings import active_model, parse_pgvector
from kwamz_ml.item2vec.__main__ import main
from kwamz_ml.item2vec.corpus import SessionCorpus, Window, read_sessions, session_files
from kwamz_ml.item2vec.publish import publish
from kwamz_ml.item2vec.train import TrainParams, load, save, train

# Same columns and layout as kwamz_pipeline.listenbrainz.sessions (B1).
SESSIONS_SCHEMA = pa.schema(
    [
        ("user_hash", pa.string()),
        ("session_id", pa.string()),
        ("ts", pa.timestamp("ms", tz="UTC")),
        ("recording_mbid", pa.string()),
        ("artist_mbid", pa.string()),
    ]
)
CLUSTERS = 3
SONGS_PER_CLUSTER = 12
# Small, quick and deterministic: one worker, no down-sampling (every song is "frequent"
# in a corpus this small).
FAST = TrainParams(min_count=1, window=5, epochs=30, sample=0, workers=1, seed=7)

type Session = tuple[datetime, list[str]]


def mbid(cluster: int, song: int) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_OID, f"song-{cluster}-{song}"))


def cluster_of(key: str) -> int:
    return next(c for c in range(CLUSTERS) for s in range(SONGS_PER_CLUSTER) if mbid(c, s) == key)


def write_sessions(root: Path, sessions: list[Session], shuffle: bool = False) -> Path:
    """B1 layout: sessions/year=YYYY/month=MM/part-0000.parquet, by session start month."""
    by_month: dict[tuple[int, int], list[tuple[object, ...]]] = {}
    for i, (start, tracks) in enumerate(sessions):
        rows = by_month.setdefault((start.year, start.month), [])
        for j, track in enumerate(tracks):
            rows.append(
                (f"user{i % 7}", f"s{i:05d}", start + timedelta(minutes=4 * j), track, None)
            )
    for (year, month), rows in by_month.items():
        if shuffle:
            random.Random(0).shuffle(rows)
        folder = root / "sessions" / f"year={year}" / f"month={month:02d}"
        folder.mkdir(parents=True, exist_ok=True)
        columns = list(zip(*rows, strict=True))
        table = pa.Table.from_arrays(
            [pa.array(col, type=f.type) for col, f in zip(columns, SESSIONS_SCHEMA, strict=True)],
            schema=SESSIONS_SCHEMA,
        )
        pq.write_table(table, folder / "part-0000.parquet")
    return root


def clustered_sessions(count: int = 300, length: int = 8) -> list[Session]:
    """Each session is drawn from a single cluster: a toy version of genre listening."""
    rng = random.Random(42)
    start = datetime(2025, 3, 1, tzinfo=UTC)
    sessions: list[Session] = []
    for i in range(count):
        c = i % CLUSTERS
        tracks = [mbid(c, rng.randrange(SONGS_PER_CLUSTER)) for _ in range(length)]
        sessions.append((start + timedelta(hours=i), tracks))
    return sessions


@pytest.fixture
def lb_out(tmp_path: Path) -> Path:
    return write_sessions(tmp_path / "lb", clustered_sessions())


# --- corpus ----------------------------------------------------------------------------


def test_reads_sessions_in_listening_order(tmp_path: Path) -> None:
    start = datetime(2025, 1, 10, tzinfo=UTC)
    root = write_sessions(tmp_path, [(start, ["a", "b", "c"]), (start, ["d", "e"])], shuffle=True)
    (path,) = session_files([root])
    assert sorted(read_sessions(path)) == [["a", "b", "c"], ["d", "e"]]


def test_accepts_the_b1_output_or_the_sessions_folder(lb_out: Path) -> None:
    assert session_files([lb_out]) == session_files([lb_out / "sessions"])
    with pytest.raises(FileNotFoundError):
        session_files([lb_out / "missing"])


def test_window_keeps_sessions_by_start_time(tmp_path: Path) -> None:
    def at(month: int, day: int) -> datetime:
        return datetime(2025, month, day, 23, 50, tzinfo=UTC)

    root = write_sessions(
        tmp_path,
        [
            (at(1, 31), ["jan", "x", "y"]),  # starts in January, runs into February
            (at(2, 14), ["feb", "x", "y"]),
            (at(3, 1), ["mar", "x", "y"]),
        ],
    )
    window = Window(datetime(2025, 2, 1, tzinfo=UTC), datetime(2025, 3, 1, tzinfo=UTC))
    corpus = SessionCorpus([root], window)
    assert [s[0] for s in corpus] == ["feb"]
    # January and March partitions aren't even opened.
    assert [p.parent.name for p in corpus.files] == ["month=02"]


def test_multiple_sources_and_single_track_sessions(tmp_path: Path) -> None:
    start = datetime(2025, 1, 1, tzinfo=UTC)
    lb = write_sessions(tmp_path / "lb", [(start, ["a", "b"])])
    exports = write_sessions(tmp_path / "exports", [(start, ["c", "d"]), (start, ["lonely"])])
    assert sorted(SessionCorpus([lb, exports])) == [["a", "b"], ["c", "d"]]


def test_curated_sessions_count_curated_weight_times(tmp_path: Path) -> None:
    old = datetime(1999, 1, 1, tzinfo=UTC)
    lb = write_sessions(tmp_path / "lb", [(datetime(2025, 1, 1, tzinfo=UTC), ["a", "b"])])
    mixes = write_sessions(
        tmp_path / "mixes", [(old, ["m", "n"]), (old, ["o", "p"]), (old, ["single"])]
    )
    window = Window(start=datetime(2024, 1, 1, tzinfo=UTC))  # mixes ignore the window

    twice = SessionCorpus([lb], window, curated=[mixes])
    assert twice.curated_weight == 2.0  # the default
    assert sorted(twice) == [["a", "b"], ["m", "n"], ["m", "n"], ["o", "p"], ["o", "p"]]
    assert list(twice) == list(twice)  # the same every epoch

    one_and_a_half = list(SessionCorpus([lb], curated=[mixes], curated_weight=1.5))
    assert sorted(one_and_a_half) == [["a", "b"], ["m", "n"], ["o", "p"], ["o", "p"]]
    assert sorted(SessionCorpus([lb], curated=[mixes], curated_weight=1)) == [
        ["a", "b"], ["m", "n"], ["o", "p"]]  # fmt: skip
    with pytest.raises(ValueError, match="positive"):
        SessionCorpus([lb], curated=[mixes], curated_weight=0)


def test_curated_copies_are_spread_through_the_corpus(tmp_path: Path) -> None:
    lb = tmp_path / "lb"
    for month in range(1, 5):  # four listening files
        write_sessions(lb, [(datetime(2025, month, 1, tzinfo=UTC), [f"l{month}", "x"])])
    old = datetime(1999, 1, 1, tzinfo=UTC)
    mixes = write_sessions(tmp_path / "mixes", [(old, ["m", "n"]), (old, ["o", "p"])])
    order = [s[0] for s in SessionCorpus([lb], curated=[mixes], curated_weight=2)]
    # A slice of mixes after each listening file; a session's copies a whole pass apart.
    assert order == ["l1", "m", "l2", "o", "l3", "m", "l4", "o"]


def test_curated_sessions_are_recorded_in_the_version_and_meta(tmp_path: Path) -> None:
    from kwamz_ml.item2vec.train import default_version

    day = datetime(2026, 12, 7, tzinfo=UTC)
    lb = write_sessions(tmp_path / "lb", clustered_sessions(count=30))
    mixes = write_sessions(tmp_path / "mixes", [(day, [mbid(0, 0), mbid(0, 1)])])
    assert default_version(day, SessionCorpus([lb])) == "item2vec-2026-12-07"
    assert default_version(day, SessionCorpus([lb], curated=[mixes])) == (
        "item2vec-2026-12-07_mixes"
    )
    corpus = SessionCorpus([lb], curated=[mixes], curated_weight=3)
    assert default_version(day, corpus) == "item2vec-2026-12-07_mixes-w3"
    (mixes / "report.json").write_text(
        json.dumps({"source": "MixesDB", "licence": "CC BY-SA 3.0 US"})
    )
    trained = train(corpus, FAST, "x")
    assert trained.meta["curated"] == {
        "files": 1,
        "weight": 3.0,
        "sources": [
            {"path": str(mixes.resolve()), "source": "MixesDB", "licence": "CC BY-SA 3.0 US"}
        ],
    }
    assert trained.meta["stats"]["sessions"] == 30 + 3
    assert train(SessionCorpus([lb]), FAST, "y").meta["curated"] == {
        "files": 0, "weight": None, "sources": []}  # fmt: skip


# --- training --------------------------------------------------------------------------


def test_neighbours_cluster_as_expected(lb_out: Path) -> None:
    trained = train(SessionCorpus([lb_out]), FAST, "item2vec-test")
    vectors = trained.vectors
    assert len(vectors) == CLUSTERS * SONGS_PER_CLUSTER
    for c in range(CLUSTERS):
        for s in range(SONGS_PER_CLUSTER):
            key = mbid(c, s)
            neighbours = [k for k, _ in vectors.most_similar(key, topn=5)]
            same = sum(cluster_of(k) == c for k in neighbours)
            assert same >= 4, f"{key} (cluster {c}) has neighbours from other clusters"


def test_min_count_controls_which_songs_get_an_embedding(tmp_path: Path) -> None:
    sessions = clustered_sessions(count=60)
    sessions.append((datetime(2025, 6, 1, tzinfo=UTC), [mbid(0, 0), "rare-song", mbid(0, 1)]))
    root = write_sessions(tmp_path, sessions)

    low = train(SessionCorpus([root]), FAST, "low").vectors
    high = train(SessionCorpus([root]), TrainParams(**{**vars(FAST), "min_count": 2}), "hi")

    assert "rare-song" in low
    assert "rare-song" not in high.vectors
    assert TrainParams().min_count == 2


def test_records_params_and_stats(lb_out: Path) -> None:
    trained = train(SessionCorpus([lb_out]), FAST, "item2vec-test")
    assert trained.meta["params"]["min_count"] == 1
    assert trained.meta["params"]["vector_size"] == 64
    assert trained.meta["stats"] == {"files": 1, "sessions": 300, "listens": 2400, "vocab": 36}


def test_save_and_load_round_trip(lb_out: Path, tmp_path: Path) -> None:
    trained = train(SessionCorpus([lb_out]), FAST, "item2vec-test")
    folder = save(trained, tmp_path / "models")
    again = load(folder)
    assert again.version == "item2vec-test"
    assert again.vectors.get_vecattr(mbid(0, 0), "count") == trained.vectors.get_vecattr(
        mbid(0, 0), "count"
    )
    with pytest.raises(FileExistsError):
        save(trained, tmp_path / "models")  # versions are never overwritten


def test_empty_vocabulary_is_an_error(tmp_path: Path) -> None:
    root = write_sessions(tmp_path, [(datetime(2025, 1, 1, tzinfo=UTC), ["a", "b"])])
    with pytest.raises(ValueError, match="min_count"):
        train(SessionCorpus([root]), TrainParams(min_count=5, workers=1), "x")


# --- publishing ------------------------------------------------------------------------


@pytest.fixture
def db(db_url: str) -> Iterator[psycopg.Connection]:
    """Publishing activates models; they are deactivated afterwards so other tests start
    from a database without an active item2vec model."""
    with psycopg.connect(db_url, autocommit=True) as conn:
        yield conn
        conn.execute("update model_versions set is_active = false where kind = 'item2vec'")


def add_song(db: psycopg.Connection, key: str, apple: bool = True) -> uuid.UUID:
    row = db.execute(
        "insert into songs (mbid, title, artist, apple_id) values (%s, %s, 'Artist', %s)"
        " on conflict (mbid) do update set title = excluded.title returning id",
        (key, f"Song {key[:8]}", f"a{key[:12]}" if apple else None),
    ).fetchone()
    assert row is not None
    return row[0]


def embedding(db: psycopg.Connection, song: uuid.UUID) -> tuple[list[float] | None, int]:
    row = db.execute(
        "select embedding::text, listen_count from songs where id = %s", (song,)
    ).fetchone()
    assert row is not None
    return (parse_pgvector(row[0]) if row[0] else None), row[1]


def test_publish_writes_embeddings_for_known_songs(lb_out: Path, db: psycopg.Connection) -> None:
    trained = train(SessionCorpus([lb_out]), FAST, f"item2vec-{uuid.uuid4().hex[:6]}")
    known = {mbid(c, s): add_song(db, mbid(c, s)) for c in range(CLUSTERS) for s in range(6)}
    unknown_song = add_song(db, str(uuid.uuid4()))  # in songs, not in the model

    stats = publish(db, trained)

    assert stats.written == len(known)
    assert stats.vocab == CLUSTERS * SONGS_PER_CLUSTER
    assert active_model(db) == trained.version
    vector, count = embedding(db, known[mbid(0, 0)])
    assert vector is not None and len(vector) == 64
    assert count == trained.vectors.get_vecattr(mbid(0, 0), "count") > 0
    assert embedding(db, unknown_song) == (None, 0)
    row = db.execute(
        "select metrics -> 'training' -> 'params' ->> 'min_count' from model_versions"
        " where id = %s",
        (trained.version,),
    ).fetchone()
    assert row == ("1",)


def test_pgvector_neighbours_cluster_after_publishing(lb_out: Path, db: psycopg.Connection) -> None:
    trained = train(SessionCorpus([lb_out]), FAST, f"item2vec-{uuid.uuid4().hex[:6]}")
    ids = {add_song(db, mbid(c, s)): c for c in range(CLUSTERS) for s in range(SONGS_PER_CLUSTER)}
    publish(db, trained)
    seed = next(i for i, c in ids.items() if c == 1)
    rows = db.execute(
        "select id from songs where embedding is not null and id <> %s"
        " order by embedding <=> (select embedding from songs where id = %s) limit 5",
        (seed, seed),
    ).fetchall()
    assert sum(ids.get(r[0]) == 1 for r in rows) >= 4


def test_publishing_replaces_the_previous_model(
    lb_out: Path, tmp_path: Path, db: psycopg.Connection
) -> None:
    first = train(SessionCorpus([lb_out]), FAST, f"item2vec-a-{uuid.uuid4().hex[:6]}")
    only_cluster_0 = write_sessions(
        tmp_path / "other",
        [s for s in clustered_sessions() if s[1][0] in {mbid(0, i) for i in range(12)}],
    )
    second = train(SessionCorpus([only_cluster_0]), FAST, f"item2vec-b-{uuid.uuid4().hex[:6]}")
    in_both = add_song(db, mbid(0, 0))
    only_first = add_song(db, mbid(2, 0))

    publish(db, first)
    first_vector = embedding(db, in_both)[0]
    assert embedding(db, only_first)[0] is not None

    publish(db, second)
    assert active_model(db) == second.version
    assert embedding(db, only_first) == (None, 0)  # no stale vectors from the old space
    assert embedding(db, in_both)[0] != first_vector

    publish(db, first)  # rollback
    assert active_model(db) == first.version
    assert embedding(db, in_both)[0] == pytest.approx(first_vector, abs=1e-6)
    active = db.execute(
        "select count(*) from model_versions where kind = 'item2vec' and is_active"
    ).fetchone()
    assert active == (1,)


# --- CLI -------------------------------------------------------------------------------


def test_cli_trains_saves_and_publishes(
    lb_out: Path,
    tmp_path: Path,
    db_url: str,
    db: psycopg.Connection,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("DATABASE_URL", db_url)
    version = f"item2vec-cli-{uuid.uuid4().hex[:6]}"
    models = tmp_path / "models"
    main(
        [
            "train",
            str(lb_out),
            "--version",
            version,
            "--models-dir",
            str(models),
            "--min-count",
            "1",
            "--epochs",
            "2",
            "--workers",
            "1",
            "--sample",
            "0",
            "--start",
            "2025-01-01",
            "--end",
            "2026-01-01",
            "--publish",
        ]
    )
    meta = json.loads((models / version / "meta.json").read_text())
    assert meta["window"] == {
        "start": "2025-01-01T00:00:00+00:00",
        "end": "2026-01-01T00:00:00+00:00",
    }
    out = capsys.readouterr().out
    assert f"saved {models / version}" in out
    assert f"{version}: " in out

    with psycopg.connect(db_url) as conn:
        assert active_model(conn) == version
    main(["publish", str(models / version)])  # publishing again is safe


def test_cli_trains_with_curated_sessions(lb_out: Path, tmp_path: Path) -> None:
    mixes = write_sessions(tmp_path / "mixes", [(datetime(2025, 5, 23, tzinfo=UTC),
                                                 [mbid(0, 0), mbid(1, 0)])])  # fmt: skip
    models = tmp_path / "models"
    main(["train", str(lb_out), "--curated", str(mixes), "--curated-weight", "1.5",
          "--models-dir", str(models), "--min-count", "1", "--epochs", "1",
          "--workers", "1"])  # fmt: skip
    (folder,) = models.iterdir()
    assert folder.name.endswith("_mixes-w1.5")
    assert json.loads((folder / "meta.json").read_text())["curated"]["weight"] == 1.5
