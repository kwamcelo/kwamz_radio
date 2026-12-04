"""Radio checks: blind comparisons of radio methods, scored song by song (DEV_TOOLS=1).

One check = one seed, one radio per method (in random order, shown only as "Radio 1",
"Radio 2", ...), and a similar yes/no vote per song. A song in several radios is voted on
once and counts for each. Each check is one JSON file in `folder` (data/radio-checks by
default, git-ignored): which method made which radio, the songs in order, how many each
radio couldn't find, and the votes. Nothing here touches likes, bans or listening events.

A forced stand-in method's radio also saves `stand_in_closeness`: the cosine similarity
of the stand-in that radio started from to the seed's own vector (null when the model
doesn't know the seed), and a null `seed_strategy` when it found no stand-in at all.
Like the method, these stay in the file and never reach the app. Forced radios are made
first, so they see the seed as the app gave it. Methods that can't be built here
(`available`) or don't apply to this user (`for_user`) are left out.
"""

import json
import os
import random
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import psycopg

from kwamz_api.generators.apple_search import longer_wait
from kwamz_api.generators.methods import RadioMethod, RunForced, run_and_measure
from kwamz_api.generators.seeds import StandIn
from kwamz_core.radio import GeneratorDeps, RadioGenerator
from kwamz_core.songs import Song, SongId, get_songs

# The owner's own checks. Other testers (slice 4) get a random id each.
OWNER = "owner"
# Every method waits this long for Apple search (normal radios: a few seconds), so
# answers arriving late don't favour the methods that happen to run later.
CHECK_SEARCH_WAIT_S = 15.0


class CheckNotFound(LookupError):
    pass


class NotInCheck(LookupError):
    """The song isn't in any of the check's radios."""


@dataclass(frozen=True)
class CheckRadio:
    label: str
    tracks: list[Song]
    short_by: int


@dataclass(frozen=True)
class Check:
    id: UUID
    seed: Song
    songs_per_radio: int
    radios: list[CheckRadio]
    votes: dict[SongId, bool]


class RadioChecks:
    def __init__(
        self,
        folder: Path,
        deps: GeneratorDeps,
        methods: Mapping[str, RadioMethod],
        shuffle: Callable[[list[str]], None] = random.shuffle,
        run_forced: RunForced = run_and_measure,
    ) -> None:
        self._folder = folder
        self._deps = deps
        # A method that can't be built here (a forced stand-in without the local index,
        # the personal one without the owner's playlists) is left out of checks.
        self._methods = {name: m for name, m in methods.items() if m.available()}
        self._shuffle = shuffle
        self._run_forced = run_forced
        self._generators: dict[str, RadioGenerator] = {}
        self._lock = threading.Lock()

    def _generator(self, name: str) -> RadioGenerator:
        with self._lock:
            if name not in self._generators:
                self._generators[name] = self._methods[name].build(self._deps)
            return self._generators[name]

    def create(
        self,
        conn: psycopg.Connection,
        user_id: UUID,
        seed: Song,
        songs_per_radio: int,
        exclude: frozenset[SongId],
    ) -> Check:
        names = [n for n, m in self._methods.items() if m.for_user(user_id)]
        self._shuffle(names)
        labels = {name: f"Radio {i}" for i, name in enumerate(names, start=1)}
        # Forced stand-ins first: other radios can change the seed's row (a radio links
        # the model's MBID onto it), and a stand-in must see the seed as the app gave it.
        order = sorted(names, key=lambda n: self._methods[n].stand_in is None)
        built: dict[str, dict[str, Any]] = {}
        for name in order:
            built[name] = self._radio(conn, name, user_id, seed, songs_per_radio, exclude)
            built[name]["label"] = labels[name]
        radios = [built[name] for name in names]
        ids = {UUID(s) for r in radios for s in r["songs"]}
        songs = get_songs(conn, ids)
        record = {
            "id": str(uuid4()),
            "tester": OWNER,
            "created_at": datetime.now(UTC).isoformat(),
            "seed": _song_record(seed),
            "songs_per_radio": songs_per_radio,
            "radios": radios,
            # Titles alongside the ids, so the results read on their own.
            "songs": {str(i): _song_record(s) for i, s in songs.items()},
            "votes": {},
        }
        self._write(record)
        return self._check(conn, record)

    def _radio(
        self,
        conn: psycopg.Connection,
        name: str,
        user_id: UUID,
        seed: Song,
        n: int,
        exclude: frozenset[SongId],
    ) -> dict[str, Any]:
        generator = self._generator(name)
        forced = self._methods[name].stand_in is not None
        stand_in: StandIn | None = None
        with longer_wait(CHECK_SEARCH_WAIT_S):
            if forced:
                result, stand_in = self._run_forced(
                    conn, generator, user_id, seed, n, exclude | {seed.id}
                )
            else:
                result = generator.generate(user_id, seed, n=n, exclude=exclude | {seed.id})
        tracks = list(dict.fromkeys(t for t in result.tracks if t not in exclude))
        tracks = [t for t in tracks if t != seed.id][:n]
        radio: dict[str, Any] = {
            "label": None,
            "method": name,
            "model_version": result.model_version,
            "seed_strategy": result.seed_strategy,
            "songs": [str(t) for t in tracks],
            "short_by": n - len(tracks),
        }
        if forced:
            closeness = stand_in.closeness if stand_in is not None else None
            radio["stand_in_closeness"] = None if closeness is None else round(closeness, 4)
            if stand_in is not None and stand_in.strategy is None:
                radio["seed_strategy"] = None  # the finders ran and found no stand-in
        return radio

    def get(self, conn: psycopg.Connection, check_id: UUID) -> Check:
        return self._check(conn, self._read(check_id))

    def vote(
        self, conn: psycopg.Connection, check_id: UUID, song_id: SongId, similar: bool
    ) -> Check:
        with self._lock:
            record = self._read(check_id)
            if not any(str(song_id) in r["songs"] for r in record["radios"]):
                raise NotInCheck(str(song_id))
            record["votes"][str(song_id)] = similar
            self._write(record)
        return self._check(conn, record)

    def _path(self, check_id: UUID | str) -> Path:
        return self._folder / f"{check_id}.json"

    def _read(self, check_id: UUID) -> dict[str, Any]:
        try:
            return json.loads(self._path(check_id).read_text())
        except FileNotFoundError:
            raise CheckNotFound(str(check_id)) from None

    def _write(self, record: dict[str, Any]) -> None:
        self._folder.mkdir(parents=True, exist_ok=True)
        path = self._path(record["id"])
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, indent=2))
        os.replace(tmp, path)

    @staticmethod
    def _check(conn: psycopg.Connection, record: dict[str, Any]) -> Check:
        seed_id = UUID(record["seed"]["id"])
        ids = {seed_id} | {UUID(s) for r in record["radios"] for s in r["songs"]}
        songs = get_songs(conn, ids)
        return Check(
            id=UUID(record["id"]),
            seed=songs[seed_id],
            songs_per_radio=record["songs_per_radio"],
            radios=[
                CheckRadio(
                    label=r["label"],
                    tracks=[songs[UUID(s)] for s in r["songs"] if UUID(s) in songs],
                    short_by=r["short_by"],
                )
                for r in record["radios"]
            ],
            votes={UUID(k): v for k, v in record["votes"].items()},
        )


def _song_record(song: Song) -> dict[str, Any]:
    return {"id": str(song.id), "title": song.title, "artist": song.artist}
