import json
import uuid

import psycopg
import pytest
from psycopg import errors, sql

from kwamz_core.radio import SEED_STRATEGIES

EXPECTED_TABLES = {
    "users",
    "songs",
    "artists",
    "radios",
    "radio_tracks",
    "events",
    "likes",
    "bans",
    "imports",
    "model_versions",
    "lookup_cache",
    "unmatched_songs",
    "similar_artists",
}


# --- helpers ---------------------------------------------------------------


def make_user(conn: psycopg.Connection) -> uuid.UUID:
    user_id = uuid.uuid4()
    conn.execute("insert into auth.users (id) values (%s)", (user_id,))
    conn.execute("insert into users (id) values (%s)", (user_id,))
    return user_id


def make_song(conn: psycopg.Connection, title: str = "Song") -> uuid.UUID:
    row = conn.execute(
        "insert into songs (title, artist) values (%s, 'Artist') returning id", (title,)
    ).fetchone()
    assert row is not None
    return row[0]


def make_radio(conn: psycopg.Connection, user_id: uuid.UUID, tracks: int = 20) -> uuid.UUID:
    seed = make_song(conn, "Seed")
    row = conn.execute(
        "insert into radios (user_id, seed_song_id, model_version, seed_strategy)"
        " values (%s, %s, 'dummy', 'direct') returning id",
        (user_id, seed),
    ).fetchone()
    assert row is not None
    radio_id = row[0]
    for position in range(tracks):
        conn.execute(
            "insert into radio_tracks (radio_id, position, song_id) values (%s, %s, %s)",
            (radio_id, position, make_song(conn, f"Track {position}")),
        )
    return radio_id


def make_event(conn: psycopg.Connection, user_id: uuid.UUID) -> None:
    conn.execute(
        "insert into events (user_id, song_id, type, provider, client_ts)"
        " values (%s, %s, 'play_start', 'apple', now())",
        (user_id, make_song(conn)),
    )


def act_as(conn: psycopg.Connection, user_id: uuid.UUID) -> None:
    """Switch the transaction to a signed-in Supabase user, as PostgREST does."""
    conn.execute("set local role authenticated")
    conn.execute(
        "select set_config('request.jwt.claims', %s, true)",
        (json.dumps({"sub": str(user_id), "role": "authenticated"}),),
    )


# --- migrations ------------------------------------------------------------


def test_migrations_create_all_tables(conn: psycopg.Connection) -> None:
    rows = conn.execute("select tablename from pg_tables where schemaname = 'public'").fetchall()
    assert {r[0] for r in rows} == EXPECTED_TABLES


def test_rls_enabled_on_every_table(conn: psycopg.Connection) -> None:
    rows = conn.execute(
        "select relname from pg_class c join pg_namespace n on n.oid = c.relnamespace"
        " where n.nspname = 'public' and c.relkind = 'r' and not c.relrowsecurity"
    ).fetchall()
    assert rows == []


# --- radio_tracks ----------------------------------------------------------


def test_radio_tracks_cannot_be_updated(conn: psycopg.Connection) -> None:
    radio_id = make_radio(conn, make_user(conn))
    count = conn.execute(
        "select count(*) from radio_tracks where radio_id = %s", (radio_id,)
    ).fetchone()
    assert count == (20,)

    other_song = make_song(conn, "Replacement")
    with pytest.raises(errors.RestrictViolation):
        conn.execute(
            "update radio_tracks set song_id = %s where radio_id = %s and position = 0",
            (other_song, radio_id),
        )


def test_radio_has_at_most_20_positions(conn: psycopg.Connection) -> None:
    radio_id = make_radio(conn, make_user(conn))
    with pytest.raises(errors.CheckViolation):
        conn.execute(
            "insert into radio_tracks (radio_id, position, song_id) values (%s, 20, %s)",
            (radio_id, make_song(conn)),
        )


def test_deleting_a_radio_deletes_its_tracks(conn: psycopg.Connection) -> None:
    radio_id = make_radio(conn, make_user(conn))
    conn.execute("delete from radios where id = %s", (radio_id,))
    count = conn.execute(
        "select count(*) from radio_tracks where radio_id = %s", (radio_id,)
    ).fetchone()
    assert count == (0,)


def test_seed_strategy_matches_the_generator_contract(conn: psycopg.Connection) -> None:
    row = conn.execute("select enum_range(null::seed_strategy)::text[]").fetchone()
    assert row is not None and set(row[0]) == SEED_STRATEGIES


# --- model_versions --------------------------------------------------------


def test_only_one_active_model_per_kind(conn: psycopg.Connection) -> None:
    conn.execute("insert into model_versions (id, kind, is_active) values ('a', 'reranker', true)")
    conn.execute("insert into model_versions (id, kind, is_active) values ('b', 'item2vec', true)")
    with pytest.raises(errors.UniqueViolation):
        conn.execute(
            "insert into model_versions (id, kind, is_active) values ('c', 'reranker', true)"
        )


def test_song_embeddings_have_a_fixed_dimension_and_an_index(conn: psycopg.Connection) -> None:
    row = conn.execute(
        "select format_type(atttypid, atttypmod) from pg_attribute"
        " where attrelid = 'songs'::regclass and attname = 'embedding'"
    ).fetchone()
    assert row == ("vector(64)",)
    index = conn.execute(
        "select indexdef from pg_indexes where indexname = 'songs_embedding_hnsw_idx'"
    ).fetchone()
    assert index is not None and "hnsw" in index[0] and "vector_cosine_ops" in index[0]
    with pytest.raises(errors.DataException):
        conn.execute("insert into songs (title, artist, embedding) values ('S', 'A', '[1,2]')")


def test_listen_count_defaults_to_zero_and_is_never_negative(conn: psycopg.Connection) -> None:
    song = make_song(conn)
    row = conn.execute("select listen_count from songs where id = %s", (song,)).fetchone()
    assert row == (0,)
    with pytest.raises(errors.CheckViolation):
        conn.execute("update songs set listen_count = -1 where id = %s", (song,))


# --- RLS -------------------------------------------------------------------


def test_user_cannot_read_other_users_events(conn: psycopg.Connection) -> None:
    user_a, user_b = make_user(conn), make_user(conn)
    make_event(conn, user_a)
    make_event(conn, user_b)

    act_as(conn, user_a)
    rows = conn.execute("select user_id from events").fetchall()
    assert rows == [(user_a,)]


def test_user_cannot_write_events_as_another_user(conn: psycopg.Connection) -> None:
    user_a, user_b = make_user(conn), make_user(conn)
    song = make_song(conn)

    act_as(conn, user_a)
    with pytest.raises(errors.InsufficientPrivilege):
        conn.execute(
            "insert into events (user_id, song_id, type, client_ts) values (%s, %s, 'like', now())",
            (user_b, song),
        )


def test_user_only_sees_own_radios_and_tracks(conn: psycopg.Connection) -> None:
    user_a, user_b = make_user(conn), make_user(conn)
    radio_a = make_radio(conn, user_a, tracks=2)
    make_radio(conn, user_b, tracks=2)

    act_as(conn, user_a)
    assert conn.execute("select id from radios").fetchall() == [(radio_a,)]
    assert conn.execute("select distinct radio_id from radio_tracks").fetchall() == [(radio_a,)]


def test_signed_in_user_can_read_catalog(conn: psycopg.Connection) -> None:
    user = make_user(conn)
    make_song(conn)

    act_as(conn, user)
    count = conn.execute("select count(*) from songs").fetchone()
    assert count is not None and count[0] >= 1


def test_service_role_bypasses_rls(conn: psycopg.Connection) -> None:
    users = [make_user(conn), make_user(conn)]
    for user_id in users:
        make_event(conn, user_id)

    conn.execute("set local role service_role")
    count = conn.execute("select count(*) from events where user_id = any(%s)", (users,)).fetchone()
    assert count == (2,)


@pytest.mark.parametrize("table", ["likes", "bans"])
def test_user_only_sees_and_changes_own_likes_and_bans(
    conn: psycopg.Connection, table: str
) -> None:
    t = sql.Identifier(table)
    insert = sql.SQL("insert into {} (user_id, song_id) values (%s, %s)").format(t)
    user_a, user_b = make_user(conn), make_user(conn)
    song = make_song(conn)
    for user in (user_a, user_b):
        conn.execute(insert, (user, song))

    act_as(conn, user_a)
    assert conn.execute(sql.SQL("select user_id from {}").format(t)).fetchall() == [(user_a,)]
    conn.execute(sql.SQL("delete from {} where user_id = %s").format(t), (user_b,))  # no-op
    with pytest.raises(errors.InsufficientPrivilege), conn.transaction():  # savepoint
        conn.execute(insert, (user_b, song))

    conn.execute("reset role")
    count = conn.execute(
        sql.SQL("select count(*) from {} where user_id = %s").format(t), (user_b,)
    ).fetchone()
    assert count == (1,)


# --- song resolver (C1) ------------------------------------------------------


@pytest.mark.parametrize("table", ["lookup_cache", "unmatched_songs"])
@pytest.mark.parametrize("role", ["anon", "authenticated"])
def test_resolver_tables_are_service_role_only(
    conn: psycopg.Connection, table: str, role: str
) -> None:
    conn.execute(sql.SQL("set local role {}").format(sql.Identifier(role)))
    with pytest.raises(errors.InsufficientPrivilege):
        conn.execute(sql.SQL("select * from {}").format(sql.Identifier(table)))


def test_service_role_can_write_resolver_tables(conn: psycopg.Connection) -> None:
    conn.execute("set local role service_role")
    conn.execute(
        "insert into lookup_cache (source, key, found, value)"
        " values ('apple_isrc', 'ca:X', false, '[]')"
    )
    conn.execute(
        "insert into unmatched_songs (artist, title, reason) values ('A', 'T', 'not_found')"
    )
    assert conn.execute("select count(*) from lookup_cache").fetchone() == (1,)


def test_unmatched_reason_is_constrained(conn: psycopg.Connection) -> None:
    with pytest.raises(errors.CheckViolation):
        conn.execute("insert into unmatched_songs (artist, title, reason) values ('A', 'T', 'meh')")


# --- similar_artists -------------------------------------------------------


def make_artist(conn: psycopg.Connection, name: str = "Artist") -> uuid.UUID:
    mbid = uuid.uuid4()
    conn.execute("insert into artists (mbid, name) values (%s, %s)", (mbid, name))
    return mbid


def link_artists(conn: psycopg.Connection, a: uuid.UUID, b: uuid.UUID) -> None:
    conn.execute(
        "insert into similar_artists (artist_mbid, similar_artist_mbid, source, score, rank)"
        " values (%s, %s, 'listenbrainz', 1.5, 0)",
        (a, b),
    )


def test_artist_cannot_be_similar_to_itself(conn: psycopg.Connection) -> None:
    a = make_artist(conn)
    with pytest.raises(errors.CheckViolation):
        link_artists(conn, a, a)


def test_similar_artist_source_is_checked(conn: psycopg.Connection) -> None:
    a, b = make_artist(conn), make_artist(conn)
    with pytest.raises(errors.CheckViolation):
        conn.execute(
            "insert into similar_artists (artist_mbid, similar_artist_mbid, source, score, rank)"
            " values (%s, %s, 'spotify', 1, 0)",
            (a, b),
        )


def test_deleting_an_artist_deletes_its_similarity_links(conn: psycopg.Connection) -> None:
    a, b, c = make_artist(conn), make_artist(conn), make_artist(conn)
    link_artists(conn, a, b)
    link_artists(conn, c, a)
    conn.execute("delete from artists where mbid = %s", (a,))
    count = conn.execute(
        "select count(*) from similar_artists where %s in (artist_mbid, similar_artist_mbid)",
        (a,),
    ).fetchone()
    assert count == (0,)


def test_signed_in_user_can_read_but_not_write_similar_artists(conn: psycopg.Connection) -> None:
    a, b = make_artist(conn), make_artist(conn)
    link_artists(conn, a, b)

    act_as(conn, make_user(conn))
    rows = conn.execute(
        "select similar_artist_mbid from similar_artists where artist_mbid = %s", (a,)
    ).fetchall()
    assert rows == [(b,)]
    with pytest.raises(errors.InsufficientPrivilege):
        link_artists(conn, b, a)


# --- imports (0005) --------------------------------------------------------


def make_import(conn: psycopg.Connection, user_id: uuid.UUID) -> uuid.UUID:
    row = conn.execute(
        "insert into imports (user_id, source, consent_at) values (%s, 'spotify', now())"
        " returning id",
        (user_id,),
    ).fetchone()
    assert row is not None
    return row[0]


def test_import_progress_columns_and_updated_at(conn: psycopg.Connection) -> None:
    import_id = make_import(conn, make_user(conn))
    row = conn.execute(
        "select status, stats, error, playable_rows, plays_r2_key, finished_at, now()"
        " from imports where id = %s",
        (import_id,),
    ).fetchone()
    assert row is not None
    assert row[:6] == ("pending", {}, None, None, None, None)
    # The trigger sets updated_at on every update, whatever the update says.
    updated = conn.execute(
        "update imports set status = 'done', updated_at = '2000-01-01' where id = %s"
        " returning updated_at",
        (import_id,),
    ).fetchone()
    assert updated is not None and updated[0] == row[6]


def test_import_row_counts_cannot_be_negative(conn: psycopg.Connection) -> None:
    import_id = make_import(conn, make_user(conn))
    with pytest.raises(errors.CheckViolation):
        conn.execute("update imports set playable_rows = -1 where id = %s", (import_id,))


def test_user_only_sees_own_imports(conn: psycopg.Connection) -> None:
    mine, theirs = make_user(conn), make_user(conn)
    own = make_import(conn, mine)
    make_import(conn, theirs)
    act_as(conn, mine)
    rows = conn.execute("select id, stats from imports").fetchall()
    assert [r[0] for r in rows] == [own]
