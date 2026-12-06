"""Radio-check report: scores from check files, read-only, no tester names."""

import json
from pathlib import Path
from typing import Any

import pytest

from kwamz_api import radio_checks
from kwamz_api.radio_check_report import OWNER, compare, load_checks, main, report, select

SEED_A = {"id": "seed-a", "title": "Dreams", "artist": "Prospa"}
SEED_B = {"id": "seed-b", "title": "Hold On", "artist": "The Internet"}


def radio(method: str, songs: list[str], short_by: int = 0, **extra: Any) -> dict[str, Any]:
    return {
        "label": "Radio ?",
        "method": method,
        "model_version": "m+hw2",
        "seed_strategy": "known",
        "songs": songs,
        "short_by": short_by,
    } | extra


def write_check(
    folder: Path,
    check_id: str,
    seed: dict[str, str],
    radios: list[dict[str, Any]],
    votes: dict[str, Any],
    created_at: str = "2026-12-01T10:00:00+00:00",
    tester: str = OWNER,
) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    record = {
        "id": check_id,
        "tester": tester,
        "created_at": created_at,
        "seed": seed,
        "songs_per_radio": 4,
        "radios": radios,
        "songs": {},
        "votes": votes,
    }
    (folder / f"{check_id}.json").write_text(json.dumps(record))


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    folder = tmp_path / "radio-checks"
    # Seed A, checked twice; the second check is half voted and has no labels radio.
    write_check(
        folder,
        "c1",
        SEED_A,
        [
            radio("baseline", ["s1", "s2", "s3", "s4"]),
            radio("baseline_labels", ["s1", "s2", "s5"], short_by=1),
            radio("stand_in", ["s1", "s6", "s7", "s8"], stand_in_closeness=0.8123),
        ],
        {"s1": True, "s2": False, "s3": True, "s4": False, "s5": True, "s6": True, "s7": False},
    )
    write_check(
        folder,
        "c2",
        SEED_A,
        [radio("baseline", ["t1", "t2", "t3", "t4"]), radio("stand_in", ["t1", "t5"], 2)],
        {"t1": True, "t2": True},
        created_at="2026-12-03T10:00:00+00:00",
    )
    write_check(
        folder,
        "c3",
        SEED_B,
        [radio("baseline", ["u1", "u2", "u3", "u4"])],
        {"u1": True, "u3": True, "u4": False},
        created_at="2026-12-02T10:00:00+00:00",
    )
    # A tester's check (10 songs per radio in real checks) and their consent record.
    write_check(
        folder,
        "c4",
        SEED_A,
        [radio("baseline", ["v1", "v2"])],
        {"v1": True, "v2": True},
        tester="0f3b9c2e-tester",
    )
    (folder / "consent.jsonl").write_text(json.dumps({"name": "Jane Tester"}) + "\n")
    return folder


def test_owner_constant_matches_radio_checks() -> None:
    assert OWNER == radio_checks.OWNER


def test_scores_each_radio_song_by_song(folder: Path) -> None:
    c1 = next(c for c in load_checks(folder) if c.id == "c1")
    base, labels, stand_in = (
        c1.radios[m].score for m in ("baseline", "baseline_labels", "stand_in")
    )
    assert (base.yes, base.judged, base.shown, base.short_by, base.unjudged) == (2, 4, 4, 0, 0)
    # A short radio scores out of what it showed, and s1 counts in every radio it's in.
    assert (labels.yes, labels.judged, labels.shown, labels.short_by) == (2, 3, 3, 1)
    assert (stand_in.yes, stand_in.judged, stand_in.unjudged) == (2, 3, 1)
    assert c1.radios["stand_in"].stand_in_closeness == 0.8123


def test_tester_filter(folder: Path) -> None:
    checks = load_checks(folder)
    assert [c.id for c in select(checks, "owner")] == ["c1", "c3", "c2"]  # by date
    assert [c.id for c in select(checks, "testers")] == ["c4"]
    assert [c.id for c in select(checks, "0f3b9c2e-tester")] == ["c4"]
    assert len(select(checks, "all")) == 4


def test_several_checks_for_a_seed_and_method_totals(folder: Path) -> None:
    data = report(select(load_checks(folder), OWNER))
    seed_a = next(s for s in data["seeds"] if s["seed_id"] == "seed-a")
    assert [c["id"] for c in seed_a["checks"]] == ["c1", "c2"]
    # "all" sums both checks; the labels radio is only in c1.
    assert seed_a["all"]["baseline"] == {
        "yes": 4,
        "judged": 6,
        "shown": 8,
        "short_by": 0,
        "unjudged": 2,
    }
    assert seed_a["all"]["baseline_labels"]["shown"] == 3
    base = data["methods"]["baseline"]
    assert (base["yes"], base["judged"], base["seeds"], base["checks"]) == (6, 9, 2, 3)
    stand_in = data["methods"]["stand_in"]
    assert (stand_in["yes"], stand_in["short_by"], stand_in["seeds"]) == (3, 2, 1)


def test_pairs_compare_songs_within_each_check(folder: Path) -> None:
    checks = select(load_checks(folder), OWNER)
    labels = compare(checks, "baseline", "baseline_labels")
    assert labels.checks == 1  # c2 and c3 have no labels radio
    assert (labels.both.shown, labels.both.yes) == (2, 1)  # s1, s2
    assert (labels.only_a.shown, labels.only_a.yes, labels.only_a.judged) == (2, 1, 2)  # s3, s4
    assert (labels.only_b.shown, labels.only_b.yes) == (1, 1)  # s5
    stand_in = compare(checks, "baseline", "stand_in")
    assert stand_in.checks == 2
    assert (stand_in.only_b.shown, stand_in.only_b.yes, stand_in.only_b.unjudged) == (4, 1, 2)
    # Pairs with no check holding both radios are left out of the report.
    pairs = [(p["a"], p["b"]) for p in report(checks)["pairs"]]
    assert pairs == [("baseline", "baseline_labels"), ("baseline", "stand_in")]


def test_cli_text_and_json_never_show_tester_names(
    folder: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    main(["--folder", str(folder), "--tester", "all"])
    text = capsys.readouterr().out
    assert "Radio checks: 4" in text
    assert "Dreams — Prospa" in text and "0.812" in text
    assert "Jane" not in text
    main(["--folder", str(folder), "--json"])
    data = json.loads(capsys.readouterr().out)
    assert data["checks"] == 3
    assert "Jane" not in json.dumps(data)


def test_empty_folder(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["--folder", str(tmp_path)])
    assert capsys.readouterr().out.strip() == "Radio checks: 0 (tester: owner)"


def test_tester_check_as_written_by_radio_checks(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A tester check exactly as RadioChecks.create_for_tester writes it, next to the
    consent file add_tester appends to."""
    folder = tmp_path / "radio-checks"
    folder.mkdir()
    tester = "6b1f8f0e-3c1d-4f4e-9a57-0c2d7e1b9a11"
    ids = [f"00000000-0000-4000-8000-{i:012d}" for i in range(16)]
    seed = {"id": "11111111-1111-4111-8111-111111111111", "title": "Dreams", "artist": "Prospa"}
    record = {
        "id": "22222222-2222-4222-8222-222222222222",
        "tester": tester,
        "created_at": "2026-12-05T18:30:00.123456+00:00",
        "seed": seed,
        "songs_per_radio": radio_checks.TESTER_SONGS_PER_RADIO,
        "radios": [
            {
                "label": "Radio 1",
                "method": "baseline_labels",
                "model_version": "i2v-x+hw2+labels",
                "seed_strategy": "known",
                "songs": ids[4:12],
                "short_by": 2,
            },
            {
                "label": "Radio 2",
                "method": "baseline",
                "model_version": "i2v-x+hw2",
                "seed_strategy": "known",
                "songs": ids[0:10],
                "short_by": 0,
            },
        ],
        "songs": {i: {"id": i, "title": f"Song {i[-2:]}", "artist": "A"} for i in ids},
        "votes": {ids[0]: True, ids[4]: True, ids[5]: False, ids[11]: True},
    }
    (folder / f"{record['id']}.json").write_text(json.dumps(record, indent=2))
    consent = {
        "tester": tester,
        "first_name": "Jane",
        "last_name": "Tester",
        "consented_at": "2026-12-05T18:29:00+00:00",
        "consent_sha256": "0" * 64,
    }
    (folder / radio_checks.CONSENT_FILE).write_text(json.dumps(consent) + "\n")

    main(["--folder", str(folder), "--tester", "testers", "--json"])
    data = json.loads(capsys.readouterr().out)
    assert data["methods"]["baseline"] == {
        "yes": 2,
        "judged": 3,
        "shown": 10,
        "short_by": 0,
        "unjudged": 7,
        "seeds": 1,
        "checks": 1,
    }
    assert data["methods"]["baseline_labels"]["shown"] == 8
    assert data["methods"]["baseline_labels"]["short_by"] == 2
    (pair,) = data["pairs"]
    assert (pair["a"], pair["b"]) == ("baseline", "baseline_labels")
    assert pair["both"] == {"yes": 1, "judged": 2, "shown": 6, "short_by": 0, "unjudged": 4}
    assert (pair["only_a"]["yes"], pair["only_a"]["shown"]) == (1, 4)
    assert (pair["only_b"]["yes"], pair["only_b"]["shown"]) == (1, 2)
    main(["--folder", str(folder), "--tester", tester])
    text = capsys.readouterr().out
    assert "Radio checks: 1" in text
    assert "Jane" not in text and "Tester" not in text
    # The owner's default view leaves tester checks out.
    main(["--folder", str(folder)])
    assert "Radio checks: 0" in capsys.readouterr().out


def test_malformed_files_are_skipped_without_their_contents(
    folder: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (folder / "list.json").write_text("[]")
    (folder / "dir.json").mkdir()
    (folder / "broken.json").write_text('{"secret text')
    (folder / "radios.json").write_text(json.dumps({"id": "x", "seed": SEED_A, "radios": {}}))
    bad_closeness = radio("stand_in", ["w1"], stand_in_closeness="secret text")
    write_check(folder, "closeness", SEED_A, [bad_closeness], {})
    # Null votes are no votes; non-boolean votes are skipped; a repeated song counts once.
    write_check(folder, "nullvotes", SEED_B, [radio("baseline", ["n1"])], {})
    record = json.loads((folder / "nullvotes.json").read_text()) | {"votes": None}
    (folder / "nullvotes.json").write_text(json.dumps(record))
    write_check(
        folder,
        "odd",
        SEED_B,
        [radio("stand_in", ["o1", "o1", "o2", "o3"])],
        {"o1": True, "o2": "yes", "o3": 1},
    )
    checks = {c.id: c for c in load_checks(folder)}
    err = capsys.readouterr().err
    for name in ("list.json", "dir.json", "broken.json", "radios.json", "closeness.json"):
        assert f"skipped {name}" in err
    assert "secret" not in err
    assert {"c1", "c2", "c3", "c4", "nullvotes", "odd"} == set(checks)
    assert checks["nullvotes"].radios["baseline"].score.judged == 0
    odd = checks["odd"].radios["stand_in"].score
    assert (odd.yes, odd.judged, odd.shown) == (1, 1, 3)
    main(["--folder", str(folder), "--tester", "all"])  # renders without crashing
    assert "secret" not in capsys.readouterr().out


def test_consent_file_is_never_read(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    read: list[Path] = []
    original = Path.read_text

    def spy(self: Path, *args: Any, **kwargs: Any) -> str:
        read.append(self)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", spy)
    main(["--folder", str(folder), "--tester", "all", "--json"])
    assert read
    assert folder / "consent.jsonl" not in read
    assert all(p.suffix == ".json" for p in read)


def test_cli_testers_and_unknown_tester(folder: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["--folder", str(folder), "--tester", "testers", "--json"])
    data = json.loads(capsys.readouterr().out)
    assert data["checks"] == 1
    assert data["seeds"][0]["checks"][0]["tester"] == "0f3b9c2e-tester"
    main(["--folder", str(folder), "--tester", "nobody"])
    out = capsys.readouterr()
    assert "no checks matched tester 'nobody'" in out.err
    assert "Radio checks: 0" in out.out


def test_rendered_all_line_and_null_closeness(
    folder: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    no_stand_in = radio("stand_in", ["x1"], seed_strategy=None, stand_in_closeness=None)
    write_check(folder, "c5", SEED_B, [no_stand_in], {"x1": False})
    main(["--folder", str(folder)])
    rows = [line.split() for line in capsys.readouterr().out.splitlines()]
    # seed (3 words), "all", method, yes, judged, shown, short, unjudged
    assert ["Dreams", "—", "Prospa", "all", "baseline", "4", "6", "8", "0", "2"] in rows
    assert ["Dreams", "—", "Prospa", "all", "stand_in", "3", "4", "6", "2", "2"] in rows
    hold_on = [r for r in rows if r[:5] == ["Hold", "On", "—", "The", "Internet"]]
    stand_in_b = next(r for r in hold_on if "stand_in" in r)
    assert stand_in_b[-2:] == ["-", "-"]  # no seed_strategy, no closeness


def test_per_seed_pair_values(folder: Path) -> None:
    data = report(select(load_checks(folder), OWNER))
    pair = next(p for p in data["pairs"] if (p["a"], p["b"]) == ("baseline", "stand_in"))
    assert [s["seed_id"] for s in pair["per_seed"]] == ["seed-a"]  # seed B has no stand_in
    seed_a = pair["per_seed"][0]
    assert seed_a["seed"] == "Dreams — Prospa"
    assert seed_a["checks"] == 2
    assert seed_a["both"] == {"yes": 2, "judged": 2, "shown": 2, "short_by": 0, "unjudged": 0}
    assert seed_a["only_a"] == {"yes": 2, "judged": 4, "shown": 6, "short_by": 0, "unjudged": 2}
    assert seed_a["only_b"] == {"yes": 1, "judged": 2, "shown": 4, "short_by": 0, "unjudged": 2}


def test_personal_and_floor_pairs(tmp_path: Path) -> None:
    folder = tmp_path / "checks"
    write_check(
        folder,
        "p1",
        SEED_A,
        [
            radio("baseline", ["a", "b"]),
            radio("baseline_floor10", ["a", "c"]),
            radio("stand_in_personal", ["d", "e"], seed_strategy="fallback_personal"),
            radio("stand_in_personal_labels", ["d"], short_by=1),
        ],
        {"a": True, "b": False, "c": True, "d": True, "e": True},
    )
    pairs = {(p["a"], p["b"]): p for p in report(load_checks(folder))["pairs"]}
    assert set(pairs) == {
        ("baseline", "baseline_floor10"),
        ("stand_in_personal", "stand_in_personal_labels"),
        ("baseline", "stand_in_personal"),
    }
    floor = pairs["baseline", "baseline_floor10"]
    assert (floor["both"]["yes"], floor["only_a"]["yes"], floor["only_b"]["yes"]) == (1, 0, 1)
    labels = pairs["stand_in_personal", "stand_in_personal_labels"]
    assert (labels["both"]["shown"], labels["only_a"]["yes"], labels["only_b"]["shown"]) == (
        1,
        1,
        0,
    )
    personal = pairs["baseline", "stand_in_personal"]
    assert (personal["both"]["shown"], personal["only_b"]["yes"]) == (0, 2)
