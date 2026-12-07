"""Deleting a radio-check tester's data by name or ID (local command)."""

import fcntl
import json
import uuid
from pathlib import Path
from uuid import UUID

import pytest

from kwamz_api import radio_check_testers
from kwamz_api.radio_check_report import main as report_main
from kwamz_api.radio_check_testers import CONSENT_NEW, main
from kwamz_api.radio_checks import CONSENT_FILE, CONSENT_LOCK, OWNER


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    path = tmp_path / "radio-checks"
    path.mkdir()
    return path


def consent(folder: Path, first: str, last: str, at: str = "2026-12-01T10:00:00+00:00") -> str:
    tester = str(uuid.uuid4())
    line = {
        "tester": tester,
        "first_name": first,
        "last_name": last,
        "consented_at": at,
        "consent_sha256": "0" * 64,
    }
    with (folder / CONSENT_FILE).open("a") as f:
        f.write(json.dumps(line) + "\n")
    return tester


def check(folder: Path, tester: str, suffix: str = ".json") -> Path:
    check_id = str(uuid.uuid4())
    record = {
        "id": check_id,
        "tester": tester,
        "created_at": "2026-12-02T10:00:00+00:00",
        "seed": {"id": "seed-a", "title": "Dreams", "artist": "Prospa"},
        "songs_per_radio": 10,
        "radios": [
            {
                "label": "Radio 1",
                "method": "baseline",
                "model_version": "m+hw2",
                "seed_strategy": "known",
                "songs": ["s1"],
                "short_by": 9,
            }
        ],
        "songs": {},
        "votes": {"s1": True},
    }
    path = folder / f"{check_id}{suffix}"
    path.write_text(json.dumps(record))
    return path


def consent_ids(folder: Path) -> list[str]:
    return [json.loads(line)["tester"] for line in (folder / CONSENT_FILE).open()]


def test_deletes_one_tester_and_leaves_the_others(
    folder: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ada = consent(folder, "Ada", "Lovelace")
    grace = consent(folder, "Grace", "Hopper")
    ada_check = check(folder, ada)
    ada_leftover = check(folder, ada, suffix=".tmp")  # a write that never finished
    grace_check = check(folder, grace)
    owner_check = check(folder, OWNER)

    main(["delete", "--first", "  ada ", "--last", "LOVELACE", "--folder", str(folder), "--yes"])

    out = capsys.readouterr().out
    assert ada in out and "Grace" not in out and "Hopper" not in out
    assert "1 consent line(s), 2 check(s)" in out
    assert not ada_check.exists() and not ada_leftover.exists()
    assert grace_check.exists() and owner_check.exists()
    assert consent_ids(folder) == [grace]
    assert not (folder / CONSENT_NEW).exists()

    # The report still reads what's left.
    report_main(["--folder", str(folder), "--tester", "all", "--json"])
    assert json.loads(capsys.readouterr().out)["checks"] == 2


def test_the_same_name_twice_deletes_both_ids(
    folder: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first = consent(folder, "Ada", "Lovelace")
    # Another Unicode form of the same name (fullwidth letters), other case and spacing.
    second = consent(folder, "ａｄａ", "lovelace ", at="2026-12-03T10:00:00+00:00")
    keep = consent(folder, "Ada", "Byron")
    for tester in (first, first, second):
        check(folder, tester)
    kept = check(folder, keep)

    main(["delete", "--first", "Ada", "--last", "Lovelace", "--folder", str(folder), "--yes"])

    out = capsys.readouterr().out
    assert "2 tester ID(s)" in out and first in out and second in out
    assert "checks: 2" in out and "checks: 1" in out
    assert "2 consent line(s), 3 check(s)" in out
    assert [p.name for p in folder.glob("*.json")] == [kept.name]
    assert consent_ids(folder) == [keep]


def test_no_match_exits_non_zero_without_names(
    folder: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    consent(folder, "Grace", "Hopper")
    before = (folder / CONSENT_FILE).read_text()

    with pytest.raises(SystemExit) as exc:
        main(["delete", "--first", "Ada", "--last", "Lovelace", "--folder", str(folder), "--yes"])

    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert "no tester with that name" in captured.err
    assert "Grace" not in captured.out + captured.err
    assert (folder / CONSENT_FILE).read_text() == before


def test_asks_for_the_name_and_before_deleting(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ada = consent(folder, "Ada", "Lovelace")
    path = check(folder, ada)
    answers = iter(["Ada", "Lovelace", "n", "Ada", "Lovelace", "y"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(answers))

    with pytest.raises(SystemExit) as exc:
        main(["delete", "--folder", str(folder)])

    assert exc.value.code == 1
    assert path.exists() and ada in (folder / CONSENT_FILE).read_text()

    main(["delete", "--folder", str(folder)])
    assert not path.exists() and (folder / CONSENT_FILE).read_text() == ""


def test_damaged_consent_lines(folder: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ada = consent(folder, "Ada", "Lovelace")
    with (folder / CONSENT_FILE).open("a") as f:
        f.write('{"tester": "x", "first_name": "ADA", "last_name": "Lovelace"\n')  # cut off
        f.write('{"tester": "y", "first_name": "Grace", "last_name": "Hop\n')
    grace = consent(folder, "Grace", "Hopper")

    main(["delete", "--first", "Ada", "--last", "Lovelace", "--folder", str(folder), "--yes"])

    captured = capsys.readouterr()
    assert "2 consent line(s)" in captured.out
    assert "1 unreadable consent line(s) kept; check by hand" in captured.err
    assert "Grace" not in captured.out + captured.err
    lines = (folder / CONSENT_FILE).read_text().splitlines()
    assert len(lines) == 2 and ada not in lines[0] and "Grace" in lines[0]
    assert json.loads(lines[1])["tester"] == grace


def test_delete_by_id_for_checks_without_consent(
    folder: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    orphan = str(UUID(int=7))
    orphan_check = check(folder, orphan)
    grace = consent(folder, "Grace", "Hopper")
    grace_check = check(folder, grace)
    owner_check = check(folder, OWNER)

    main(["delete", "--id", orphan, "--folder", str(folder), "--yes"])

    assert "0 consent line(s), 1 check(s)" in capsys.readouterr().out
    assert not orphan_check.exists() and grace_check.exists()
    assert consent_ids(folder) == [grace]

    for bad in (OWNER, orphan):  # never the owner; an ID with nothing left
        with pytest.raises(SystemExit) as exc:
            main(["delete", "--id", bad, "--folder", str(folder), "--yes"])
        assert exc.value.code == 1
    assert owner_check.exists()


def test_consent_file_is_replaced_atomically_under_the_lock(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ada = consent(folder, "Ada", "Lovelace")
    grace = consent(folder, "Grace", "Hopper")
    before = (folder / CONSENT_FILE).read_text()
    replaced: list[tuple[str, str, bool]] = []

    def failing_replace(src: Path, dst: Path) -> None:
        # Is the lock held? Another process can't take it now.
        with (folder / CONSENT_LOCK).open() as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = False
            except BlockingIOError:
                locked = True
        replaced.append((Path(src).name, Path(dst).name, locked))
        raise OSError("disk full")

    monkeypatch.setattr(radio_check_testers.os, "replace", failing_replace)
    with pytest.raises(OSError):
        radio_check_testers.remove_consents(folder, {ada})

    # Written to a new file and renamed over it: a failure leaves the old file.
    assert replaced == [(CONSENT_NEW, CONSENT_FILE, True)]
    assert (folder / CONSENT_FILE).read_text() == before
    monkeypatch.undo()
    assert radio_check_testers.remove_consents(folder, {ada}) == 1
    assert consent_ids(folder) == [grace]


def test_list_shows_ids_and_counts_and_names_only_when_asked(
    folder: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ada = consent(folder, "Ada", "Lovelace")
    check(folder, ada)
    check(folder, ada)
    check(folder, OWNER)
    orphan = str(UUID(int=7))
    check(folder, orphan)

    main(["list", "--folder", str(folder)])
    out = capsys.readouterr().out
    assert "Testers: 2" in out
    assert ada in out and orphan in out and "no consent on file" in out
    assert "Ada" not in out and "Lovelace" not in out and OWNER not in out
    [ada_line] = [line for line in out.splitlines() if ada in line]
    assert ada_line.split()[-1] == "2"

    main(["list", "--folder", str(folder), "--names"])
    assert "Ada Lovelace" in capsys.readouterr().out


def test_default_folder_is_the_settings_one(
    no_local_config: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "elsewhere"
    folder.mkdir()
    tester = consent(folder, "Ada", "Lovelace")
    monkeypatch.setenv("RADIO_CHECKS_DIR", str(folder))

    main(["delete", "--first", "Ada", "--last", "Lovelace", "--yes"])

    assert tester not in (folder / CONSENT_FILE).read_text()
