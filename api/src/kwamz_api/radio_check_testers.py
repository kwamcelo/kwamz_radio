"""Radio-check testers (local, owner only): `uv run python -m kwamz_api.radio_check_testers`.

`list` shows each tester ID with its consent time and number of checks; names only with
`--names` (they're private). `delete` removes everything about a tester who withdraws:
every consent with their name (case, spaces and Unicode forms don't matter; the same
person may have consented more than once, so several IDs) and their check files. Without
`--first`/`--last` it asks for the name, so it stays out of shell history. Two people with
the same name can't be told apart, so it lists the matches and asks first, unless `--yes`.
`delete --id` removes one tester ID's checks, e.g. those `list` shows without a consent.

Testers have no database rows: their radios are never saved. Check files go first and
the consent lines last, so an interrupted delete can be run again by name. The consent
file is rewritten under the same lock the API takes to add a consent.
"""

import argparse
import json
import os
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import UUID

from kwamz_api.radio_checks import CONSENT_FILE, OWNER, consent_lock
from kwamz_api.settings import Settings

# The rewritten consent file before it's renamed over the old one. Not *.tmp or *.json,
# which are check files.
CONSENT_NEW = ".consent.jsonl.new"


@dataclass(frozen=True)
class Consent:
    tester: str
    first_name: str
    last_name: str
    consented_at: str


def normalise(name: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", name).split()).casefold()


def read_consents(folder: Path) -> list[Consent]:
    """Every readable consent line; damaged lines and "owner" are skipped."""
    return [c for line in _consent_lines(folder) if (c := _consent(line)) is not None]


def _consent_lines(folder: Path) -> list[str]:
    try:
        return (folder / CONSENT_FILE).read_text().splitlines(keepends=True)
    except FileNotFoundError:
        return []


def _consent(line: str) -> Consent | None:
    try:
        record = json.loads(line)
    except ValueError:
        return None
    if not isinstance(record, dict):
        return None
    tester = record.get("tester")
    if not isinstance(tester, str) or tester == OWNER:
        return None
    return Consent(
        tester=tester,
        first_name=str(record.get("first_name", "")),
        last_name=str(record.get("last_name", "")),
        consented_at=str(record.get("consented_at", "")),
    )


def check_files(folder: Path) -> dict[Path, str]:
    """Each tester's check file (and leftover temporary file) with its tester ID."""
    files = {}
    for path in sorted([*folder.glob("*.json"), *folder.glob("*.tmp")]):
        try:
            record: Any = json.loads(path.read_text())
        except (OSError, ValueError):
            print(f"skipped {path.name}: unreadable", file=sys.stderr)
            continue
        if isinstance(record, dict):
            tester = record.get("tester")
            if isinstance(tester, str) and tester != OWNER:
                files[path] = tester
    return files


def matching(folder: Path, first: str, last: str) -> list[Consent]:
    want = (normalise(first), normalise(last))
    return [
        c
        for c in read_consents(folder)
        if (normalise(c.first_name), normalise(c.last_name)) == want
    ]


def remove_consents(folder: Path, testers: set[str], name: tuple[str, str] | None = None) -> int:
    """Rewrites consent.jsonl without these testers' lines (new file + rename), under the
    consent lock. A damaged line is dropped when it holds `name`, else kept and counted
    on stderr. Returns the number of lines removed."""
    path = folder / CONSENT_FILE
    new = folder / CONSENT_NEW
    with consent_lock(folder):
        lines = _consent_lines(folder)
        keep, unreadable = [], 0
        for line in lines:
            consent = _consent(line)
            if consent is not None:
                if consent.tester not in testers:
                    keep.append(line)
            elif _tester_field(line) in testers:
                pass
            elif not line.strip():
                keep.append(line)
            elif name and all(normalise(n) in normalise(line) for n in name):
                pass  # damaged, but it holds the name: theirs
            else:
                keep.append(line)
                unreadable += 1
        if len(keep) == len(lines):
            removed = 0
        else:
            with new.open("w") as f:
                f.writelines(keep)
                f.flush()
                os.fsync(f.fileno())
            os.replace(new, path)
            removed = len(lines) - len(keep)
    if unreadable:
        print(f"{unreadable} unreadable consent line(s) kept; check by hand", file=sys.stderr)
    return removed


def _tester_field(line: str) -> str | None:
    """The tester of a line that parses but isn't a full consent (never "owner")."""
    try:
        record = json.loads(line)
    except ValueError:
        return None
    tester = record.get("tester") if isinstance(record, dict) else None
    return tester if isinstance(tester, str) and tester != OWNER else None


def list_testers(folder: Path, names: bool) -> None:
    consents = read_consents(folder)
    checks = Counter(check_files(folder).values())
    seen: set[str] = set()
    rows = []
    for c in consents:
        if c.tester in seen:
            continue
        seen.add(c.tester)
        name = f"  {c.first_name} {c.last_name}" if names else ""
        rows.append(f"{c.tester}  {c.consented_at or '?':32}  {checks[c.tester]:>3}{name}")
    # Checks whose consent is gone: delete them with `delete --id`.
    for tester in sorted(set(checks) - seen):
        rows.append(f"{tester}  {'(no consent on file)':32}  {checks[tester]:>3}")
    print(f"Testers: {len(rows)}")
    if rows:
        print(f"{'tester':36}  {'consented at':32}  checks" + ("  name" if names else ""))
        print("\n".join(rows))


def _confirm(yes: bool) -> bool:
    if yes:
        return True
    try:
        answer = input("Delete everything about them? [y/N] ")
    except EOFError:
        answer = ""
    if answer.strip().lower() in ("y", "yes"):
        return True
    print("nothing deleted", file=sys.stderr)
    return False


def _delete(
    folder: Path, testers: list[str], files: dict[Path, str], name: tuple[str, str] | None
) -> None:
    removed = [p for p, t in files.items() if t in testers]
    for path in removed:
        path.unlink(missing_ok=True)
    lines = remove_consents(folder, set(testers), name)
    print(f"deleted {len(testers)} tester ID(s): {lines} consent line(s), {len(removed)} check(s)")


def delete_by_name(folder: Path, first: str, last: str, yes: bool) -> int:
    matches = matching(folder, first, last)
    if not matches:
        print("no tester with that name", file=sys.stderr)
        return 1
    testers = list(dict.fromkeys(c.tester for c in matches))
    files = check_files(folder)
    counts = Counter(files.values())
    print(f"{len(testers)} tester ID(s) with that name:")
    for c in matches:
        print(f"  {c.tester}  consented {c.consented_at or '?'}  checks: {counts[c.tester]}")
    if not _confirm(yes):
        return 1
    _delete(folder, testers, files, (first, last))
    return 0


def delete_by_id(folder: Path, tester: str, yes: bool) -> int:
    try:
        tester = str(UUID(tester))
    except ValueError:
        print("not a tester ID", file=sys.stderr)
        return 1
    files = check_files(folder)
    checks = sum(t == tester for t in files.values())
    consents = sum(c.tester == tester for c in read_consents(folder))
    if not checks and not consents:
        print("no tester with that ID", file=sys.stderr)
        return 1
    print(f"  {tester}  consents: {consents}  checks: {checks}")
    if not _confirm(yes):
        return 1
    _delete(folder, [tester], files, None)
    return 0


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m kwamz_api.radio_check_testers")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("list", "delete"):
        command = commands.add_parser(name)
        command.add_argument("--folder", type=Path, help="default: RADIO_CHECKS_DIR")
    commands.choices["list"].add_argument("--names", action="store_true", help="show names")
    delete = commands.choices["delete"]
    delete.add_argument("--first", help="asked for when left out")
    delete.add_argument("--last", help="asked for when left out")
    delete.add_argument("--id", help="one tester ID instead of a name (never owner)")
    delete.add_argument("--yes", action="store_true", help="don't ask first")
    args = parser.parse_args(argv)
    folder: Path = args.folder or Settings().radio_checks_dir
    if not folder.is_dir():
        sys.exit(f"no such folder: {folder}")
    if args.command == "list":
        list_testers(folder, args.names)
        return
    if args.id is not None:
        if args.first is not None or args.last is not None:
            sys.exit("give --id or a name, not both")
        code = delete_by_id(folder, args.id, args.yes)
    else:
        first = args.first if args.first is not None else input("First name: ")
        last = args.last if args.last is not None else input("Last name: ")
        if not normalise(first) or not normalise(last):
            sys.exit("a first and a last name are needed")
        code = delete_by_name(folder, first, last, args.yes)
    if code:
        sys.exit(code)


if __name__ == "__main__":
    main()
