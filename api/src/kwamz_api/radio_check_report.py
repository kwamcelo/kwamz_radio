"""Radio-check results report (read-only, local): `uv run python -m kwamz_api.radio_check_report`.

Reads the check files in data/radio-checks and scores each radio as the number of its
songs voted similar. A song in several radios counts for each. A short radio scores out
of the songs it showed, and its shortfall is listed. There is no pass mark: this only
counts. It never reads consent.jsonl, so it never sees tester names, and it writes nothing.

Options: `--folder DIR`, `--tester owner|testers|<id>|all` (default owner: the owner
votes on 20 songs per radio, testers on 10, so the two aren't summed unless asked),
`--json` for machine-readable output. See README.md ("Radio check report").
"""

import argparse
import json
import sys
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# Same value as kwamz_api.radio_checks.OWNER; kept here so the report loads nothing else.
OWNER = "owner"

# Pairs the owner compares, (a, b): labels off vs on, floor vs none, stand-in vs baseline.
PAIRS: list[tuple[str, str]] = [
    ("baseline", "baseline_labels"),
    ("stand_in", "stand_in_labels"),
    ("stand_in_personal", "stand_in_personal_labels"),
    ("baseline", "baseline_floor10"),
    ("baseline", "stand_in"),
    ("baseline", "stand_in_personal"),
]


@dataclass
class Score:
    yes: int = 0
    judged: int = 0
    shown: int = 0
    short_by: int = 0

    @property
    def unjudged(self) -> int:
        return self.shown - self.judged

    def add(self, other: "Score") -> None:
        self.yes += other.yes
        self.judged += other.judged
        self.shown += other.shown
        self.short_by += other.short_by

    def as_dict(self) -> dict[str, int]:
        return asdict(self) | {"unjudged": self.unjudged}


@dataclass(frozen=True)
class RadioResult:
    method: str
    score: Score
    seed_strategy: str | None
    stand_in_closeness: float | None
    model_version: str | None
    songs: tuple[str, ...]


@dataclass(frozen=True)
class CheckResult:
    id: str
    created_at: str
    tester: str
    seed_id: str
    seed: str  # "title — artist"
    radios: dict[str, RadioResult]
    votes: dict[str, bool]


@dataclass
class PairResult:
    a: str
    b: str
    checks: int = 0
    both: Score = field(default_factory=Score)
    only_a: Score = field(default_factory=Score)
    only_b: Score = field(default_factory=Score)


class Malformed(ValueError):
    pass


def load_checks(folder: Path) -> list[CheckResult]:
    """Every check file in `folder`, oldest first. Files that can't be read are skipped
    with a note naming only the file and the error type (messages can quote contents)."""
    checks = []
    for path in sorted(folder.glob("*.json")):
        try:
            checks.append(_check(json.loads(path.read_text())))
        except Malformed:
            print(f"skipped {path.name}: malformed", file=sys.stderr)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            print(f"skipped {path.name}: {type(exc).__name__}", file=sys.stderr)
    return sorted(checks, key=lambda c: (c.created_at, c.id))


def _need[T](value: Any, kind: type[T]) -> T:
    if not isinstance(value, kind):
        raise Malformed
    return value


def _check(record: Any) -> CheckResult:
    record = _need(record, dict)
    raw_votes = _need(record.get("votes") or {}, dict)
    # Only real booleans are votes.
    votes = {str(k): v for k, v in raw_votes.items() if isinstance(v, bool)}
    radios = {}
    for r in _need(record["radios"], list):
        r = _need(r, dict)
        method = _need(r["method"], str)
        # A song repeated within a radio counts once.
        songs = tuple(dict.fromkeys(str(s) for s in _need(r["songs"], list)))
        closeness = r.get("stand_in_closeness")
        if closeness is not None and (
            isinstance(closeness, bool) or not isinstance(closeness, int | float)
        ):
            raise Malformed
        strategy = r.get("seed_strategy")
        version = r.get("model_version")
        radios[method] = RadioResult(
            method=method,
            score=_score(songs, votes, short_by=int(r.get("short_by") or 0)),
            seed_strategy=None if strategy is None else str(strategy),
            stand_in_closeness=None if closeness is None else float(closeness),
            model_version=None if version is None else str(version),
            songs=songs,
        )
    seed = _need(record["seed"], dict)
    return CheckResult(
        id=str(record["id"]),
        created_at=str(record.get("created_at") or ""),
        tester=str(record.get("tester") or OWNER),  # early checks were all the owner's
        seed_id=str(seed["id"]),
        seed=f"{seed.get('title', '?')} — {seed.get('artist', '?')}",
        radios=radios,
        votes=votes,
    )


def _score(songs: Iterable[str], votes: dict[str, bool], short_by: int = 0) -> Score:
    songs = list(dict.fromkeys(songs))
    judged = [votes[s] for s in songs if s in votes]
    return Score(yes=sum(judged), judged=len(judged), shown=len(songs), short_by=short_by)


def select(checks: Sequence[CheckResult], tester: str) -> list[CheckResult]:
    if tester == "all":
        return list(checks)
    if tester == "testers":
        return [c for c in checks if c.tester != OWNER]
    return [c for c in checks if c.tester == tester]


def methods_of(checks: Iterable[CheckResult]) -> list[str]:
    """Methods in the order they first appear in PAIRS, then the rest alphabetically."""
    seen = {m for c in checks for m in c.radios}
    known = list(dict.fromkeys(m for pair in PAIRS for m in pair))
    return [m for m in known if m in seen] + sorted(seen - set(known))


def by_seed(checks: Iterable[CheckResult]) -> dict[str, list[CheckResult]]:
    seeds: dict[str, list[CheckResult]] = {}
    for c in checks:
        seeds.setdefault(c.seed_id, []).append(c)
    return seeds


def method_totals(checks: Sequence[CheckResult]) -> dict[str, dict[str, Any]]:
    totals: dict[str, dict[str, Any]] = {}
    for m in methods_of(checks):
        score = Score()
        seeds = set()
        n = 0
        for c in checks:
            if m in c.radios:
                score.add(c.radios[m].score)
                seeds.add(c.seed_id)
                n += 1
        totals[m] = score.as_dict() | {"seeds": len(seeds), "checks": n}
    return totals


def compare(checks: Iterable[CheckResult], a: str, b: str) -> PairResult:
    """Songs only in a, only in b, and in both, over the checks that have both radios."""
    pair = PairResult(a, b)
    for c in checks:
        if a not in c.radios or b not in c.radios:
            continue
        sa, sb = set(c.radios[a].songs), set(c.radios[b].songs)
        pair.checks += 1
        pair.both.add(_score(sa & sb, c.votes))
        pair.only_a.add(_score(sa - sb, c.votes))
        pair.only_b.add(_score(sb - sa, c.votes))
    return pair


def report(checks: Sequence[CheckResult]) -> dict[str, Any]:
    seeds = []
    for seed_checks in by_seed(checks).values():
        all_: dict[str, Score] = {}
        for c in seed_checks:
            for m, r in c.radios.items():
                all_.setdefault(m, Score()).add(r.score)
        seeds.append(
            {
                "seed_id": seed_checks[0].seed_id,
                "seed": seed_checks[0].seed,
                "checks": [_check_json(c) for c in seed_checks],
                "all": {m: s.as_dict() for m, s in all_.items()},
            }
        )
    pairs = []
    for a, b in PAIRS:
        overall = compare(checks, a, b)
        if not overall.checks:
            continue
        per_seed = [
            {"seed_id": sid, "seed": sc[0].seed} | _pair_json(compare(sc, a, b))
            for sid, sc in by_seed(checks).items()
        ]
        pairs.append(_pair_json(overall) | {"per_seed": [s for s in per_seed if s["checks"]]})
    return {
        "checks": len(checks),
        "seeds": seeds,
        "methods": method_totals(checks),
        "pairs": pairs,
    }


def _check_json(c: CheckResult) -> dict[str, Any]:
    return {
        "id": c.id,
        "created_at": c.created_at,
        "tester": c.tester,  # "owner" or a tester's random id, never a name
        "radios": {
            m: r.score.as_dict()
            | {
                "seed_strategy": r.seed_strategy,
                "stand_in_closeness": r.stand_in_closeness,
                "model_version": r.model_version,
            }
            for m, r in c.radios.items()
        },
    }


def _pair_json(p: PairResult) -> dict[str, Any]:
    return {
        "a": p.a,
        "b": p.b,
        "checks": p.checks,
        "both": p.both.as_dict(),
        "only_a": p.only_a.as_dict(),
        "only_b": p.only_b.as_dict(),
    }


# --- plain text ---


def _table(header: list[str], rows: list[list[str]]) -> str:
    widths = [max(len(str(x)) for x in col) for col in zip(header, *rows, strict=True)]
    lines = [header, ["-" * w for w in widths], *rows]
    return "\n".join(
        "  ".join(str(x).ljust(w) for x, w in zip(line, widths, strict=True)).rstrip()
        for line in lines
    )


def _fmt_closeness(x: float | None) -> str:
    return "-" if x is None else f"{x:.3f}"


def render(data: dict[str, Any], tester: str) -> str:
    out = [f"Radio checks: {data['checks']} (tester: {tester})"]
    if not data["checks"]:
        return out[0]
    rows: list[list[str]] = []
    order = list(data["methods"])
    for seed in data["seeds"]:
        several = len(seed["checks"]) > 1
        for c in seed["checks"]:
            who = "" if c["tester"] == OWNER else f" {c['tester'][:8]}"
            when = c["created_at"][:16].replace("T", " ") + who
            for m in [m for m in order if m in c["radios"]]:
                r = c["radios"][m]
                rows.append(
                    [
                        seed["seed"],
                        when,
                        m,
                        str(r["yes"]),
                        str(r["judged"]),
                        str(r["shown"]),
                        str(r["short_by"]),
                        str(r["unjudged"]),
                        r["seed_strategy"] or "-",
                        _fmt_closeness(r["stand_in_closeness"]),
                    ]
                )
        if several:
            for m in [m for m in order if m in seed["all"]]:
                r = seed["all"][m]
                rows.append(
                    [
                        seed["seed"],
                        "all",
                        m,
                        str(r["yes"]),
                        str(r["judged"]),
                        str(r["shown"]),
                        str(r["short_by"]),
                        str(r["unjudged"]),
                        "",
                        "",
                    ]
                )
    head = [
        "seed",
        "check",
        "method",
        "yes",
        "judged",
        "shown",
        "short",
        "unjudged",
        "seed_strategy",
        "closeness",
    ]
    out += ["", "Per seed and method", _table(head, rows)]

    rows = [
        [
            m,
            str(t["yes"]),
            str(t["judged"]),
            str(t["shown"]),
            str(t["short_by"]),
            str(t["unjudged"]),
            str(t["seeds"]),
            str(t["checks"]),
        ]
        for m, t in data["methods"].items()
    ]
    head = ["method", "yes", "judged", "shown", "short", "unjudged", "seeds", "checks"]
    out += ["", "Per method, all seeds", _table(head, rows)]

    if data["pairs"]:
        rows = []
        for p in data["pairs"]:
            for s in [p, *p["per_seed"]]:
                rows.append(
                    [
                        f"{p['a']} vs {p['b']}",
                        s.get("seed", "all seeds"),
                        str(s["checks"]),
                        _yjn(s["both"]),
                        _yjn(s["only_a"]),
                        _yjn(s["only_b"]),
                    ]
                )
        head = ["pair (a vs b)", "seed", "checks", "both", "only in a", "only in b"]
        out += [
            "",
            "Pairs: songs in both radios / only in a / only in b, as yes/judged/songs",
            _table(head, rows),
        ]
    return "\n".join(out)


def _yjn(s: dict[str, int]) -> str:
    return f"{s['yes']}/{s['judged']}/{s['shown']}"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m kwamz_api.radio_check_report")
    parser.add_argument("--folder", type=Path, default=Path("data/radio-checks"))
    parser.add_argument(
        "--tester",
        default=OWNER,
        help="owner (default), testers (everyone but the owner), a tester id, or all",
    )
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    args = parser.parse_args(argv)
    if not args.folder.is_dir():
        sys.exit(f"no such folder: {args.folder}")
    checks = select(load_checks(args.folder), args.tester)
    if not checks and args.tester not in (OWNER, "testers", "all"):
        print(f"no checks matched tester {args.tester!r}", file=sys.stderr)
    data = report(checks)
    print(json.dumps(data, indent=2) if args.json else render(data, args.tester))


if __name__ == "__main__":
    main()
