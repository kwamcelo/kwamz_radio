"""robots.txt rules, with the `*` and `$` wildcards MixesDB uses.

`urllib.robotparser` only matches plain prefixes, so it would read `Disallow: /*?action=`
as a literal path and allow `/w/api.php?action=query`. This follows Google's rules
instead: the rules of every group naming our User-Agent (else of every `*` group) are
merged, the longest matching rule wins, and Allow wins a tie.
"""

import contextlib
import re
from dataclasses import dataclass, field
from urllib.parse import unquote, urlsplit


@dataclass
class _Group:
    agents: list[str] = field(default_factory=list)
    rules: list[tuple[bool, str]] = field(default_factory=list)  # (allow, pattern)
    crawl_delay: float | None = None


def _pattern(rule: str) -> re.Pattern[str]:
    anchored = rule.endswith("$")
    body = re.escape(rule.removesuffix("$")).replace(r"\*", ".*")
    return re.compile(body + ("$" if anchored else ""))


class Robots:
    def __init__(self, text: str, user_agent: str) -> None:
        groups: list[_Group] = []
        current: _Group | None = None
        in_agents = False
        for raw in text.splitlines():
            line = raw.split("#", 1)[0].strip()
            if ":" not in line:
                continue
            key, value = (part.strip() for part in line.split(":", 1))
            key = key.lower()
            if key == "user-agent":
                if current is None or not in_agents:
                    current = _Group()
                    groups.append(current)
                current.agents.append(value.lower())
                in_agents = True
                continue
            in_agents = False
            if current is None:
                continue
            if key in ("allow", "disallow") and value:
                current.rules.append((key == "allow", value))
            elif key == "crawl-delay":
                with contextlib.suppress(ValueError):
                    current.crawl_delay = float(value)
        chosen = _pick(groups, user_agent)
        delays = [g.crawl_delay for g in chosen if g.crawl_delay is not None]
        self._crawl_delay = max(delays) if delays else None
        # Each rule also in its decoded spelling ("Category%3ADate" -> "Category:Date").
        self._rules = [
            (allow, len(spelling), _pattern(spelling))
            for group in chosen
            for allow, p in group.rules
            for spelling in {p, _decode(p)}
        ]

    @property
    def crawl_delay(self) -> float | None:
        return self._crawl_delay

    def allowed(self, url: str) -> bool:
        """Whether our User-Agent may fetch this URL (path + query)."""
        parts = urlsplit(url)
        target = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
        # A URL may be percent-encoded or not: it is refused when either spelling is.
        return all(self._allowed(t) for t in {target, _decode(target)})

    def _allowed(self, target: str) -> bool:
        best: tuple[int, bool] | None = None
        for allow, length, pattern in self._rules:
            if pattern.match(target) and (best is None or (length, allow) > best):
                best = (length, allow)
        return best is None or best[1]


def _decode(text: str) -> str:
    """Percent-decoded, except "%3F": a "?" inside a title ("Who%3F") isn't a query."""
    return unquote(re.sub("%3[Ff]", "%253F", text))


def _pick(groups: list[_Group], user_agent: str) -> list[_Group]:
    """Every group naming our product token ("name" in "name/1.0 (...)"), else every `*`
    group, else none (no rules)."""
    product = user_agent.split("/", 1)[0].split()[0].lower() if user_agent.strip() else ""
    named = [g for g in groups if product in g.agents]
    return named or [g for g in groups if "*" in g.agents]
