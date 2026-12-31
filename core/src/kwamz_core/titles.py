"""What a song's title says about which version it is: instrumental, live.

Nothing else in the data says so (the model learns from what's played together, not
from sound), so the title is the only signal.

- Instrumental: the word "instrumental" anywhere ("Song (Instrumental)", "Song -
  Instrumental Version"), or "inst" after a bracket or dash ("Song (Inst.)", "song -
  inst"). "Instinct" is not "inst".
- Live: the word "live" inside brackets ("Song (Live)", "Song (Live @ San Siro 2025)",
  "Song (Apple Music Live)") or after a spaced dash ("Song - Live at Wembley"). A title
  that is about living ("Live and Let Die", "Reasons to Live") is not live.
"""

import re
from dataclasses import dataclass

# Each rule twice: Python's `re` (also run by pyarrow's RE2) and PostgreSQL's
# case-insensitive `~*`, where a word boundary is \y, not \b.
INSTRUMENTAL = re.compile(r"\binstrumental\b|[(\[\-–—]\s*inst\b", re.IGNORECASE)
INSTRUMENTAL_PG = r"\yinstrumental\y|[(\[–—-]\s*inst\y"
LIVE = re.compile(r"[(\[][^)\]]*\blive\b|\s[\-–—]\s.*\blive\b", re.IGNORECASE)
LIVE_PG = r"[(\[][^)\]]*\ylive\y|\s[–—-]\s.*\ylive\y"


def is_instrumental(title: str | None) -> bool:
    return bool(title) and INSTRUMENTAL.search(title or "") is not None


def is_live(title: str | None) -> bool:
    return bool(title) and LIVE.search(title or "") is not None


@dataclass(frozen=True)
class Versions:
    """Which versions a radio's songs may be. For each kind: True, only that kind;
    False, none of it; None, either."""

    instrumental: bool | None = None
    live: bool | None = None


def matching(seed_title: str | None) -> Versions:
    """The version match: an instrumental seed gets only instrumentals and any other seed
    none; a live seed may get live versions, any other seed none."""
    return Versions(
        instrumental=is_instrumental(seed_title),
        live=None if is_live(seed_title) else False,
    )
