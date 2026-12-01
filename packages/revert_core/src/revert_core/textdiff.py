"""Added / removed text between two revisions of a page (Stage 2 input, SPEC §8).

Wikitext paragraphs are single long lines, so a line diff alone would report a
whole paragraph as "added" when one word changed. The diff is therefore two-level:

1. **Lines.** Common leading and trailing lines are stripped first (an edit
   usually touches one region, so what is left is small), then
   ``difflib.SequenceMatcher`` aligns the rest.
2. **Words.** Each replaced block is diffed again token by token, so only the
   changed words count as added / removed. Blocks larger than
   ``word_diff_max_chars`` are taken whole (bounds CPU on huge rewrites).

Pure functions: the worker and ml/train_stage2.py share this exact code.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher

# Words, runs of whitespace, and single punctuation characters.
_TOKEN = re.compile(r"\s+|\w+|[^\w\s]")


@dataclass(frozen=True)
class TextDiff:
    """What an edit added and removed. Fragments are joined with newlines."""

    added: str
    removed: str
    old_chars: int  # length of the parent revision's text
    new_chars: int  # length of this revision's text

    def as_dict(self) -> dict[str, str | int]:
        return {
            "added": self.added,
            "removed": self.removed,
            "old_chars": self.old_chars,
            "new_chars": self.new_chars,
        }


def _trim_common(a: Sequence[str], b: Sequence[str]) -> tuple[int, int]:
    """(prefix, suffix) lengths shared by both sequences (non-overlapping)."""
    n = min(len(a), len(b))
    pre = 0
    while pre < n and a[pre] == b[pre]:
        pre += 1
    suf = 0
    while suf < n - pre and a[len(a) - 1 - suf] == b[len(b) - 1 - suf]:
        suf += 1
    return pre, suf


def _diff_tokens(a: Sequence[str], b: Sequence[str], max_cells: int) -> tuple[list[str], list[str]]:
    """Removed and added fragments between two token (or line) sequences."""
    pre, suf = _trim_common(a, b)
    a_mid, b_mid = a[pre : len(a) - suf], b[pre : len(b) - suf]
    if not a_mid or not b_mid or len(a_mid) * len(b_mid) > max_cells:
        removed = [_join(a_mid)] if a_mid else []
        added = [_join(b_mid)] if b_mid else []
        return removed, added
    removed, added = [], []
    matcher = SequenceMatcher(None, a_mid, b_mid, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag in ("replace", "delete"):
            removed.append(_join(a_mid[i1:i2]))
        if tag in ("replace", "insert"):
            added.append(_join(b_mid[j1:j2]))
    return removed, added


def _join(parts: Sequence[str]) -> str:
    return "".join(parts)


def diff_texts(
    old: str, new: str, word_diff_max_chars: int = 20_000, max_cells: int = 4_000_000
) -> TextDiff:
    """Added and removed text of the edit ``old`` -> ``new``."""
    a = old.splitlines(keepends=True)
    b = new.splitlines(keepends=True)
    pre, suf = _trim_common(a, b)
    a_mid, b_mid = a[pre : len(a) - suf], b[pre : len(b) - suf]
    removed: list[str] = []
    added: list[str] = []
    opcodes: Sequence[tuple[str, int, int, int, int]]
    if not a_mid and not b_mid:
        opcodes = []
    elif not a_mid:
        opcodes = [("insert", 0, 0, 0, len(b_mid))]
    elif not b_mid:
        opcodes = [("delete", 0, len(a_mid), 0, 0)]
    elif len(a_mid) * len(b_mid) <= max_cells:
        opcodes = SequenceMatcher(None, a_mid, b_mid, autojunk=False).get_opcodes()
    else:  # too big to align: everything in between changed
        opcodes = [("replace", 0, len(a_mid), 0, len(b_mid))]
    for tag, i1, i2, j1, j2 in opcodes:
        old_block, new_block = _join(a_mid[i1:i2]), _join(b_mid[j1:j2])
        if tag == "replace" and len(old_block) + len(new_block) <= word_diff_max_chars:
            r, ad = _diff_tokens(_TOKEN.findall(old_block), _TOKEN.findall(new_block), max_cells)
            removed += r
            added += ad
        else:
            if tag in ("replace", "delete"):
                removed.append(old_block)
            if tag in ("replace", "insert"):
                added.append(new_block)
    return TextDiff(
        added=_fragments(added),
        removed=_fragments(removed),
        old_chars=len(old),
        new_chars=len(new),
    )


def _fragments(parts: Sequence[str]) -> str:
    """Non-blank fragments, stripped, one per line."""
    return "\n".join(s for p in parts if (s := p.strip()))
