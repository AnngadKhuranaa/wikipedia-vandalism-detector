"""Stage 2 features (SPEC §8): computed from the diff of a suspicious edit.

Single definition shared by the worker and ml/train_stage2.py (like
``revert_core.features`` for Stage 1):

- **Hand-crafted** (``Stage2Features``): profanity hits, ALL-CAPS ratio,
  repeated characters, external links added, references / citations removed,
  blanking, plus sizes.
- **TF-IDF character n-grams of the added text** (``char_ngrams`` +
  ``tfidf_terms``): ``char_wb``-style n-grams (each word padded with spaces),
  sublinear tf, smoothed idf, L2 normalised. Implemented here rather than with
  scikit-learn so the worker image does not need sklearn/scipy, and training
  cannot drift from serving.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields

from revert_core.textdiff import TextDiff

TEXT_FEATURE_VERSION = 1

# Profanity / insults typical of vandalism. Stems match at the start of a word
# (low false-positive stems only); short words must match exactly
# ("ass" must not match "assist"). Identity terms are deliberately absent: they
# are ordinary words in many articles. The TF-IDF model learns from data instead.
_PROFANE_STEMS = (
    "fuck", "shit", "bitch", "cunt", "wank", "bollock", "twat", "slut", "whore",
    "faggot", "nigger", "nigga", "retard", "dildo", "bullshit", "dumbass", "jackass",
    "motherfuck", "penis", "vagina", "boob", "poop", "horny", "pussy",
)  # fmt: skip
_PROFANE_WORDS = frozenset(
    {
        "ass", "asses", "asshole", "assholes", "arse", "arsehole", "butt", "butts",
        "dick", "dicks", "cock", "cocks", "crap", "crappy", "fag", "fags", "poo",
        "fart", "farts", "farted", "suck", "sucks", "sucked", "stupid", "idiot",
        "idiots", "dumb", "loser", "losers", "lol", "lmao", "haha", "hahaha",
        "piss", "pissed", "damn", "hell", "screw",
    }
)  # fmt: skip
_WORD = re.compile(r"[A-Za-z]+")
_LINK = re.compile(r"https?://", re.IGNORECASE)
_REF = re.compile(r"<ref[\s>/]|\{\{\s*(?:cite|citation|sfn)\b", re.IGNORECASE)
# Characters whose runs are normal wikitext markup / numbers, not shouting.
# "!" is not one of them: tables use "!!" (2), runs of 4+ are shouting.
_MARKUP = frozenset("=-'{}[]|*#:;0123456789_.,/<> \n\t")
_WS = re.compile(r"\s+")


@dataclass(frozen=True)
class Stage2Features:
    """Hand-crafted diff features. Field order = model column order."""

    added_chars: int
    removed_chars: int
    added_words: int
    profanity_hits: int
    caps_ratio: float  # uppercase letters / letters in the added text
    repeat_runs: int  # runs of >= repeat_run_min identical characters (not markup)
    max_repeat: int  # longest such run
    external_links_added: int  # net http(s):// links added
    refs_removed: int  # net <ref> / {{cite}} removed
    removed_fraction: float  # removed chars / parent length
    is_blanking: bool  # new text <= (1 - blanking_fraction) * old text

    def as_dict(self) -> dict[str, int | float | bool]:
        return asdict(self)

    def as_vector(self) -> list[float]:
        return [float(getattr(self, n)) for n in STAGE2_FEATURE_NAMES]


STAGE2_FEATURE_NAMES: tuple[str, ...] = tuple(f.name for f in fields(Stage2Features))


def profanity_hits(text: str) -> int:
    hits = 0
    for word in _WORD.findall(text):
        w = word.lower()
        if w in _PROFANE_WORDS or w.startswith(_PROFANE_STEMS):
            hits += 1
    return hits


def caps_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(c.isupper() for c in letters) / len(letters)


def repeat_runs(text: str, min_run: int) -> tuple[int, int]:
    """(number of runs >= min_run, longest run) of one repeated non-markup character."""
    runs = longest = 0
    i, n = 0, len(text)
    while i < n:
        j = i + 1
        while j < n and text[j] == text[i]:
            j += 1
        length = j - i
        if text[i] not in _MARKUP and length >= min_run:
            runs += 1
            longest = max(longest, length)
        i = j
    return runs, longest


def extract_stage2(
    diff: TextDiff, max_text_chars: int, blanking_fraction: float, repeat_run_min: int
) -> Stage2Features:
    added = diff.added[:max_text_chars]
    removed = diff.removed[:max_text_chars]
    runs, longest = repeat_runs(added, repeat_run_min)
    return Stage2Features(
        added_chars=len(diff.added),
        removed_chars=len(diff.removed),
        added_words=len(_WORD.findall(added)),
        profanity_hits=profanity_hits(added),
        caps_ratio=round(caps_ratio(added), 6),
        repeat_runs=runs,
        max_repeat=longest,
        external_links_added=max(0, len(_LINK.findall(added)) - len(_LINK.findall(removed))),
        refs_removed=max(0, len(_REF.findall(removed)) - len(_REF.findall(added))),
        removed_fraction=round(min(1.0, len(diff.removed) / diff.old_chars), 6)
        if diff.old_chars
        else 0.0,
        is_blanking=diff.old_chars > 0
        and diff.new_chars <= (1 - blanking_fraction) * diff.old_chars,
    )


# ---- TF-IDF char n-grams ----------------------------------------------------------


def char_ngrams(text: str, min_n: int, max_n: int, max_chars: int) -> Counter[str]:
    """``char_wb`` n-gram counts of lowercased text (each word padded with spaces)."""
    counts: Counter[str] = Counter()
    for word in _WS.sub(" ", text[:max_chars].lower()).split():
        padded = f" {word} "
        size = len(padded)
        for n in range(min_n, min(max_n, size) + 1):
            for i in range(size - n + 1):
                counts[padded[i : i + n]] += 1
    return counts


def idf_weight(n_docs: int, doc_freq: int) -> float:
    """Smoothed idf (sklearn's ``smooth_idf=True``)."""
    return math.log((1 + n_docs) / (1 + doc_freq)) + 1.0


def tfidf_terms(
    counts: Mapping[str, int], vocab: Mapping[str, int], idf: Sequence[float]
) -> list[tuple[int, float]]:
    """(column, weight) pairs: sublinear tf x idf, L2 normalised over the vocabulary."""
    raw = [
        (vocab[ng], (1.0 + math.log(c)) * idf[vocab[ng]]) for ng, c in counts.items() if ng in vocab
    ]
    norm = math.sqrt(sum(v * v for _, v in raw))
    if not norm:
        return []
    return sorted((j, v / norm) for j, v in raw)
