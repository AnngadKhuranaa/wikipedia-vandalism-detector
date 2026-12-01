"""Stage 2 hand-crafted features and the TF-IDF definition."""

from __future__ import annotations

import math

import pytest

from revert_core.text_features import (
    STAGE2_FEATURE_NAMES,
    caps_ratio,
    char_ngrams,
    extract_stage2,
    idf_weight,
    profanity_hits,
    repeat_runs,
    tfidf_terms,
)
from revert_core.textdiff import TextDiff


def test_profanity_stems_and_exact_words() -> None:
    assert profanity_hits("you SUCK, fucking idiot") == 3
    # Short words only match whole: no false hits inside ordinary words.
    assert profanity_hits("Assistant class: Hellenic dickens cockpit buttress") == 0
    assert profanity_hits("") == 0


def test_caps_ratio_ignores_non_letters() -> None:
    assert caps_ratio("ABC def") == pytest.approx(0.5)
    assert caps_ratio("1234 !!") == 0.0


def test_repeat_runs_skip_wikitext_markup() -> None:
    assert repeat_runs("noooooo !!!! aaa", 4) == (2, 6)
    assert repeat_runs("{| ! a !! b", 4) == (0, 0)  # table header syntax
    assert repeat_runs("==== '''' }}}} 0000 ----", 4) == (0, 0)


def test_extract_stage2_counts_links_refs_and_blanking() -> None:
    removed = "<ref>{{cite web|url=https://a.example}}</ref> {{sfn|Doe|2001}}"
    added = "see https://spam.example and http://x.example"
    f = extract_stage2(TextDiff(added, removed, 2000, 150), 20_000, 0.9, 4)
    # Two links added, one removed: net one. Three citations removed, none added.
    assert f.external_links_added == 1
    assert f.refs_removed == 3
    assert f.is_blanking  # 150 <= 10 % of 2000
    assert f.removed_fraction == pytest.approx(len(removed) / 2000)
    assert (f.added_chars, f.removed_chars) == (len(added), len(removed))
    assert tuple(f.as_dict()) == STAGE2_FEATURE_NAMES
    assert len(f.as_vector()) == len(STAGE2_FEATURE_NAMES)


def test_moving_a_reference_is_not_removal() -> None:
    f = extract_stage2(TextDiff("<ref>A</ref>", "<ref>A</ref>", 100, 100), 20_000, 0.9, 4)
    assert f.refs_removed == 0 and f.external_links_added == 0 and not f.is_blanking


def test_new_page_has_no_removed_fraction() -> None:
    f = extract_stage2(TextDiff("Hello", "", 0, 5), 20_000, 0.9, 4)
    assert f.removed_fraction == 0.0 and not f.is_blanking


def test_char_ngrams_pad_words_and_lowercase() -> None:
    counts = char_ngrams("Lol  lol", 2, 3, 1000)
    assert counts[" l"] == 2 and counts["ol "] == 2 and counts["lol"] == 2
    assert all(len(ng) in (2, 3) for ng in counts)
    # Text beyond max_chars is ignored.
    assert char_ngrams("abc def", 2, 2, 3) == char_ngrams("abc", 2, 2, 100)


def test_tfidf_terms_are_sublinear_idf_weighted_and_unit_length() -> None:
    vocab = {"ab": 0, "bc": 1}
    idf = [idf_weight(10, 1), idf_weight(10, 9)]
    terms = dict(tfidf_terms({"ab": 3, "bc": 1, "zz": 5}, vocab, idf))
    raw_ab, raw_bc = (1 + math.log(3)) * idf[0], 1.0 * idf[1]
    norm = math.hypot(raw_ab, raw_bc)
    assert terms == pytest.approx({0: raw_ab / norm, 1: raw_bc / norm})
    assert tfidf_terms({"zz": 1}, vocab, idf) == []
