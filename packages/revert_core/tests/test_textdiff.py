"""Added / removed text between revisions (Stage 2 input)."""

from __future__ import annotations

from revert_core.textdiff import diff_texts

PARA = (
    "Paris is the capital and largest city of France. It has an estimated population "
    "of two million residents.\n"
)
PAGE = "== History ==\n" + PARA + "\n== Geography ==\nThe city is on the Seine.\n"


def test_word_change_inside_a_paragraph_reports_only_the_words() -> None:
    new = PAGE.replace("largest city", "smelliest city")
    d = diff_texts(PAGE, new)
    assert d.added == "smelliest"
    assert d.removed == "largest"
    assert (d.old_chars, d.new_chars) == (len(PAGE), len(new))


def test_inserted_lines_are_added_whole() -> None:
    new = PAGE + "BOB IS THE BEST!!!!\nlol\n"
    d = diff_texts(PAGE, new)
    assert d.added == "BOB IS THE BEST!!!!\nlol"
    assert d.removed == ""


def test_blanking_removes_everything() -> None:
    d = diff_texts(PAGE, "poop")
    assert d.added == "poop"
    assert "capital" in d.removed and "Seine" in d.removed


def test_page_creation_and_no_change() -> None:
    assert diff_texts("", "New article.").added == "New article."
    same = diff_texts(PAGE, PAGE)
    assert (same.added, same.removed) == ("", "")


def test_repeated_identical_lines_align() -> None:
    old = "a\n\nb\n\nc\n\nd\n"
    new = "a\n\nb\n\nX\n\nc\n\nd\n"
    d = diff_texts(old, new)
    assert d.added == "X"
    assert d.removed == ""


def test_large_replaced_block_is_taken_whole() -> None:
    old = "x " * 50 + "\n"
    new = "y " * 50 + "\n"
    d = diff_texts(old, new, word_diff_max_chars=10)
    assert d.added == new.strip()
    assert d.removed == old.strip()


def test_line_bound_falls_back_to_whole_middle() -> None:
    old = "\n".join(f"old {i}" for i in range(50))
    new = "\n".join(f"new {i}" for i in range(50))
    d = diff_texts(old, new, word_diff_max_chars=0, max_cells=10)
    assert d.added.splitlines()[0] == "new 0" and d.removed.splitlines()[-1] == "old 49"
