import pytest

from authorship.ingest.clean import (
    CleaningError,
    clean_text,
    remove_illustrations,
    remove_trailing_credit_lines,
    strip_boilerplate,
)

SAMPLE = """\
The Project Gutenberg eBook of Some Book

This ebook is for the use of anyone anywhere in the United States and
most other parts of the world at no cost and with almost no restrictions
whatsoever.

*** START OF THE PROJECT GUTENBERG EBOOK SOME BOOK ***



                            [Illustration:

                             A DECORATIVE PLATE
                                   ]

Chapter One

It was a dark and stormy night. [Illustration] The wind howled.



Chapter Two

The end was near.


*** END OF THE PROJECT GUTENBERG EBOOK SOME BOOK ***

***END OF THE PROJECT GUTENBERG EBOOK***

Additional legal boilerplate goes here.
"""


def test_strip_boilerplate_extracts_only_body():
    body = strip_boilerplate(SAMPLE)
    assert "no cost and with almost no restrictions" not in body
    assert "Additional legal boilerplate" not in body
    assert "It was a dark and stormy night" in body
    assert "Chapter Two" in body


def test_strip_boilerplate_missing_markers_raises():
    with pytest.raises(CleaningError):
        strip_boilerplate("just some text with no markers at all")


def test_strip_boilerplate_reversed_markers_raises():
    reversed_text = "*** END OF THE PROJECT GUTENBERG EBOOK X ***  body *** START OF THE PROJECT GUTENBERG EBOOK X ***"
    with pytest.raises(CleaningError):
        strip_boilerplate(reversed_text)


def test_remove_illustrations_strips_multiline_blocks():
    text = "before [Illustration:\n  a caption\n  spanning lines\n] after"
    assert remove_illustrations(text) == "before  after"


def test_remove_illustrations_strips_bare_tag():
    assert remove_illustrations("a [Illustration] b") == "a  b"


def test_remove_trailing_credit_lines_strips_variants():
    text = (
        "The story ends here.\n"
        "End of Project Gutenberg's The Cask of Amontillado, by Edgar Allan Poe\n"
        "more text"
    )
    result = remove_trailing_credit_lines(text)
    assert "End of Project Gutenberg" not in result
    assert "The story ends here." in result
    assert "more text" in result

    variant = "End of the Project Gutenberg EBook of Some Title, by Some Author"
    assert remove_trailing_credit_lines(variant).strip() == ""


def test_clean_text_full_pipeline():
    cleaned = clean_text(SAMPLE)
    assert "Illustration" not in cleaned
    assert "DECORATIVE PLATE" not in cleaned
    assert "dark and stormy night" in cleaned
    assert "The end was near." in cleaned
    # no runs of 3+ blank lines left over from stripped blocks
    assert "\n\n\n" not in cleaned
