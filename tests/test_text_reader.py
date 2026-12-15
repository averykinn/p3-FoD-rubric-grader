# Checks reading the handwritten team member names and comments.

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

import text_reader  # noqa: E402
from grader import measure_ink  # noqa: E402
from pipeline import get_template  # noqa: E402
from text_reader import COMMENT_X, LINE_Y, MEMBER_KEYS, NAME_X, SHIFT, WRITTEN, _as_name, find_writing, read_text  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures"
SCALE = 150 / 72
# Where the fixtures were cut from on a straightened rubric, in pixels at 150 dpi:
# the team member name lines, from just above the first to below the last.
LEFT, TOP = 63, 688

# The names on the four rubrics of each fixture, top to bottom (top left,
# top right, bottom left, bottom right rubric of the scanned page), as the
# people who wrote them say they are.
NAMES = {
    "handwritten_names.png": [  # mock_rubric2.pdf
        ["Uber", "Seth", "Dark", "Peloton", "", ""],
        ["Goober", "Lystic", "Hoot", "Zerggy", "Obikym", ""],
        ["Oses", "Tas", "Kapten", "Reyache", "", ""],
        ["Lash", "Baba", "Venator", "Violet", "Kelvin", "Geist"],
    ],
    "handwritten_names_3.png": [  # mock_rubric3.pdf
        ["Tolkein", "Frodo", "Sam", "Merry", "Pipin", ""],
        ["Josh", "Tyler", "Jumpsuit", "Music", "", ""],
        ["Dale", "Shelly", "Smithy", "Billy", "Mays", ""],
        ["Pocket", "Mina", "Calico", "", "", ""],
    ],
}


@pytest.fixture(scope="module")
def template():
    return get_template()


def load(fixture):
    if not (FIXTURES / fixture).exists():
        pytest.skip(f"tests/fixtures/{fixture} isn't in the repo")
    return cv2.imdecode(np.fromfile(FIXTURES / fixture, np.uint8), cv2.IMREAD_GRAYSCALE)


def with_names(template, strip):
    # The blank rubric with a fixture's name lines pasted in where they were scanned.
    page = template.gray.copy()
    page[TOP : TOP + strip.shape[0], LEFT : LEFT + strip.shape[1]] = strip
    return page


def writing_on_each_line(page, template, x=NAME_X):
    # How much ink find_writing keeps on each line, in pixels.
    shift = round(SHIFT * SCALE)
    printed = cv2.copyMakeBorder(measure_ink(template.gray, SCALE), shift, shift, shift, shift, cv2.BORDER_CONSTANT, value=0)
    ink = measure_ink(page, SCALE)
    return [int(find_writing(ink, printed, x, y, SCALE)[0].sum()) for y in LINE_Y]


def test_blank_rubric_has_no_writing(template):
    assert read_text(template.gray, template.gray) == ({key: "" for key in MEMBER_KEYS}, "")


def test_printed_lines_off_by_a_few_pixels_arent_writing(template):
    # A scan can be a little off around the lines even after straightening.
    # Without the printed lines being found again, each would look written on.
    for dx, dy in ((0, 3), (2, -3), (-3, 2)):
        page = np.roll(template.gray, (dy, dx), axis=(0, 1))
        for x in (NAME_X, COMMENT_X):
            assert max(writing_on_each_line(page, template, x)) < WRITTEN * SCALE * SCALE


@pytest.mark.parametrize("fixture, most_wrong", [("handwritten_names.png", 7), ("handwritten_names_3.png", 13)])
def test_real_names(template, fixture, most_wrong):
    # Four real rubrics, filled in by hand, scanned and straightened. The
    # recogniser gets roughly one letter in five wrong on these, so many
    # names aren't exactly right (13 of 17 on the second page, which is
    # written smaller); the TA fixes those. Every name must still be found,
    # and nothing read on a blank line.
    wrong = []
    for strip, expected in zip(np.split(load(fixture), 4), NAMES[fixture]):
        names, comments = read_text(with_names(template, strip), template.gray)
        assert comments == ""
        for key, name in zip(MEMBER_KEYS, expected):
            if not name:
                assert names[key] == "", f"{key} is blank but was read as {names[key]!r}"
                continue
            assert names[key], f"{name} wasn't found"
            assert names[key][0].isupper() and names[key][1:].islower()  # written like a name
            if names[key] != name:
                wrong.append((name, names[key]))
    assert len(wrong) <= most_wrong, wrong


def test_tails_from_the_line_above_are_left_out(template):
    # Obikym's "y" hangs down towards the empty sixth line.
    strip = np.split(load("handwritten_names.png"), 4)[1]
    assert writing_on_each_line(with_names(template, strip), template)[5] == 0


def test_light_pencil_is_read(template):
    # Faint pencil: this rubric's names were all skipped as blank before.
    names, _ = read_text(with_names(template, load("handwritten_names_pencil.png")), template.gray)
    assert all(names[key] for key in MEMBER_KEYS[:5]), names
    assert names["member_6"] == ""
    assert names["member_2"] == "Apple"
    assert " " in names["member_5"]  # "Sam Altman" is two words


def test_comments_are_read(template):
    # Four lines of handwriting moved over to the comment lines (which are
    # level with the name lines): each written line becomes a line of comments.
    strip = np.split(load("handwritten_names.png"), 4)[2]
    writing = strip[:, round(10 * SCALE) : round(167 * SCALE)]  # leave out the printed "1." to "6." and the bubbles
    page = template.gray.copy()
    left = round((COMMENT_X[0] + 10) * SCALE)
    page[TOP : TOP + writing.shape[0], left : left + writing.shape[1]] = writing
    names, comments = read_text(page, template.gray)
    assert names == {key: "" for key in MEMBER_KEYS}
    lines = comments.split("\n")
    assert len(lines) == 4
    for line, expected in zip(lines, ["Oses", "Tas", "Kapten", "Reyache"]):
        assert distance(line, expected) <= 2, lines


def distance(a, b):
    # How many letters must be added, removed or changed to turn a into b.
    row = list(range(len(b) + 1))
    for i, letter in enumerate(a, 1):
        previous, row[0] = row[0], i
        for j, other in enumerate(b, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (letter != other))
    return row[-1]


def test_without_the_recogniser_nothing_is_read(template, monkeypatch):
    monkeypatch.setattr(text_reader, "_recogniser", lambda: None)
    strip = np.split(load("handwritten_names.png"), 4)[3]
    assert read_text(with_names(template, strip), template.gray) == ({key: "" for key in MEMBER_KEYS}, "")


@pytest.mark.parametrize(
    "text, name",
    [("john", "John"), ("JOHN", "John"), ("mary-ann", "Mary-Ann"), ("sam altman", "Sam Altman"), ("o'neil", "O'neil"), ("", "")],
)
def test_as_name(text, name):
    assert _as_name(text) == name
