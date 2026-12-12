# Checks reading the handwritten Class Time, Team # and Round # at the top of a rubric.

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

import fakes  # noqa: E402
from aligner import align  # noqa: E402
from header_reader import _looks_like_a_time, read_header  # noqa: E402
from pipeline import get_template  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def template():
    return get_template()


def header_page(template, class_time="", team="", round_number="", **style) -> np.ndarray:
    # The blank rubric with the header filled in. style is passed on to fakes.write_header.
    page = fakes.blank_page(template)
    for key, text in (("class_time", class_time), ("team", team), ("round", round_number)):
        fakes.write_header(page, key, text, **style)
    return page


def texts(readings):
    return {key: reading.text for key, reading in readings.items()}


def notes(readings):
    return {key: reading.note for key, reading in readings.items() if reading.note}


def test_blank_header_is_left_empty(template):
    readings = read_header(fakes.filled_page(template, {"quality": 7}), template)
    assert texts(readings) == {"class_time": "", "team": "", "round": ""}
    assert notes(readings) == {}  # the review screen asks for blanks anyway


@pytest.mark.parametrize("class_time, team, round_number", [("1", "10", "9"), ("11", "6", "3"), ("12", "8", "2")])
def test_clear_header_is_read(template, class_time, team, round_number):
    readings = read_header(header_page(template, class_time, team, round_number), template)
    assert texts(readings) == {"class_time": class_time, "team": team, "round": round_number}
    assert notes(readings) == {}


@pytest.mark.parametrize("digit", "123456789")
@pytest.mark.parametrize(
    "style",
    [
        {"pen": 2},
        {"pen": 5},
        {"shade": fakes.PENCIL},
        {"height": 16},
        {"height": 28, "slant": -0.1},
        {"lower": 3},  # sitting right on the printed line
        {"lower": 6},  # through the line
        {"lower": -8, "height": 28},  # up into the title
    ],
)
def test_header_is_never_read_wrong_without_a_note(template, digit, style):
    # Some of these the reader isn't sure of, but then the box gets a note and turns yellow.
    readings = read_header(header_page(template, digit, digit, digit, **style), template)
    for reading in readings.values():
        assert reading.text == digit or reading.note


@pytest.mark.parametrize("digit", "123456789")
@pytest.mark.parametrize("angle", [-3, 4])
def test_tilted_scan_is_never_read_wrong_without_a_note(template, digit, angle):
    page = header_page(template, digit, digit, digit, pen=2)
    aligned = align(fakes.tilt(page, angle, seed=int(digit)), template).image
    for reading in read_header(aligned, template).values():
        assert reading.text == digit or reading.note


@pytest.mark.parametrize("angle", [-3, 2, 4])
def test_tilted_scan(template, angle):
    page = header_page(template, "10", "4", "2")
    aligned = align(fakes.tilt(page, angle, seed=angle + 5), template).image
    readings = read_header(aligned, template)
    for reading, expected in zip(readings.values(), ("10", "4", "2")):
        assert reading.text == expected or reading.note


def test_two_on_the_line_isnt_taken_for_a_seven(template):
    # The 2's bottom stroke lies along the printed line, so it's taken away
    # with the line and what's left looks like a 7.
    reading = read_header(header_page(template, team="2", lower=3), template)["team"]
    assert reading.text == "2" or "printed line" in reading.note


def test_seven_above_the_line_is_read(template):
    reading = read_header(header_page(template, team="7"), template)["team"]
    assert (reading.text, reading.note) == ("7", "")


def test_writing_into_the_title_is_noted(template):
    reading = read_header(header_page(template, team="7", lower=-8, height=28), template)["team"]
    assert "printed words" in reading.note


@pytest.mark.parametrize(
    "fixture, expected, most_wrong, most_unsure",
    [
        ("handwritten_headers.png", [("9", "9", "6"), ("2", "3", "5"), ("10", "4", "2"), ("3", "1", "4")], 0, 1),
        # This writer's 2 in "12" flicks its base far out to the right.
        ("handwritten_headers_2.png", [("1", "1", "3"), ("11", "3", "5"), ("1", "4", "5"), ("12", "8", "7")], 0, 4),
        # A 1 with a long flag and a foot, 4s closed at the top and open like a U, and
        # the printed title sitting a little low over the top right Class Time.
        ("handwritten_headers_3.png", [("1", "1", "4"), ("3", "6", "2"), ("8", "4", "5"), ("4", "5", "3")], 0, 3),
    ],
)
def test_real_handwriting(template, fixture, expected, most_wrong, most_unsure):
    # The header lines of four real rubrics per file, filled in by hand, scanned
    # and straightened: Class Time, Team # and Round # on each.
    if not (FIXTURES / fixture).exists():
        pytest.skip(f"tests/fixtures/{fixture} isn't in the repo")
    strips = cv2.imdecode(np.fromfile(FIXTURES / fixture, np.uint8), cv2.IMREAD_GRAYSCALE)
    wrong = unsure = 0
    for strip, values in zip(np.split(strips, 4), expected):
        page = template.gray.copy()
        page[: strip.shape[0], : strip.shape[1]] = strip
        readings = read_header(page, template)
        for key, value in zip(("class_time", "team", "round"), values):
            reading = readings[key]
            if reading.text != value:
                assert reading.note, f"{key} read as {reading.text!r} instead of {value!r} with no note"
                wrong += 1
            unsure += bool(reading.note)
    assert wrong <= most_wrong
    assert unsure <= most_unsure


def test_numbers_out_of_range_are_noted(template):
    readings = read_header(header_page(template, team="12", round_number="0"), template)
    assert texts(readings)["team"] == "12" and "Team # goes from 1 to 10" in readings["team"].note
    assert texts(readings)["round"] == "0" and "Round # goes from 1 to 10" in readings["round"].note


def test_class_time_with_minutes(template):
    readings = read_header(header_page(template, class_time="9:30", height=16), template)
    assert readings["class_time"].text == "9:30" or readings["class_time"].note


def test_words_after_the_time_are_left_out_but_noted(template):
    page = header_page(template, class_time="10")
    cv2.putText(page, "am", (round(164 * fakes.SCALE), round(64 * fakes.SCALE)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (35, 35, 35), 3, cv2.LINE_AA)
    reading = read_header(page, template)["class_time"]
    assert reading.text == "10"
    assert "AM" in reading.note


def test_scribble_is_noted(template):
    page = fakes.blank_page(template)
    zigzag = np.array([(265 + 4 * i, 44 + (16 if i % 2 else 0)) for i in range(7)]) * fakes.SCALE
    cv2.polylines(page, [zigzag.round().astype(np.int32)], False, (35, 35, 35), 3, cv2.LINE_AA)
    assert read_header(page, template)["team"].note


def test_page_must_be_straightened_first(template):
    with pytest.raises(ValueError, match="straightened"):
        read_header(np.full((100, 100), 255, np.uint8), template)


@pytest.mark.parametrize(
    "text, ok",
    [("9", True), ("12", True), ("1:05", True), ("13:30", True), ("0", False), ("24", False), ("9:75", False), ("109", False), ("930", False)],
)
def test_looks_like_a_time(text, ok):
    assert _looks_like_a_time(text) == ok
