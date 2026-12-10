# Checks reading single handwritten digits from their shape.

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

import fakes  # noqa: E402
from digit_reader import read_digit  # noqa: E402


def handwritten(text: str, **style) -> np.ndarray:
    # A digit written on white paper, as a True/False ink image.
    paper = np.full((140, 140, 3), 255, np.uint8)
    fakes.write_digits(paper, 10 / fakes.SCALE, 120 / fakes.SCALE, text, **style)
    return paper[..., 0] < 128


@pytest.mark.parametrize("digit", "0123456789")
@pytest.mark.parametrize("height, pen, slant", [(22, 3, 0.0), (28, 2, 0.15), (16, 2, -0.1)])
def test_clear_digits_are_read(digit, height, pen, slant):
    guess = read_digit(handwritten(digit, height=height, pen=pen, slant=slant))
    assert (guess.digit, guess.sure, guess.doubt) == (int(digit), True, "")


@pytest.mark.parametrize("digit", "0123456789")
@pytest.mark.parametrize("height, pen", [(16, 5), (22, 2), (22, 5), (28, 5)])
def test_a_digit_is_never_read_wrong_without_saying_so(digit, height, pen):
    # Some of these are too thick or thin to be sure of, but a reader that is
    # sure must be right.
    guess = read_digit(handwritten(digit, height=height, pen=pen))
    assert guess.digit == int(digit) or not guess.sure
    assert guess.sure == (guess.doubt == "")


def test_nothing_written():
    guess = read_digit(np.zeros((40, 30), bool))
    assert guess.digit is None and not guess.sure and guess.doubt


@pytest.mark.parametrize(
    "box",
    [
        (slice(5, 35), slice(5, 25)),  # a solid blob
        (slice(18, 22), slice(5, 35)),  # a dash
    ],
)
def test_shapes_that_arent_digits_are_doubted(box):
    mask = np.zeros((40, 40), bool)
    mask[box] = True
    guess = read_digit(mask)
    assert not guess.sure and guess.doubt


def test_slashed_zero_isnt_a_sure_eight():
    # Two loops side by side, not one above the other.
    mask = handwritten("0", height=22, pen=3, slant=0)
    paper = np.where(mask, 0, 255).astype(np.uint8)
    ys, xs = np.nonzero(mask)
    cv2.line(paper, (xs.max() - 6, ys.min() + 6), (xs.min() + 6, ys.max() - 6), 0, 3, cv2.LINE_AA)
    guess = read_digit(paper < 128)
    assert not (guess.sure and guess.digit == 8)


@pytest.mark.parametrize("pen", [2, 3, 4])
def test_crossed_seven_isnt_a_sure_three(pen):
    # A 7 with a bar through the middle of its stem crosses the middle three
    # times, like a 3, but its stem comes down narrow instead of curving round.
    mask = handwritten("7", height=22, pen=pen, slant=0)
    paper = np.where(mask, 0, 255).astype(np.uint8)
    ys, xs = np.nonzero(mask)
    middle = (ys.min() + ys.max()) // 2
    stem = xs[ys == middle].mean()
    width = xs.max() - xs.min()
    cv2.line(paper, (int(stem - 0.3 * width), middle), (int(stem + 0.3 * width), middle), 0, pen, cv2.LINE_AA)
    guess = read_digit(paper < 128)
    assert not (guess.sure and guess.digit == 3)
