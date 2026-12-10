# Read the handwritten Class Time, Team # and Round # at the top of a
# straightened rubric.
#
# Works on the output of aligner.align(), like grader.py, so every blank is at
# a known spot. For each one:
#
# 1. Find the handwriting. Measure the ink around the blank and take away the
#    printed form (the labels and the line) using the blank rubric. Where the
#    writing sits on or crosses the printed line, the line is thicker there
#    than it was printed, so those parts are kept as writing.
# 2. Split it into characters. Pen strokes that overlap side to side belong
#    to one character (a 5's flag, a 4 drawn in two strokes); two dots, one
#    above the other, are a colon; a shape that isn't a digit and is wide
#    enough for two is tried as two digits that touch. Small writing, like the
#    "am" in "10 am", is left out but noted; specks of dust are ignored.
# 3. Recognise each character from its shape with digit_reader.
#
# Whenever the reader isn't sure, the field gets a note saying why (a digit
# that could be another one, writing that isn't a number, a team number out of
# range), and the review screen shows it in yellow until someone checks it.

import re
from dataclasses import dataclass
from functools import cached_property

import cv2
import numpy as np

from aligner import Template
from digit_reader import DigitGuess, read_digit
from grader import measure_ink
from rasterizer import DEFAULT_DPI


@dataclass(frozen=True)
class HeaderField:
    # One of the blanks on the line at the top of the rubric.
    key: str
    label: str
    # Where the handwriting goes, in PDF points on the blank rubric (left, top,
    # right, bottom): from the end of this blank's label to the start of the
    # next label, and from under the title (or higher, where there's no
    # title above) to the table.
    area: tuple[float, float, float, float]
    # This blank's label and printed line, used to line the scan up exactly.
    printed: tuple[float, float, float, float]
    highest: int | None = None  # whole numbers 1..highest, or None for a class time
    max_length: int = 2  # the most characters the review screen's box takes


HEADER_FIELDS: tuple[HeaderField, ...] = (
    HeaderField("class_time", "Class Time", area=(118, 33, 186, 88), printed=(20, 42, 186, 70), max_length=30),
    HeaderField("team", "Team #", area=(249, 33, 316, 88), printed=(184, 42, 317, 70), highest=10),
    HeaderField("round", "Round #", area=(498, 24, 615, 88), printed=(315, 42, 567, 70), highest=10),
)

TOP_OF_PAGE = 130  # points: everything the header reader looks at is above this
# How far (in points) the printed header may be from where the aligner put it.
# The header is outside the table the aligner lines up, so it can be further off
# than the bubbles when the paper was bent.
SNAP_DISTANCE = 8
PRINT_SLACK = 1.0  # points of leeway around the printed form when taking it away
STRONG_INK = 0.3  # pen strokes are at least this dark (0 = paper, 1 = black)...
WEAK_INK = 0.12  # ...and the lighter edges of a stroke at least this dark
LINE_REACH = 3  # points above and below the printed line to look for writing on it
# Where writing sits on the printed line, the line is at least this much
# thicker (in points) than it is elsewhere.
THICKER = 1.0
SPECK = 1.5  # marks smaller than this many square points are dust, not writing
MIN_HEIGHT = 6  # points: the tallest stroke must be at least this tall to be a character
DOT = 0.35  # a mark at most this fraction of the tallest character's height is a dot...
LETTER = 0.15  # ...unless it is at least this tall and this wide, like a small "am"
SPLIT_ASPECT = 0.8  # a shape this wide for its height might be two digits touching

HIDDEN_BASE = "This looks like a 7, but it sits on the printed line, so it could be a 2 whose bottom stroke is hidden by the line."


@dataclass
class HeaderReading:
    text: str  # what was read, "" if nothing
    note: str = ""  # why the reader is unsure; empty when it is confident


@dataclass
class _Character:
    text: str  # a digit or ":", or "" if it couldn't be read
    doubt: str = ""


@dataclass
class _Mark:
    # One character of handwriting, before it's read.
    image: np.ndarray | str  # True/False image of its strokes, ":" for a colon, or "" for small writing that can't be a digit
    box: tuple[int, int, int, int]  # left, top, right, bottom in pixels of the blank's area


def read_header(aligned: np.ndarray, template: Template, dpi: int = DEFAULT_DPI) -> dict[str, HeaderReading]:
    # Read every header blank on a page that aligner.align() has straightened.
    # Returns {field key: HeaderReading} in the order of HEADER_FIELDS.
    gray = _to_gray(aligned)
    if gray.shape != template.gray.shape:
        raise ValueError("The page must be straightened to the template's size first (see aligner.align).")
    scale = dpi / 72
    rows = min(gray.shape[0], int(round(TOP_OF_PAGE * scale)))
    scan_ink = measure_ink(gray[:rows], scale)
    blank_ink = measure_ink(template.gray[:rows], scale)
    # The printed form with some leeway around it, worked out for the whole
    # top of the page so print just outside a blank's area is allowed for too.
    slack = max(1, int(round(PRINT_SLACK * scale)))
    covered = cv2.dilate(blank_ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * slack + 1, 2 * slack + 1)))
    readings = {}
    for field in HEADER_FIELDS:
        # Cut out the blank's area, from the scan where the printed form
        # actually is, and from the blank rubric.
        dx, dy = _offset(gray[:rows], template.gray[:rows], field.printed, scale)
        x0, y0, x1, y1 = _pixels(field.area, scale)
        scan = _cut(scan_ink, x0 + dx, y0 + dy, x1 + dx, y1 + dy)
        blank = Blank(scan, _cut(blank_ink, x0, y0, x1, y1), _cut(covered, x0, y0, x1, y1), scale)
        readings[field.key] = _read_field(field, blank)
    return readings


@dataclass
class Blank:
    # One header blank cut out of a scan, ready to read.
    scan: np.ndarray  # ink on the scan (0 = paper, 1 = black)
    printed: np.ndarray  # ink on the blank rubric in the same place
    covered: np.ndarray  # printed, spread out by PRINT_SLACK
    scale: float  # pixels per point

    @cached_property
    def writing(self) -> np.ndarray:
        return handwriting(self.scan, self.printed, self.covered, self.scale)

    @cached_property
    def line(self) -> tuple[int, int] | None:
        # The printed line's first and last pixel rows, or None if there isn't one.
        return _line(self.printed)


def handwriting(scan: np.ndarray, printed: np.ndarray, covered: np.ndarray, scale: float) -> np.ndarray:
    # Which pixels are handwriting, as a True/False image, given the ink on
    # the scan, on the blank rubric, and the blank rubric's ink spread out a
    # little to allow for the scan being slightly off.
    # Next to the print, a light pixel is more likely the blurred edge of the
    # print than pencil, so only dark ones count there. Otherwise a digit
    # touching the line would pick up the line's faint edge as a hairline.
    slack = max(1, int(round(PRINT_SLACK * scale)))
    near_print = cv2.dilate(printed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4 * slack + 1, 4 * slack + 1))) >= STRONG_INK
    writing = _strokes(np.clip(scan - covered, 0, 1), light_allowed=~near_print)
    return writing | _on_the_line(scan, printed, scale)


def _offset(gray: np.ndarray, blank: np.ndarray, box: tuple, scale: float) -> tuple[int, int]:
    # Slide the blank rubric's copy of the label and line over the scan and
    # return the best fit's offset in pixels, like grader._snap_row.
    x0, y0, x1, y1 = (int(round(v * scale)) for v in box)
    search = int(round(SNAP_DISTANCE * scale))
    height, width = gray.shape
    if x0 - search < 0 or y0 - search < 0 or x1 + search > width or y1 + search > height:
        return 0, 0
    window = gray[y0 - search : y1 + search, x0 - search : x1 + search]
    fit = cv2.matchTemplate(window, blank[y0:y1, x0:x1], cv2.TM_CCOEFF_NORMED)
    _, _, _, (dx, dy) = cv2.minMaxLoc(fit)
    return dx - search, dy - search


def _strokes(writing: np.ndarray, light_allowed: np.ndarray | None = None) -> np.ndarray:
    # Pen strokes: anything at least STRONG_INK dark, together with the
    # lighter pixels around it down to WEAK_INK, so pencil keeps its edges
    # but a faint smudge on its own doesn't count. light_allowed says where
    # those lighter pixels may be kept (everywhere if None).
    weak = writing >= WEAK_INK
    if light_allowed is not None:
        weak &= light_allowed | (writing >= STRONG_INK)
    weak = weak.astype(np.uint8)
    count, labels = cv2.connectedComponents(weak, connectivity=8)
    keep = np.zeros(count, bool)
    keep[labels[writing >= STRONG_INK]] = True
    keep[0] = False
    return keep[labels]


def _on_the_line(scan: np.ndarray, blank: np.ndarray, scale: float) -> np.ndarray:
    # Writing on the printed line is taken away together with the line. Find
    # it where the line is thicker than usual: count the dark pixels near the
    # line in every column and compare with the line's normal thickness.
    found = np.zeros(scan.shape, bool)
    line = _line(blank)
    if line is None:
        return found
    first, last = line
    reach = int(round(LINE_REACH * scale))
    top, bottom = max(first - reach, 0), min(last + reach + 1, scan.shape[0])
    dark = scan[top:bottom] >= STRONG_INK
    thickness = dark.sum(axis=0)
    printed_columns = (blank[first : last + 1] >= STRONG_INK).any(axis=0)
    if not printed_columns.any():
        return found
    usual = float(np.median(thickness[printed_columns]))
    thick = thickness >= usual + max(2, round(THICKER * scale))
    found[top:bottom] = dark & thick[None, :]
    # The line itself only counts where a stroke goes through it. Where the
    # writing just sits on the line (the base of a 2), keeping the line would
    # add an underline to the digit.
    line_top, line_bottom = max(first - 1, 0), last + 2
    above = found[max(line_top - 2, 0) : line_top].any(axis=0)
    below = found[line_bottom : line_bottom + 2].any(axis=0)
    found[line_top:line_bottom] &= (above & below)[None, :]
    return found


def _line(blank: np.ndarray) -> tuple[int, int] | None:
    # The first and last pixel rows of the printed line in an area of the
    # blank rubric, or None if there's no line in it.
    coverage = (blank >= STRONG_INK).mean(axis=1)
    peak = int(coverage.argmax())
    if coverage[peak] < 0.3:
        return None
    rows = [row for row in range(max(peak - 3, 0), min(peak + 4, len(coverage))) if coverage[row] >= coverage[peak] / 2]
    return min(rows), max(rows)


def _read_field(field: HeaderField, blank: Blank) -> HeaderReading:
    writing = blank.writing
    marks = _characters(writing, blank.scale)
    characters = [character for mark in marks for character in _recognise(mark.image, _rests_on(mark, blank))]
    if not characters:
        return HeaderReading("")  # nothing written: the review screen asks for it anyway

    doubts = [character.doubt for character in characters if character.doubt]
    if any(_runs_off(mark, blank) for mark in marks):
        doubts.append("The writing runs past the blank or into the printed words, so some of it may have been missed.")
    text = "".join(character.text for character in characters)
    unreadable = any(not character.text for character in characters)
    if field.highest is not None and ":" in text:
        text, unreadable = text.replace(":", ""), True
    if unreadable:
        doubts.append(
            "Some of the writing doesn't look like a number."
            if field.highest is not None
            else "Some of the writing isn't a number, so it was left out (words like AM aren't read)."
        )
    if not text:
        return HeaderReading("", "Something is written here, but it couldn't be read.")
    if field.highest is not None:
        if len(text) > field.max_length or not 1 <= int(text) <= field.highest:
            doubts.append(f"Read as {text}, but {field.label} goes from 1 to {field.highest}.")
            if len(text) > field.max_length:
                text = ""
    elif not _looks_like_a_time(text):
        doubts.append(f"Read as {text}, which doesn't look like a class time.")
    return HeaderReading(text, " ".join(dict.fromkeys(doubts)))


def _characters(writing: np.ndarray, scale: float) -> list[_Mark]:
    # Split the handwriting into characters, left to right.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(writing.astype(np.uint8), connectivity=8)
    marks = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= SPECK * scale * scale]
    if not marks:
        return []
    tallest = max(stats[i, cv2.CC_STAT_HEIGHT] for i in marks)
    if tallest < MIN_HEIGHT * scale:
        return []  # only dots and dust
    # Short bits along the top edge are the bottoms of the printed title just
    # above the blank, where the scan's print sits a little off the blank
    # rubric's. Writing that runs off the top stays joined to the rest of its
    # character, so it is taller. Leave the bits out, or they would be merged
    # into the characters below them.
    marks = [i for i in marks if stats[i, cv2.CC_STAT_TOP] > 0 or stats[i, cv2.CC_STAT_HEIGHT] >= LETTER * tallest]

    # Marks that overlap side to side by at least half the narrower one's width are one character.
    groups = [[i] for i in marks]
    merged = True
    while merged:
        merged = False
        for a in range(len(groups)):
            for b in range(a + 1, len(groups)):
                (a0, a1), (b0, b1) = _span(stats, groups[a]), _span(stats, groups[b])
                if min(a1, b1) - max(a0, b0) >= 0.5 * min(a1 - a0, b1 - b0):
                    groups[a] += groups.pop(b)
                    merged = True
                    break
            if merged:
                break
    groups.sort(key=lambda group: _span(stats, group)[0])

    characters = []
    for group in groups:
        heights = [stats[i, cv2.CC_STAT_HEIGHT] for i in group]
        widths = [stats[i, cv2.CC_STAT_WIDTH] for i in group]
        left, right = _span(stats, group)
        top = min(stats[i, cv2.CC_STAT_TOP] for i in group)
        bottom = max(stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] for i in group)
        box = (left, top, right, bottom)
        if max(heights) > DOT * tallest:
            characters.append(_Mark(np.isin(labels[top:bottom, left:right], group), box))
        elif len(group) == 2 and max(widths) <= DOT * tallest and _stacked(stats, group):
            characters.append(_Mark(":", box))
        elif max(heights) >= LETTER * tallest and right - left >= LETTER * tallest:
            characters.append(_Mark("", box))
        # Anything else is a stray dot or dash, and is left out.
    return characters


def _runs_off(mark: _Mark, blank: Blank) -> bool:
    # Whether a character goes past the edge of the blank's area, or its pen
    # stroke carries on into printed words (the title or a label), where it
    # can't be told apart from the print. Either way part of it may be missing.
    # (The printed line is different: see _on_the_line and _rests_on.)
    left, top, right, bottom = mark.box
    height, width = blank.scan.shape
    if left == 0 or top == 0 or right == width or bottom == height:
        return True
    if isinstance(mark.image, str):
        return False
    # The pixels just around the character that have ink on the scan but
    # were taken away as print.
    y0, x0 = top - 1, left - 1
    character = np.zeros((bottom - top + 2, right - left + 2), np.uint8)
    character[1:-1, 1:-1] = mark.image
    around = (cv2.dilate(character, np.ones((3, 3), np.uint8)) > 0) & (character == 0)
    scan, covered = blank.scan[y0 : bottom + 1, x0 : right + 1], blank.covered[y0 : bottom + 1, x0 : right + 1]
    hidden = around & (scan >= WEAK_INK) & (covered >= WEAK_INK)
    if blank.line is not None:
        slack = int(round(PRINT_SLACK * blank.scale)) + 1
        hidden[max(blank.line[0] - slack - y0, 0) : max(blank.line[1] + slack + 1 - y0, 0)] = False
    return bool(hidden.any())


def _rests_on(mark: _Mark, blank: Blank) -> bool:
    # Whether a character's bottom sits on the printed line: its pen stroke
    # runs on down into the line, rather than stopping above it or going
    # through it. Taking the line away also takes away any stroke drawn along
    # it, so such a character may be missing its bottom.
    line = blank.line
    if line is None or isinstance(mark.image, str):
        return False
    left, _, right, bottom = mark.box
    if bottom > line[1] + 1:
        return False  # it goes through the line, so that part of it was kept
    if bottom >= line[0]:
        return True
    lowest = mark.image[-1]  # the character's bottom row, inside its box
    between = blank.scan[bottom : line[0], left:right][:, lowest] >= WEAK_INK
    return bool(between.all(axis=0).any())


def _recognise(character: np.ndarray | str, on_line: bool = False) -> list[_Character]:
    if isinstance(character, str):
        return [_Character(character)]  # a colon, or "" for writing that isn't a digit
    guess = read_digit(character)
    if guess.sure:
        read = [_Character(str(guess.digit))]
    elif character.shape[1] >= SPLIT_ASPECT * character.shape[0] and (pair := _split(character)):
        read = [_Character(str(half.digit)) for half in pair]
    elif guess.digit is None:
        return [_Character("", guess.doubt)]
    else:
        return [_Character(str(guess.digit), guess.doubt)]
    if on_line:
        # A 2 whose base lies along the printed line looks just like a 7 once the line is taken away.
        read = [_Character(c.text, HIDDEN_BASE) if c.text == "7" else c for c in read]
    return read


def _split(character: np.ndarray) -> list[DigitGuess] | None:
    # Try reading a shape as two digits that touch: cut it where there's the
    # least ink near the middle, and keep the cut if both halves are sure digits.
    width = character.shape[1]
    ink = character.sum(axis=0)
    tried: list[int] = []
    for cut in sorted(range(int(0.25 * width), int(0.75 * width) + 1), key=lambda column: ink[column]):
        if len(tried) == 4:
            break
        if any(abs(cut - other) <= 2 for other in tried):
            continue
        tried.append(cut)
        left, right = character[:, :cut], character[:, cut:]
        if not left.any() or not right.any():
            continue
        guesses = [read_digit(left), read_digit(right)]
        if all(guess.sure for guess in guesses):
            return guesses
    return None


def _span(stats: np.ndarray, group: list[int]) -> tuple[int, int]:
    left = min(stats[i, cv2.CC_STAT_LEFT] for i in group)
    right = max(stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] for i in group)
    return left, right


def _stacked(stats: np.ndarray, group: list[int]) -> bool:
    upper, lower = sorted(group, key=lambda i: stats[i, cv2.CC_STAT_TOP])
    return stats[upper, cv2.CC_STAT_TOP] + stats[upper, cv2.CC_STAT_HEIGHT] <= stats[lower, cv2.CC_STAT_TOP]


def _looks_like_a_time(text: str) -> bool:
    # "9", "10", "1:30" or "12:00": an hour from 1 to 23, maybe with minutes.
    match = re.fullmatch(r"(\d{1,2})(?::(\d\d))?", text)
    return bool(match) and 1 <= int(match[1]) <= 23 and (match[2] is None or int(match[2]) <= 59)


def _pixels(area: tuple, scale: float) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = (int(round(v * scale)) for v in area)
    return x0, y0, x1, y1


def _cut(image: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    # image[y0:y1, x0:x1], padded with zeros where that runs off the image.
    out = np.zeros((y1 - y0, x1 - x0), image.dtype)
    height, width = image.shape
    left, top, right, bottom = max(x0, 0), max(y0, 0), min(x1, width), min(y1, height)
    if right > left and bottom > top:
        out[top - y0 : bottom - y0, left - x0 : right - x0] = image[top:bottom, left:right]
    return out


def _to_gray(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
