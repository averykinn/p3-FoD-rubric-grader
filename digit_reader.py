# Recognise one handwritten digit from the shape of its pen strokes.
#
# There's no trained model: like grader.py, this measures things about the
# shape and compares them with fixed rules, the way a person would describe a
# digit. The measurements are:
#
# - loops: an 8 has two; a 0, 6, 9 and a closed 4 have one. A loop that was
#   filled in solid with the pen counts too: it shows up as a part of the
#   character much thicker than the rest of its strokes;
# - where a loop is: a 0's fills the digit, a 6's is low, a 9's is high, and
#   a closed 4's comes to a point at the top;
# - stroke ends: the strokes are thinned to lines one pixel wide and their
#   loose ends found (a 6 has one, at the top; a 2 starts top left and ends
#   bottom right; a 5 starts top right);
# - where the ink is: which side of the digit it's on, how many strokes a
#   row crosses, how long the longest stroke across is (a 7's bar, a 2's base).
#
# Every digit has a checklist (DIGITS below). A character is read with
# confidence only when it passes every check for exactly one digit. Otherwise
# the digit that passed the most checks is given as a guess, with a note.
#
#     guess = read_digit(mask)  # mask: True where the character's ink is
#     guess.digit, guess.sure, guess.doubt

from collections.abc import Callable
from dataclasses import dataclass, field

import cv2
import numpy as np

HEIGHT = 48  # characters are scaled to this many pixels tall before measuring
MIN_LOOP = 0.006  # a loop must enclose at least this fraction of HEIGHT squared...
MIN_FILLED_LOOP = 0.03  # ...and a filled-in loop must cover at least this much
FILLED = 2.0  # a part at least this many times as thick as the usual stroke is a filled-in loop...
FILLED_SIZE = 0.3  # ...if it's at least this fraction of the height across both ways
SPUR = 0.12  # stroke ends shorter than this fraction of the height are pen wobble, not strokes
GAP = 0.15  # a loop left open by less than this fraction of the height is almost closed
LONG_BASE = 0.25  # a 2's base sticking out past its top by this fraction of the width is left out when checking the top
MIN_SCORE = 0.5  # below this share of a digit's checks, the character isn't a digit


@dataclass
class DigitGuess:
    digit: int | None  # the best guess, or None if it doesn't look like any digit
    sure: bool = False
    doubt: str = ""  # why the guess isn't sure; empty when it is


@dataclass
class Loop:
    # A loop in the strokes. Positions are fractions of the character's width
    # (x) and height (y), measured from its top left.
    top: float
    bottom: float
    left: float
    right: float
    widest: float  # where the loop is widest, from 0 (its top) to 1 (its bottom)
    pointed: float  # how wide its top quarter is compared with its widest: low for a 4's triangle

    @property
    def middle(self) -> float:
        return (self.top + self.bottom) / 2

    @property
    def centre(self) -> float:
        return (self.left + self.right) / 2


@dataclass
class Shape:
    # Measurements of one character, scaled to HEIGHT pixels tall.
    ink: np.ndarray  # True where the ink is, cropped to the character
    loops: list[Loop] = field(default_factory=list)  # top to bottom
    ends: list[tuple[float, float]] = field(default_factory=list)  # stroke ends (x, y), as fractions
    near_loops: list[Loop] = field(default_factory=list)  # loops with a small gap, like a 9 left open
    stroke: float = 1.0  # how wide the pen stroke usually is, in pixels
    pieces: int = 1  # separate pieces of ink, not counting specks

    @property
    def aspect(self) -> float:
        return self.ink.shape[1] / self.ink.shape[0]

    def rows(self, top: float, bottom: float) -> np.ndarray:
        # The rows of ink from top to bottom (fractions of the height), always at least one.
        height = self.ink.shape[0]
        first = min(max(int(top * height), 0), height - 1)
        return self.ink[first : max(int(round(bottom * height)), first + 1)]

    def inked(self, left: float, right: float, top: float, bottom: float) -> float:
        # Share of the rows from top to bottom with ink between left and right.
        width = self.ink.shape[1]
        first = min(max(int(left * width), 0), width - 1)
        band = self.rows(top, bottom)[:, first : max(int(round(right * width)), first + 1)]
        return float(band.any(axis=1).mean())

    def strokes_across(self, top: float, bottom: float) -> float:
        # The usual number of strokes a row crosses between top and bottom.
        return float(np.median([len(_runs(row)) for row in self.rows(top, bottom)]))

    def longest_across(self, top: float, bottom: float) -> float:
        # The longest stroke across any row between top and bottom, as a fraction of the width.
        return self._longest(top, bottom) / self.ink.shape[1]

    def widest_stroke(self, top: float, bottom: float) -> float:
        # The same, as a fraction of the height.
        return self._longest(top, bottom) / self.ink.shape[0]

    def strokes_down(self, left: float, right: float) -> int:
        # The most strokes any column between left and right crosses.
        width = self.ink.shape[1]
        first = min(max(int(left * width), 0), width - 1)
        columns = self.ink[:, first : max(int(round(right * width)), first + 1)].T
        return max(len(_runs(column)) for column in columns)

    def ink_centre(self, top: float, bottom: float) -> float:
        # Where the ink between top and bottom is, on average, across the width.
        band = self.rows(top, bottom)
        columns = np.nonzero(band)[1]
        return float(columns.mean() / max(self.ink.shape[1] - 1, 1)) if len(columns) else 0.5

    def stroke_width(self, top: float, bottom: float) -> float:
        # How wide the strokes between top and bottom usually are, compared with the usual pen stroke.
        widths = [end - start for row in self.rows(top, bottom) for start, end in _runs(row)]
        return float(np.median(widths)) / self.stroke if widths else 0.0

    def end_in(self, left: float, right: float, top: float, bottom: float) -> bool:
        return any(left <= x <= right and top <= y <= bottom for x, y in self.ends)

    def ends_above(self, y: float) -> int:
        return sum(1 for _, end_y in self.ends if end_y < y)

    def _longest(self, top: float, bottom: float) -> int:
        return max((end - start for row in self.rows(top, bottom) for start, end in _runs(row)), default=0)


Check = Callable[[Shape], bool]

# What each digit looks like, as checks on its Shape. Positions are fractions
# of the character's width (x, left to right) and height (y, top to bottom).
DIGITS: dict[int, list[tuple[str, Check]]] = {
    0: [
        ("one loop", lambda s: len(s.loops) == 1),
        ("the loop fills it top to bottom", lambda s: s.loops[0].top <= 0.3 and s.loops[0].bottom >= 0.7),
        ("no stroke sticking out", lambda s: not any(y < s.loops[0].top - 0.15 or y > s.loops[0].bottom + 0.15 for _, y in s.ends)),
    ],
    1: [
        ("no loop, not even an almost-closed one", lambda s: not s.loops and not s.near_loops),
        ("a single straight upright stroke", lambda s: _one_stroke(s)),
        ("no bar across the top", lambda s: s.widest_stroke(0, 0.12) <= 0.3 or s.aspect < 0.3),
        ("no stroke starting at the top left", lambda s: not s.end_in(0, 0.3, 0, 0.15) or s.aspect < 0.3),
    ],
    2: [
        ("no loop, or a small one at the bottom", lambda s: not s.loops or (len(s.loops) == 1 and s.loops[0].top >= 0.55)),
        # The top of a 2 is checked without a base that flicks far out to the right,
        # which would otherwise leave the top looking like it sits on the left.
        ("starts top left", lambda s: _above_base(s).end_in(0, 0.5, 0, 0.5)),
        ("ends bottom right", lambda s: s.end_in(0.5, 1, 0.6, 1)),
        ("a base along the bottom", lambda s: s.longest_across(0.75, 1) >= 0.45),
        ("curves round on the right at the top", lambda s: _above_base(s).inked(0.6, 1, 0.1, 0.4) >= 0.6),
        ("comes down from the right to the left",
         lambda s: (top := _above_base(s)).ink_centre(0.25, 0.45) - top.ink_centre(0.6, 0.8) >= 0.08),
    ],
    3: [
        ("no loop", lambda s: not s.loops),
        ("open on the left in the middle", lambda s: s.inked(0, 0.25, 0.35, 0.65) <= 0.5),
        ("closed on the right", lambda s: s.inked(0.6, 1, 0.1, 0.9) >= 0.65),
        ("three strokes down the middle", lambda s: s.strokes_down(0.4, 0.6) >= 3),
        ("starts and ends on the left", lambda s: s.end_in(0, 0.5, 0, 0.35) and s.end_in(0, 0.5, 0.55, 1)),
        # Open there, unless the ink is just the tail curling back up and ending.
        ("open on the left low down", lambda s: s.inked(0, 0.3, 0.55, 0.8) <= 0.4 or _tail_curls_up(s)),
        ("a bowl on the right low down, unlike a 7", lambda s: s.inked(0.6, 1, 0.55, 0.8) >= 0.8),
        # A 3's lower bowl curves across the bottom; a crossed 7's stem comes down narrow.
        ("curves along the bottom, unlike a crossed 7", lambda s: s.longest_across(0.8, 1) >= 0.4),
    ],
    4: [
        ("no loop, or a triangle at the top (pointed, flat along the bottom)",
         lambda s: all(len(s.loops + s.near_loops) == 1 and loop.middle <= 0.6 and loop.pointed <= 0.4 and loop.widest >= 0.6 for loop in s.loops + s.near_loops)),
        ("a bar across the middle", lambda s: s.longest_across(0.35, 0.85) >= 0.55),
        ("two strokes at the top", lambda s: bool(s.loops) or s.strokes_across(0.05, 0.35) >= 2),
        ("no arc across the top, unlike a 9 left open", lambda s: s.widest_stroke(0, 0.12) <= 0.3),
        ("one stroke down at the bottom, on the right", lambda s: s.strokes_across(0.85, 1) == 1 and s.inked(0.45, 1, 0.85, 1) >= 0.9),
        ("nothing on the left at the bottom", lambda s: s.inked(0, 0.3, 0.85, 1) <= 0.2),
    ],
    5: [
        ("no loop", lambda s: not s.loops),
        ("a flag at the top right", lambda s: s.end_in(0.5, 1, 0, 0.3)),
        ("upright on the left at the top", lambda s: s.inked(0, 0.4, 0.2, 0.45) >= 0.8 and s.inked(0.65, 1, 0.2, 0.4) <= 0.3),
        ("a bowl on the right below", lambda s: s.inked(0.6, 1, 0.55, 0.85) >= 0.6),
        # Open there, unless the ink is just the tail curling back up and ending.
        ("the bowl is open on the left, unlike a 6", lambda s: s.inked(0, 0.3, 0.55, 0.8) <= 0.4 or _tail_curls_up(s)),
        ("ends bottom left", lambda s: s.end_in(0, 0.5, 0.65, 1)),
    ],
    6: [
        ("one loop, in the lower half", lambda s: len(s.loops) == 1 and s.loops[0].top >= 0.35 and s.loops[0].bottom - s.loops[0].top <= 0.5),
        ("one stroke up from the loop, and no other", lambda s: s.ends_above(s.loops[0].top - 0.05) == 1 and len(s.ends) == 1),
        ("the stroke leaves the loop on its left",
         lambda s: s.ink_centre(s.loops[0].top - 0.15, s.loops[0].top - 0.02) <= s.loops[0].centre + 0.05),
        ("one stroke above the loop, not an 8's open loop", lambda s: s.strokes_across(0.05, s.loops[0].top) <= 1 and not s.near_loops),
    ],
    7: [
        ("no loop", lambda s: not s.loops),
        ("a bar across the top", lambda s: s.widest_stroke(0, 0.3) >= 0.4 and s.longest_across(0, 0.3) >= 0.55),
        ("one stroke down from it", lambda s: s.strokes_across(0.4, 0.95) == 1),
        ("only the bar and that stroke down the middle, unlike a 3", lambda s: s.strokes_down(0.3, 0.7) <= 2),
        ("no base along the bottom", lambda s: s.longest_across(0.85, 1) <= 0.4),
        ("starts top left, ends at the bottom", lambda s: s.end_in(0, 0.55, 0, 0.35) and s.end_in(0, 1, 0.7, 1)),
    ],
    8: [
        ("two loops, one above the other", lambda s: len(s.loops) == 2 and s.loops[0].middle < 0.5 < s.loops[1].middle),
        # An 8's loops meet at its waist; a 0 with a slash through it has two loops side by side.
        ("the loops meet in the middle, not side by side", lambda s: s.loops[0].bottom - s.loops[1].top <= 0.1),
        ("no stroke sticking out", lambda s: len(s.ends) <= 1),
    ],
    9: [
        # The loop starts right at the top; a 4's closed triangle starts lower, under its point.
        ("one loop, high up", lambda s: len(s.loops) == 1 and s.loops[0].top <= 0.3 and s.loops[0].bottom <= 0.7 and s.loops[0].middle <= 0.45),
        ("one stroke down from the loop, and no other", lambda s: s.end_in(0, 1, s.loops[0].bottom + 0.1, 1) and len(s.ends) == 1),
        ("one stroke below the loop, not an 8's open loop", lambda s: s.strokes_across(s.loops[0].bottom + 0.05, 0.95) <= 1 and not s.near_loops),
        ("a round loop, not a 4's triangle", lambda s: s.loops[0].pointed >= 0.45 or s.loops[0].widest <= 0.5),
        ("a pen stroke below the loop, not a thick smudge", lambda s: s.stroke_width(s.loops[0].bottom + 0.05, 0.95) <= 1.8),
    ],
}


def read_digit(mask: np.ndarray) -> DigitGuess:
    # Which digit a character is. mask is True where its ink is.
    shape = measure(mask)
    if shape is None:
        return DigitGuess(None, doubt="There's nothing here to read.")

    # Score every digit: the share of its checks this shape passes (1 = all of them).
    scores = {digit: _score(shape, checks) for digit, checks in DIGITS.items()}
    passed = [digit for digit, score in scores.items() if score == 1]
    ranked = sorted(scores, key=lambda digit: scores[digit], reverse=True)
    best, runner_up = ranked[0], ranked[1]

    # Sure only when exactly one digit passes every check.
    if len(passed) == 1:
        return DigitGuess(passed[0], sure=True)
    # Even the best digit fails most of its checks: probably not a digit at all.
    if scores[best] < MIN_SCORE:
        return DigitGuess(None, doubt="This doesn't look like a digit.")
    # Two digits fit equally well, so name both.
    if len(passed) > 1 or scores[runner_up] == scores[best]:
        return DigitGuess(best, doubt=f"This could be {_a(best)} or {_a(runner_up)}.")
    # One digit fits best, but it still failed a check.
    return DigitGuess(best, doubt=f"This looks most like {_a(best)}, but not clearly.")


# If the digit is an 8, returns "an 8", if is a 5, then returns "a 5"
# Used in hovering over the yellow boxes, when an error or low confidence is given.
def _a(digit: int) -> str:
    return f"an {digit}" if digit == 8 else f"a {digit}"

# measure works in steps:
# 1. crops the numbers into a 48px size, so that each character is measure in the same proportions
# 2. uses _thin and _prune to reduce each number to a single-pixel thickness
# 3. looks for loops with _loops and _filled_loops

def measure(mask: np.ndarray) -> Shape | None:
    # Scale the character to HEIGHT pixels tall and measure its loops and stroke ends.
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return None  # no ink at all

    # Crop tight around the ink, then scale to HEIGHT pixels tall, keeping its shape.
    crop = mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1].astype(np.float32)
    height, width = crop.shape
    new_width = max(1, round(width * HEIGHT / height))
    shrink = cv2.INTER_AREA if height > HEIGHT else cv2.INTER_LINEAR  # each suits shrinking / enlarging
    ink = cv2.resize(crop, (new_width, HEIGHT), interpolation=shrink) >= 0.5

    # Close pinholes and hairline gaps, as pencil leaves them.
    ink = cv2.morphologyEx(np.pad(ink, 2).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
    # Crop again, since the padding added a border.
    ys, xs = np.nonzero(ink)
    if len(ys) == 0:
        return None
    ink = ink[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]

    # Strokes as one-pixel lines, without the short spurs left by pen wobble.
    skeleton = _prune(_thin(ink), max(2, round(SPUR * HEIGHT)))
    # Closed loops, and loops filled in solid with the pen.
    loops = _loops(ink)
    filled, solid = _filled_loops(ink, skeleton, loops)
    # Where strokes end, skipping "ends" inside a filled-in loop (they're just its blob).
    ends = [(x, y) for x, y, inside_solid in _ends(skeleton, solid) if not inside_solid]

    # Bridge gaps up to GAP of the height to find loops that were almost closed.
    gap = max(3, round(GAP * HEIGHT)) | 1  # | 1 makes it odd, as a kernel size needs to be
    bridged = cv2.morphologyEx(np.pad(ink, gap).astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (gap, gap)))
    # Keep only the new ones: loops already found above turn up again here.
    near = [loop for loop in _loops(bridged[gap:-gap, gap:-gap] > 0) if not any(_overlap(loop, other) for other in loops + filled)]

    # Usual pen width: twice the distance from the middle of a stroke to its edge.
    depth = cv2.distanceTransform(np.pad(ink, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    stroke = 2 * float(np.median(depth[skeleton])) if skeleton.any() else 1.0

    # Separate pieces of ink, ignoring specks under 5% of it (a 1 is one piece).
    count, _, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    pieces = sum(1 for area in stats[1:count, cv2.CC_STAT_AREA] if area >= 0.05 * ink.sum())
    return Shape(ink, sorted(loops + filled, key=lambda loop: loop.top), ends, near, max(stroke, 1.0), pieces)


def _score(shape: Shape, checks: list[tuple[str, Check]]) -> float:
    # The share of one digit's checks that the shape passes, from 0 to 1.
    passed = 0
    for _, check in checks:  # the description is only for people reading DIGITS
        try:
            passed += bool(check(shape))
        except IndexError:  # a check about a loop, on a character without one
            pass
    return passed / len(checks)


def _one_stroke(shape: Shape) -> bool:
    # A 1: one straight upright stroke in one piece, perhaps with a flag
    # hanging down its left side from the top and a foot along the bottom.
    # Follow the right edge of the right-most stroke in each row down to just
    # above the foot: it must be straight and thin. Beside it there may only
    # be the flag: a straight stroke that leaves the top of the 1 and ends
    # free lower down, in the top half. (A 4's left stroke instead joins the
    # upright through a bar lower down, and a 9 left open curves back.)
    if shape.pieces > 1:
        return False  # a 1 is written in one go
    if shape.aspect < 0.3:
        return True  # so narrow it can only be a plain upright line
    height = shape.ink.shape[0]
    edges, widths, flag = [], [], []  # per row: the upright's right edge, its width, and where the flag is
    # Rows from 10% to 80% down: below the very top, above any foot.
    for number in range(int(0.1 * height), int(0.8 * height)):
        runs = _runs(shape.ink[number])
        # Only the pointed tip of a flag may hang beside the upright below the top half.
        tip = len(runs) == 2 and runs[0][1] - runs[0][0] <= 0.05 * height
        if not runs or len(runs) > 2 or (len(runs) == 2 and number > 0.55 * height and not tip):
            return False  # a gap, or more beside the upright than a flag
        start, end = runs[-1]  # the right-most stroke is the upright
        if len(runs) == 2:
            flag.append((runs[0][0] + runs[0][1]) / 2)  # the left stroke is the flag: note its middle
        elif end - start > 0.25 * height:
            if not _upright_below(shape, number):
                # A thick foot reaching up into these rows: the upright ends here.
                # Leave out the last few rows too, where its edge bulges out into the foot.
                middle = np.median(edges) if edges else end
                for _ in range(int(0.12 * height)):
                    if edges and edges[-1] > middle + 1:
                        edges.pop()
                break
            if flag:
                return False  # something joins the upright below the flag: a 4's bar
            edges.append(end)  # a flag joining the upright: its edge counts, but not its width
            continue
        edges.append(end)
        widths.append(end - start)
    if len(edges) < 0.3 * height:
        return False  # too little upright above the wide part to be a 1
    # Going down, a flag moves away from the upright (to the left), never back towards it.
    if any(lower > upper + 1 for upper, lower in zip(flag, flag[1:])):
        return False  # the "flag" curves back towards the upright
    # Fit a straight line to the right edge: it may lean a little, but not bend.
    rows = np.arange(len(edges))
    slant, offset = np.polyfit(rows, edges, 1)
    wobble = np.abs(np.polyval([slant, offset], rows) - edges).max()  # furthest the edge strays from that line
    thin = bool(widths) and float(np.median(widths)) <= 0.25 * height
    return abs(slant) <= 0.45 and wobble <= 0.06 * height and thin


def _tail_curls_up(shape: Shape) -> bool:
    # Whether a 5's bowl comes round and its tail curls back up, ending at the
    # lower left. Above that end, the left side has a gap where the bowl swung
    # out to the right; a 6 left open is inked all the way down its back instead.
    if shape.pieces > 2:
        return False  # a 5 is one or two strokes; more pieces means broken strokes, and gaps that mean nothing
    for x, y in shape.ends:
        if x <= 0.45 and 0.55 <= y <= 0.85 and shape.inked(0, 0.3, 0.35, y - 0.05) < 1:
            return True
    return False


def _above_base(shape: Shape) -> Shape:
    # The character cut off on the right where its ink above the bottom 30%
    # ends, if a base sticks out well past that; otherwise the character as it is.
    columns = np.nonzero(shape.rows(0, 0.7).any(axis=0))[0]
    width = shape.ink.shape[1]
    right = columns[-1] + 1 if columns.size else width
    if right > (1 - LONG_BASE) * width:
        return shape
    # Stroke ends are fractions of the width, so stretch them to fit the narrower box.
    return Shape(ink=shape.ink[:, :right], ends=[(x * width / right, y) for x, y in shape.ends])


def _upright_below(shape: Shape, row: int) -> bool:
    # Whether a thin upright stroke carries on below a row, as under a 4's bar,
    # rather than the ink just ending there, as under a 1's foot.
    height = shape.ink.shape[0]
    thin = 0
    for line in shape.ink[row + 1 :]:
        runs = _runs(line)
        if len(runs) == 1 and runs[0][1] - runs[0][0] <= 0.25 * height:
            thin += 1
    return thin >= 0.1 * height


def _loops(ink: np.ndarray) -> list[Loop]:
    # Holes enclosed by the strokes.
    padded = np.pad(ink, 1).astype(np.uint8)  # a blank border, so ink touching the edge still has an outline
    # RETR_CCOMP gives two levels of outline: the ink's outer edges, and the holes inside them.
    contours, hierarchy = cv2.findContours(padded, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    loops = []
    for contour, (_, _, _, parent) in zip(contours, hierarchy[0] if hierarchy is not None else []):
        if parent < 0:
            continue  # an outline, not a hole
        # Fill the hole's outline in, and keep only the paper inside it.
        inside = np.zeros_like(padded)
        cv2.drawContours(inside, [contour], -1, 1, -1)
        hole = ((inside > 0) & (padded == 0))[1:-1, 1:-1]
        if hole.sum() >= MIN_LOOP * HEIGHT * HEIGHT:  # smaller ones are pinholes in the ink
            loops.append(_loop(hole, ink.shape))
    return loops


def _filled_loops(ink: np.ndarray, skeleton: np.ndarray, loops: list[Loop]) -> tuple[list[Loop], np.ndarray]:
    # Loops filled in solid with the pen: parts at least FILLED times as thick
    # as the character's usual stroke. Returns them and where they are.
    solid = np.zeros(ink.shape, bool)
    # depth: how far each ink pixel is from the nearest paper. Thick parts are deep.
    depth = cv2.distanceTransform(np.pad(ink, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    if not skeleton.any():
        return [], solid
    usual = float(np.median(depth[skeleton]))  # half the usual stroke width
    # The cores of unusually thick parts; each separate core is one candidate.
    core = (depth >= max(FILLED * usual, 2.5)).astype(np.uint8)
    count, labels = cv2.connectedComponents(core, connectivity=8)
    found = []
    for label in range(1, count):
        part = labels == label
        # Grow the core back out by its depth to get the whole thick region.
        radius = int(np.ceil(depth[part].max()))
        disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        region = (cv2.dilate(part.astype(np.uint8), disk) > 0) & ink
        if region.sum() < MIN_FILLED_LOOP * HEIGHT * HEIGHT:
            continue  # too little ink to be a loop
        ys, xs = np.nonzero(region)
        if min(np.ptp(ys), np.ptp(xs)) + 1 < FILLED_SIZE * HEIGHT:
            continue  # a thick corner where two strokes meet (a 1's flag), not a filled-in loop
        loop = _loop(region, ink.shape)
        if any(_overlap(loop, other) for other in loops):
            continue  # the thick ring around an open loop already found
        found.append(loop)
        solid |= region  # remembered so stroke ends inside it can be ignored
    return found, solid

# Decides whether or not two loops are overlapping, so that a loop isn't counted twice. 
# Works in the case of an 8, where two 
def _overlap(a: Loop, b: Loop) -> bool:
    return a.left < b.right and b.left < a.right and a.top < b.bottom and b.top < a.bottom


def _loop(area: np.ndarray, size: tuple[int, int]) -> Loop:
    # Describe a loop's pixels as a Loop, with positions as fractions of the character's size.
    height, width = size
    ys, xs = np.nonzero(area)
    widths = area[ys.min() : ys.max() + 1].sum(axis=1)  # how wide the loop is in each of its rows
    quarter = max(1, len(widths) // 4)  # rows in its top quarter (at least one)
    return Loop(
        top=ys.min() / height,
        bottom=(ys.max() + 1) / height,
        left=xs.min() / width,
        right=(xs.max() + 1) / width,
        widest=float(np.argmax(widths) / max(len(widths) - 1, 1)),  # 0 = widest at its top, 1 = at its bottom
        pointed=float(widths[:quarter].mean() / widths.max()),  # a narrow top (a 4's triangle) is low
    )


def _ends(skeleton: np.ndarray, solid: np.ndarray) -> list[tuple[float, float, bool]]:
    # Stroke ends (x, y) as fractions, and whether each is inside a filled-in loop.
    ends = _neighbours(skeleton)[1] & skeleton  # line pixels that are the end of a line
    # Neighbouring end pixels are one end, at their centre.
    count, _, _, centres = cv2.connectedComponentsWithStats(ends.astype(np.uint8), connectivity=8)
    height, width = skeleton.shape
    result = []
    for x, y in centres[1:count]:  # label 0 is the background
        inside = bool(solid[int(round(y)), int(round(x))])
        result.append((float(x / max(width - 1, 1)), float(y / max(height - 1, 1)), inside))
    return result


def _thin(ink: np.ndarray) -> np.ndarray:
    # Zhang-Suen thinning: peel pixels off the outside of the strokes until
    # each is a line one pixel wide, without breaking or shortening it.
    image = np.pad(ink, 1).astype(np.uint8)  # a blank border so every pixel has 8 neighbours
    while True:
        changed = False
        # Two half-steps, peeling from opposite sides, so lines end up centred in the stroke.
        for step in (0, 1):
            # The neighbours, clockwise from the one above (p2) to the one above-left (p9).
            p2, p3, p4, p5, p6, p7, p8, p9 = _around(image)
            count = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            ring = [p2, p3, p4, p5, p6, p7, p8, p9, p2]
            crossings = sum(((a == 0) & (b == 1)).astype(np.uint8) for a, b in zip(ring, ring[1:]))
            # Safe to peel: on the stroke's edge (2-6 neighbours), and its neighbours
            # form one unbroken arc, so removing it can't split the line in two.
            peel = (image[1:-1, 1:-1] == 1) & (count >= 2) & (count <= 6) & (crossings == 1)
            if step == 0:
                peel &= (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)  # on the bottom or right edge
            else:
                peel &= (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)  # on the top or left edge
            if peel.any():
                image[1:-1, 1:-1][peel] = 0
                changed = True
        if not changed:  # nothing left to peel: every stroke is one pixel wide
            return image[1:-1, 1:-1].astype(bool)


def _prune(skeleton: np.ndarray, length: int) -> np.ndarray:
    # Remove branches shorter than `length`: trim every stroke end back by
    # that much, then grow the ends that are left back along the strokes.
    # Trim: remove the end pixel of every line (and lone dots), one pixel at a time.
    # Short spurs disappear completely; real strokes just get shorter.
    trimmed = skeleton.copy()
    for _ in range(length):
        count, ends = _neighbours(trimmed)
        tips = trimmed & (ends | (count == 0))
        if not tips.any():
            break  # nothing left with an end, such as a closed loop
        trimmed &= ~tips
    # Grow: from the ends that survived, put the trimmed pixels back along the
    # original lines. Spurs that vanished have no end left to grow from.
    grown = trimmed & _neighbours(trimmed)[1]
    for _ in range(length):
        grown = (cv2.dilate(grown.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & skeleton
    return trimmed | grown


def _neighbours(skeleton: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # For every pixel: how many of its 8 neighbours are set, and whether it is
    # a stroke end (its set neighbours form one unbroken arc around it).
    image = np.pad(skeleton, 1).astype(np.uint8)
    around = _around(image)
    count = sum(around)
    # Walk once round the 8 neighbours (back to the first) counting paper-to-ink steps:
    # 1 means the neighbours are one arc, so the line only leaves this pixel one way.
    ring = list(around) + [around[0]]
    crossings = sum(((a == 0) & (b == 1)).astype(np.uint8) for a, b in zip(ring, ring[1:]))
    return count, (crossings == 1) & (count >= 1)


def _around(image: np.ndarray) -> tuple[np.ndarray, ...]:
    # The 8 neighbours of every inner pixel, clockwise from the one above.
    # Each is the image shifted one pixel, so all pixels are handled at once.
    return (
        image[:-2, 1:-1], image[:-2, 2:], image[1:-1, 2:], image[2:, 2:],
        image[2:, 1:-1], image[2:, :-2], image[1:-1, :-2], image[:-2, :-2],
    )


def _runs(line: np.ndarray) -> list[tuple[int, int]]:
    # The stretches of ink along one row or column, as (start, end) pairs.
    # Pad with paper at both ends, then mark where paper turns to ink (+1) and ink to paper (-1).
    edges = np.diff(np.concatenate([[0], line.astype(np.int8), [0]]))
    # end is one past the last inked pixel, so end - start is the stretch's length.
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))
