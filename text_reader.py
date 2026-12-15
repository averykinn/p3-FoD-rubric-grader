# Read the handwritten team member names and comments on a straightened rubric.
#
# Works on the output of aligner.align(), like grader.py, so every line is at a
# known spot. The writing on each line is cleaned up with plain OpenCV steps and
# handed to a small text recogniser (RapidOCR's PP-OCR recognition model: about
# 11 MB, runs on the CPU in a few hundredths of a second per line, no internet
# needed). It is not a language model, and handwriting is hard for it: expect
# roughly one letter in five to be wrong. So what it reads is only a first
# guess, for the TA to check and fix on the review screen.
#
# Cleaning up a line, before the recogniser sees it:
# 1. The blank rubric is lined up with the scan around the line (a scan can be
#    a few pixels off there even after straightening), and its print, such as
#    the line written on and the "1." before it, is wiped out. Any long
#    straight run of ink is wiped out too: that's the printed line, wherever
#    the scan put it.
# 2. Pen strokes that crossed the wiped-out line are joined up again.
# 3. Each separate mark is kept only if it belongs to this line: it has to end
#    near the line, the way letters sit on it. So the tail of a "y" from the
#    line above, or the top of a tall letter from the line below, is left out.
#    Faint smudges with no clearly dark part are left out as well.
# 4. If too little ink is left, the line is blank. Otherwise what's left is cut
#    out tightly, on white, so the recogniser sees only the writing.
# Names are read as letters only (the model also knows digits, punctuation and
# Chinese characters), one word at a time, and capitalised like a name.
#
# If RapidOCR isn't installed, nothing is read and the boxes start empty.

import string
from functools import cache
from pathlib import Path

import cv2
import numpy as np

from grader import PARTICIPATION_Y, QUESTIONS, measure_ink
from rasterizer import DEFAULT_DPI

# The printed lines the names and comments are written on, in PDF points on
# the blank rubric. Each comment line is level with a team member's line.
LINE_Y = tuple(y + 9 for y in PARTICIPATION_Y)  # each line's height on the page
LINE_GAP = (LINE_Y[-1] - LINE_Y[0]) / (len(LINE_Y) - 1)  # from one line to the next
NAME_X = (42, 200)  # left and right ends of the name lines
COMMENT_X = (470, 870)  # ...and of the comment lines
MEMBER_KEYS = tuple(question.key for question in QUESTIONS if question.name_box is not None)

# Ink is measured from 0 (paper) to 1 (black), compared with the paper around it.
FAINT = 0.12  # at least this dark can be part of a pen or pencil stroke...
CLEAR = 0.25  # ...but a mark needs some ink at least this dark to count, so a smudge doesn't
PRINTED_RUN = 20  # points: a straight level run of ink this long is a printed line, not writing
SHIFT = 4  # points the blank rubric may be off around a line, either way
WRITTEN = 14  # square points of ink a line needs to count as written on (a speck or tick has less)
WORD_GAP = 12  # points: a gap in the writing this wide is a space between words
MARGIN = 5  # points of white left around the writing for the recogniser

NAME_CHARACTERS = string.ascii_letters + "-'"
COMMENT_CHARACTERS = string.ascii_letters + string.digits + string.punctuation + " "


def read_text(aligned: np.ndarray, blank: np.ndarray, dpi: int = DEFAULT_DPI) -> tuple[dict[str, str], str]:
    # Read every name line and comment line. blank is the blank rubric
    # (template.gray). Returns ({member key: name}, comments), with "" for
    # lines that are empty or couldn't be read. Comment lines are joined
    # with line breaks.
    scale = dpi / 72
    ink = measure_ink(_to_gray(aligned), scale)
    # The blank rubric's ink, with a border so it can be shifted at the edges.
    shift = round(SHIFT * scale)
    printed = cv2.copyMakeBorder(measure_ink(blank, scale), shift, shift, shift, shift, cv2.BORDER_CONSTANT, value=0)
    names = {}
    for key, y in zip(MEMBER_KEYS, LINE_Y):
        writing, ink_left = find_writing(ink, printed, NAME_X, y, scale)
        names[key] = _read_name(writing, ink_left, scale)
    lines = []
    for y in LINE_Y:
        writing, ink_left = find_writing(ink, printed, COMMENT_X, y, scale)
        lines.append(_read_comment(writing, ink_left, scale))
    return names, "\n".join(line for line in lines if line)


def find_writing(ink: np.ndarray, printed: np.ndarray, x: tuple[float, float], y: float, scale: float) -> tuple[np.ndarray, np.ndarray]:
    # The handwriting on one line, as (mask of its pixels, its ink) in an
    # area from well above the line to well below it. printed is the blank
    # rubric's ink with a SHIFT border all round (see read_text).
    shift = round(SHIFT * scale)
    left, right = round(x[0] * scale), round(x[1] * scale)
    top = max(round((y - LINE_GAP - 20) * scale), 0)
    bottom = min(round((y + 0.75 * LINE_GAP) * scale), ink.shape[0])
    scan = ink[top:bottom, left:right]

    # 1. Wipe out the blank rubric's print, lined up where it best matches the scan.
    around = printed[top : bottom + 2 * shift, left : right + 2 * shift]
    match = cv2.matchTemplate(around, scan, cv2.TM_CCORR)
    _, _, _, (dx, dy) = cv2.minMaxLoc(match)
    print_here = around[dy : dy + scan.shape[0], dx : dx + scan.shape[1]] > 0.15
    run = round(PRINTED_RUN * scale)
    level_lines = cv2.morphologyEx((scan >= FAINT).astype(np.uint8), cv2.MORPH_OPEN, np.ones((1, run), np.uint8)).astype(bool)
    wiped = _grow(print_here | level_lines, 3, 3)
    faint = (scan >= FAINT) & ~wiped
    clear = (scan >= CLEAR) & ~wiped

    # 2. Join up strokes that crossed a wiped-out line: fill the gap only
    # where there's writing just above and just below it.
    joined = cv2.morphologyEx(faint.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((11, 1), np.uint8)).astype(bool)
    near = round(1.5 * scale)
    above_and_below = np.roll(faint, near, axis=0) & np.roll(faint, -near, axis=0)
    faint |= joined & wiped & (~level_lines | above_and_below)

    # 3. Keep the marks that end near this line and have some clear ink in them.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(faint.astype(np.uint8), connectivity=8)
    has_clear = np.zeros(count, bool)
    has_clear[np.unique(labels[clear])] = True
    line_row = y * scale - top
    lowest = stats[:, cv2.CC_STAT_TOP] + stats[:, cv2.CC_STAT_HEIGHT] - 1
    keep = has_clear & (np.abs(lowest - line_row) < LINE_GAP * scale / 2) & (stats[:, cv2.CC_STAT_AREA] >= 4)
    keep[0] = False  # the background
    writing = keep[labels]
    return writing, np.where(writing, scan, 0)


def _read_name(writing: np.ndarray, ink: np.ndarray, scale: float) -> str:
    if writing.sum() < WRITTEN * scale * scale:
        return ""
    words = []
    for start, end in _words(writing, scale):
        word = np.zeros_like(writing)
        word[:, start:end] = writing[:, start:end]
        if word.sum() >= WRITTEN * scale * scale / 4:  # not a stray dot off to one side
            words.append(_recognise(_cut_out(word, ink, scale), NAME_CHARACTERS, ignore_case=True))
    return _as_name(" ".join(word for word in words if word))


def _read_comment(writing: np.ndarray, ink: np.ndarray, scale: float) -> str:
    if writing.sum() < WRITTEN * scale * scale:
        return ""
    return _recognise(_cut_out(writing, ink, scale), COMMENT_CHARACTERS)


def _words(writing: np.ndarray, scale: float) -> list[tuple[int, int]]:
    # (first column, column after the last) of each word: writing split at gaps wider than WORD_GAP.
    columns = np.flatnonzero(writing.any(axis=0))
    breaks = np.flatnonzero(np.diff(columns) > WORD_GAP * scale)
    starts = [columns[0]] + [columns[i + 1] for i in breaks]
    ends = [columns[i] + 1 for i in breaks] + [columns[-1] + 1]
    return list(zip(starts, ends))


def _cut_out(writing: np.ndarray, ink: np.ndarray, scale: float) -> np.ndarray:
    # The writing alone, dark on white, cut out tightly with a MARGIN all round.
    rows, columns = np.nonzero(writing)
    top, bottom, left, right = rows.min(), rows.max() + 1, columns.min(), columns.max() + 1
    image = (255 * (1 - ink[top:bottom, left:right])).astype(np.uint8)
    margin = round(MARGIN * scale)
    return cv2.copyMakeBorder(image, margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=255)


def _recognise(image: np.ndarray, characters: str, ignore_case: bool = False) -> str:
    # The text in a cut-out line or word, using only the given characters.
    # With ignore_case, a letter's capital and small forms count as one
    # letter, so a doubtful case doesn't cost it the letter; it comes back
    # in small letters.
    recogniser = _recogniser()
    if recogniser is None:
        return ""
    labels, groups = _choices(characters, ignore_case)
    height, width = image.shape[:2]
    batch = recogniser.resize_norm_img(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), width / height)[np.newaxis].astype(np.float32)
    scores = recogniser.session(batch)[0][0]  # one row per slice of the image, one column per character the model knows
    chosen = np.stack([scores[:, group].sum(axis=1) for group in groups], axis=1).argmax(axis=1)
    # Each slice names its most likely choice (0 = no character there). A
    # character spread over several slices in a row counts once.
    text = [labels[choice] for n, choice in enumerate(chosen) if choice and (n == 0 or choice != chosen[n - 1])]
    return "".join(text).strip()


@cache
def _choices(characters: str, ignore_case: bool) -> tuple[list[str], list[list[int]]]:
    # The recogniser's columns grouped into the choices allowed: "no character"
    # first, then each allowed character (capital and small together with ignore_case).
    known = _recogniser().postprocess_op.character  # column 0 is "no character"
    groups = {"": [0]}
    for column, character in enumerate(known):
        if column and character in characters:
            groups.setdefault(character.lower() if ignore_case else character, []).append(column)
    return list(groups), list(groups.values())


def _as_name(text: str) -> str:
    # "jOHN" -> "John", "mary-ann" -> "Mary-Ann", "sam altman" -> "Sam Altman"
    letters = []
    for index, letter in enumerate(text):
        starts_word = index == 0 or text[index - 1] in " -"
        letters.append(letter.upper() if starts_word else letter.lower())
    return "".join(letters)


def _grow(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    return cv2.dilate(mask.astype(np.uint8), np.ones((height, width), np.uint8)).astype(bool)


@cache
def _recogniser():
    # RapidOCR's text recogniser, loaded the first time it's needed, or None
    # if RapidOCR isn't installed. Only its recognition model is loaded: where
    # the lines are is already known, so its text-finding model isn't needed.
    # (Loading it directly, rather than through RapidOCR(), also lets
    # PyInstaller see the import when building the .exe.)
    try:
        import rapidocr_onnxruntime
        from rapidocr_onnxruntime.ch_ppocr_v3_rec import TextRecognizer
    except ImportError:
        return None
    model = Path(rapidocr_onnxruntime.__file__).parent / "models" / "ch_PP-OCRv3_rec_infer.onnx"
    # The same settings as RapidOCR's own config.yaml.
    return TextRecognizer({"use_cuda": False, "model_path": str(model), "rec_img_shape": [3, 48, 320], "rec_batch_num": 6})


def _to_gray(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
