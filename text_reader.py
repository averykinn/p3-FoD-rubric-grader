# Read the handwritten team member names and comments on a straightened rubric.
#
# Works on the output of aligner.align(), like grader.py, so every line is at a
# known spot. Each line that has writing on it is cut out and handed to a small
# text recogniser (RapidOCR's PP-OCR recognition model: about 11 MB, runs on the
# CPU in a few hundredths of a second per line, no internet needed). It is not
# a language model, and handwriting is hard for it: expect roughly one letter in
# three to be wrong. So what it reads is only a first guess; the review screen
# shows the handwriting next to each box so the TA can fix it.
#
# If RapidOCR isn't installed, nothing is read and the boxes start empty.

from functools import cache
from pathlib import Path

import cv2
import numpy as np

from grader import PARTICIPATION_Y, QUESTIONS, measure_ink
from rasterizer import DEFAULT_DPI

# The printed lines the names and comments are written on, in PDF points on
# the blank rubric. Each comment line is level with a team member's line.
LINE_Y = tuple(y + 9 for y in PARTICIPATION_Y)  # each line's height on the page
ABOVE, BELOW = 30, 6  # how far above and below a line its writing can reach
NAME_X = (42, 200)  # left and right ends of the name lines
COMMENT_X = (470, 870)  # ...and of the comment lines
MEMBER_KEYS = tuple(question.key for question in QUESTIONS if question.name_box is not None)

# A line counts as written on when at least this share of its area is
# clearly darker than the blank rubric there.
WRITING = 0.004
DARK = 0.3  # how much darker than the blank rubric a pixel must be to count (0 = paper, 1 = black)


def read_text(aligned: np.ndarray, blank: np.ndarray, dpi: int = DEFAULT_DPI) -> tuple[dict[str, str], str]:
    # Read every name line and comment line. blank is the blank rubric
    # (template.gray). Returns ({member key: name}, comments), with "" for
    # lines that are empty or couldn't be read. Comment lines are joined
    # with line breaks.
    gray = _to_gray(aligned)
    scale = dpi / 72
    # How dark everything is compared with the paper around it, on the scan
    # and on the blank rubric (with its print spread out a little, so a scan
    # that's a pixel or two off doesn't make the printed line count as writing).
    extra = measure_ink(gray, scale) - cv2.dilate(measure_ink(blank, scale), np.ones((5, 5), np.uint8))
    names = {key: _read_line(gray, extra, NAME_X, y, dpi) for key, y in zip(MEMBER_KEYS, LINE_Y)}
    lines = [_read_line(gray, extra, COMMENT_X, y, dpi) for y in LINE_Y]
    return names, "\n".join(line for line in lines if line)


def line_area(x: tuple[float, float], y: float, dpi: int = DEFAULT_DPI) -> tuple[int, int, int, int]:
    # One line's area in pixels: left, top, right, bottom.
    scale = dpi / 72
    return (round(x[0] * scale), round((y - ABOVE) * scale), round(x[1] * scale), round((y + BELOW) * scale))


def _read_line(gray: np.ndarray, extra: np.ndarray, x: tuple[float, float], y: float, dpi: int) -> str:
    # extra: how much more ink each pixel has than the blank rubric.
    left, top, right, bottom = line_area(x, y, dpi)
    scan = gray[top:bottom, left:right]
    # Empty unless enough of the line is clearly darker than the blank rubric
    # (a tick mark or a speck of dust isn't).
    if scan.size == 0 or float((extra[top:bottom, left:right] >= DARK).mean()) < WRITING:
        return ""
    recognise = _recogniser()
    if recognise is None:
        return ""
    (text, _score), = recognise([cv2.cvtColor(scan, cv2.COLOR_GRAY2BGR)])[0]
    # The model also knows Chinese characters; a handwritten English line never has them.
    return "".join(c for c in text if c.isascii()).strip()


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
