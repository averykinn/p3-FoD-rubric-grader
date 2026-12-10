# Fake rubric scans for the tests: the blank rubric with bubbles filled in,
# names and header numbers written on, and the page tilted the way a scanner
# or camera would.

import sys
from pathlib import Path

import cv2
import numpy as np
import pymupdf

sys.path.insert(0, str(Path(__file__).parent.parent))

from grader import QUESTIONS  # noqa: E402
from rasterizer import DEFAULT_DPI  # noqa: E402

SCALE = DEFAULT_DPI / 72  # pixels per PDF point in a page at the default DPI
QUESTIONS_BY_KEY = {question.key: question for question in QUESTIONS}

PEN = 35  # grey level of a solid pen mark
PENCIL = 115  # a firm pencil mark
FAINT_PENCIL = 195  # a very light mark, or one that was rubbed out


def blank_page(template) -> np.ndarray:
    return cv2.cvtColor(template.gray, cv2.COLOR_GRAY2BGR)


def filled_page(template, answers: dict[str, int], shade: int = PEN) -> np.ndarray:
    # The blank rubric with one bubble filled in per question, e.g. {"quality": 7}.
    page = blank_page(template)
    for key, score in answers.items():
        mark(page, key, score, shade)
    return page


def mark(page: np.ndarray, key: str, score: int, shade: int = PEN, size: float = 0.9) -> None:
    # Fill in the bubble for `score`. size is the mark's radius as a fraction of the bubble's.
    question = QUESTIONS_BY_KEY[key]
    x, y = question.centres[question.scores.index(score)]
    radius = round(11 * size * SCALE)
    cv2.circle(page, (round(x * SCALE), round(y * SCALE)), radius, (shade, shade, shade), -1, cv2.LINE_AA)


def cross(page: np.ndarray, key: str, score: int, shade: int = PEN) -> None:
    # Put an X through a bubble instead of filling it in.
    question = QUESTIONS_BY_KEY[key]
    x, y = (round(v * SCALE) for v in question.centres[question.scores.index(score)])
    r = round(9 * SCALE)
    cv2.line(page, (x - r, y - r), (x + r, y + r), (shade, shade, shade), 4, cv2.LINE_AA)
    cv2.line(page, (x - r, y + r), (x + r, y - r), (shade, shade, shade), 4, cv2.LINE_AA)


def tick(page: np.ndarray, key: str, score: int, width: int = 3, shade: int = PEN) -> None:
    # A check mark through a bubble. width is the pen line in pixels (3 px is about 0.5 mm at 150 dpi).
    question = QUESTIONS_BY_KEY[key]
    x, y = (v * SCALE for v in question.centres[question.scores.index(score)])
    points = np.array([(x - 7 * SCALE, y), (x - 2 * SCALE, y + 6 * SCALE), (x + 8 * SCALE, y - 8 * SCALE)], np.int32)
    cv2.polylines(page, [points], False, (shade, shade, shade), width, cv2.LINE_AA)


def write_name(page: np.ndarray, member: int, name: str = "Student", shade: int = 50) -> None:
    # Handwriting sits just above the printed name line (9 pt below the bubbles' centre).
    y = QUESTIONS_BY_KEY[f"member_{member}"].centres[0][1]
    baseline = (round(50 * SCALE), round((y + 6) * SCALE))
    cv2.putText(page, name, baseline, cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.3, (shade, shade, shade), 2, cv2.LINE_AA)


def _arc(x: float, y: float, across: float, down: float, start: int, end: int) -> list[tuple[float, float]]:
    # Points along an oval centred on (x, y), from angle start to end in
    # degrees (0 = right, 90 = down), in a box 1 wide and 1 tall.
    points = cv2.ellipse2Poly((0, 0), (1000, 1000), 0, start, end, 10)
    return [(x + across * px / 1000, y + down * py / 1000) for px, py in points]


# Pen strokes for each digit, drawn the way people usually write them, in a
# box 1 wide and 1 tall with y going down.
DIGIT_STROKES: dict[str, list[list[tuple[float, float]]]] = {
    "0": [_arc(0.5, 0.5, 0.48, 0.5, 0, 360)],
    "1": [[(0.25, 0.2), (0.6, 0.0), (0.55, 1.0)]],
    "2": [_arc(0.5, 0.28, 0.45, 0.28, 190, 375) + [(0.05, 1.0), (0.95, 1.0)]],
    "3": [_arc(0.48, 0.25, 0.42, 0.25, 200, 450) + _arc(0.48, 0.74, 0.47, 0.26, 270, 500)],
    "4": [[(0.7, 0.0), (0.0, 0.65), (1.0, 0.65)], [(0.7, 0.0), (0.7, 1.0)]],
    "5": [[(0.9, 0.0), (0.15, 0.0), (0.1, 0.45)] + _arc(0.48, 0.69, 0.47, 0.31, 230, 500)],
    "6": [[(0.8, 0.0), (0.5, 0.1), (0.25, 0.3), (0.08, 0.55)] + _arc(0.5, 0.72, 0.45, 0.28, 180, 540)],
    "7": [[(0.0, 0.0), (1.0, 0.0), (0.35, 1.0)]],
    "8": [_arc(0.5, 0.25, 0.38, 0.25, 0, 360), _arc(0.5, 0.75, 0.47, 0.25, 0, 360)],
    "9": [_arc(0.5, 0.27, 0.45, 0.27, 0, 360), [(0.95, 0.27), (0.9, 1.0)]],
}


def write_digits(page: np.ndarray, left: float, bottom: float, text: str, height: float = 22, pen: int = 3, slant: float = 0.1, shade: int = PEN) -> None:
    # Handwrite digits with their bottom-left corner at (left, bottom) in PDF
    # points. height is in points, pen is the line width in pixels (3 px is
    # about 0.5 mm at 150 dpi) and slant leans the tops to the right.
    width, gap = 0.6 * height, 0.25 * height
    for digit in text:
        if digit == ":":  # two dots, one above the other
            for y in (0.35, 0.9):
                centre = (round((left + 0.05 * height) * SCALE), round((bottom - height * (1 - y)) * SCALE))
                cv2.circle(page, centre, pen, (shade, shade, shade), -1, cv2.LINE_AA)
            left += 0.1 * height + gap
            continue
        for stroke in DIGIT_STROKES[digit]:
            points = [((left + width * (x + slant * (1 - y))) * SCALE, (bottom - height * (1 - y)) * SCALE) for x, y in stroke]
            cv2.polylines(page, [np.round(points).astype(np.int32)], False, (shade, shade, shade), pen, cv2.LINE_AA)
        left += width + gap


# Where to write in each header blank: the start of the blank and the
# bottom of the writing, just above the printed line, in PDF points.
HEADER_SPOTS = {"class_time": (130, 64), "team": (262, 64), "round": (510, 64)}


def write_header(page: np.ndarray, key: str, text: str, lower: float = 0, **style) -> None:
    # Fill in one of the Class Time, Team # and Round # blanks, e.g. write_header(page, "team", "4").
    # lower moves the writing down that many points, onto or through the printed line.
    left, bottom = HEADER_SPOTS[key]
    write_digits(page, left, bottom + lower, text, **style)


def tilt(page: np.ndarray, angle: float, seed: int = 0, background: int = 255) -> np.ndarray:
    # Rotate the page and warp it a little, like a crooked scan or a phone photo.
    rng = np.random.default_rng(seed)
    height, width = page.shape[:2]
    side = int(1.3 * np.hypot(width, height))
    radians = np.deg2rad(angle)
    rotation = np.array([[np.cos(radians), -np.sin(radians)], [np.sin(radians), np.cos(radians)]])
    corners = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float32)
    moved = (corners - [width / 2, height / 2]) @ rotation.T * 1.1 + side / 2
    moved += rng.uniform(-30, 30, moved.shape)
    matrix = cv2.getPerspectiveTransform(corners, moved.astype(np.float32))
    shade = (background, background, background)
    scan = cv2.warpPerspective(page, matrix, (side, side), borderValue=shade)
    noise = rng.normal(0, 5, scan.shape)
    return np.clip(scan + noise, 0, 255).astype(np.uint8)


def save_pdf(images: list[np.ndarray], path: Path, dpi: int = DEFAULT_DPI) -> Path:
    # Save images as an image-only PDF, one per page, like a scanner does.
    with pymupdf.open() as doc:
        for image in images:
            ok, png = cv2.imencode(".png", image)
            assert ok
            height, width = image.shape[:2]
            page = doc.new_page(width=width * 72 / dpi, height=height * 72 / dpi)
            page.insert_image(page.rect, stream=png.tobytes())
        doc.save(path)
    return path
