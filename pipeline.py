# Turn uploaded rubric PDFs into pages ready for review, and write the
# reviewed scores to an Excel workbook.
#
# This is everything the app does apart from drawing the screens, so it can
# be used and tested without a window:
#
#     template = get_template()
#     for page, image in scan_pdf("scans.pdf", template):
#         print(page.page_number, page.answers, page.notes)

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import numpy as np
import pymupdf
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from aligner import AlignmentError, Template, align_all, load_template
from grader import QUESTIONS, read_page
from rasterizer import DEFAULT_DPI, rasterize_page

# Phone photos saved as PDF can have enormous pages (a 72 dpi photo of a
# sheet of paper is several feet across). Render those smaller: the aligner
# scales every page to the template's size anyway.
MAX_RENDER_SIDE = 3000  # pixels

COLUMNS = ["File", "Page", "Rubric"] + [question.label for question in QUESTIONS] + ["Comments"]
LABEL_COLUMNS = 3  # File, Page and Rubric name each row

QUESTIONS_BY_KEY = {question.key: question for question in QUESTIONS}

UNREAD_NOTE = "This page couldn't be read. Type the score from the paper."

HEADER_FILL = PatternFill("solid", fgColor="FFD9B3")
LABEL_FILL = PatternFill("solid", fgColor="F2F2F2")
HEADER_BORDER = Border(bottom=Side("medium"))
LABEL_BORDER = Border(right=Side("thin"))


@dataclass
class PageResult:
    source: Path  # the PDF this page came from
    page_number: int  # counting from 1
    answers: dict[str, str]  # text for each score box by question key, "" if blank
    notes: dict[str, str] = field(default_factory=dict)  # boxes worth a second look, and why
    comments: str = ""
    error: str = ""  # set when the page couldn't be straightened, so nothing was read
    rubric: int = 1  # which rubric on the page
    rubrics_on_page: int = 1

    @property
    def where(self) -> str:
        # "page 2", or "page 2, rubric 3 of 4" when the page held several rubrics.
        if self.rubrics_on_page == 1:
            return f"page {self.page_number}"
        return f"page {self.page_number}, rubric {self.rubric} of {self.rubrics_on_page}"


@cache
def get_template() -> Template:
    # The blank rubric, rendered once and reused for every page.
    return load_template(dpi=DEFAULT_DPI)


def count_pages(pdf_path: str | Path) -> int:
    with pymupdf.open(pdf_path) as doc:
        _check_readable(doc)
        return doc.page_count


def scan_pdf(pdf_path: str | Path, template: Template) -> Iterator[list[tuple[PageResult, np.ndarray]]]:
    # Straighten and read every page of a PDF, one page at a time.
    # Yields one list per page with (result, image) for each rubric on it,
    # where image is the straightened rubric, or the page as it was if
    # nothing on it could be straightened.
    pdf_path = Path(pdf_path)
    with pymupdf.open(pdf_path) as doc:
        _check_readable(doc)
        for index, page in enumerate(doc):
            image = rasterize_page(page, _render_dpi(page))
            yield scan_page(image, pdf_path, index + 1, template)


def scan_page(image: np.ndarray, source: Path, page_number: int, template: Template) -> list[tuple[PageResult, np.ndarray]]:
    try:
        alignments = align_all(image, template) # finds every rubric, straightens them.
    except Exception as error:  # if one doesn't read the rest aren't stopped
        return [(_unread(source, page_number, error), image)]

    results = []
    for number, alignment in enumerate(alignments, start=1):
        try:
            if not alignment.matched: # error
                raise AlignmentError(f"Found something that doesn't look like a rubric (match score {alignment.score:.2f}).")
            readings = read_page(alignment.image, template, DEFAULT_DPI)
        except Exception as error:  # one odd rubric shouldn't stop the rest of the page
            result = _unread(source, page_number, error)
        else:
            answers = {key: "" if reading.value is None else str(reading.value) for key, reading in readings.items()}
            notes = {key: reading.note for key, reading in readings.items() if reading.note}
            result = PageResult(source, page_number, answers, notes)
        result.rubric, result.rubrics_on_page = number, len(alignments)
        results.append((result, alignment.image))
    return results


def _unread(source: Path, page_number: int, error: Exception) -> PageResult: # the same error used before, but now it is a function because it will be reused if there are multiple messed up rubrics on a page.
    message = str(error) if isinstance(error, AlignmentError) else f"{type(error).__name__}: {error}"
    answers = {question.key: "" for question in QUESTIONS}
    # Every topic needs a score, so mark those boxes for checking until they're typed in.
    notes = {question.key: UNREAD_NOTE for question in QUESTIONS if question.name_box is None}
    return PageResult(source, page_number, answers, notes, error=message)


def check_answer(key: str, text: str) -> str:
    # What's wrong with a typed-in score, or "" if it's fine. Blank is fine.
    text = text.strip()
    if not text:
        return ""
    highest = QUESTIONS_BY_KEY[key].max_score
    if not text.isdigit() or int(text) > highest:
        return f"Enter a whole number from 0 to {highest}."
    return ""


def write_xlsx(pages: Iterable[PageResult], xlsx_path: str | Path) -> None:
    # One row per page under a header row naming every column. The File and
    # Page columns label each row, and stay on screen with the header while
    # scrolling. Scores are saved as numbers so Excel can add them up.
    book = Workbook()
    sheet = book.active
    sheet.title = "Grades"
    sheet.append(COLUMNS)
    for page in pages:
        scores = [_score_value(page.answers.get(question.key, "")) for question in QUESTIONS]
        sheet.append([page.source.name, page.page_number, page.rubric, *scores, page.comments.strip() or None]) # Rubric number is now in the excel
        # A comment like "= needs work" would otherwise be saved as a formula.
        sheet.cell(sheet.max_row, len(COLUMNS)).data_type = "s"

    for cell in sheet[1]:
        cell.font = Font(bold=True)
        cell.fill = HEADER_FILL
        cell.border = HEADER_BORDER
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for row in sheet.iter_rows(min_row=2):
        for cell in row[:LABEL_COLUMNS]:
            cell.font = Font(bold=True)
            cell.fill = LABEL_FILL
            cell.alignment = Alignment(horizontal="left", vertical="top")
        row[LABEL_COLUMNS - 1].border = LABEL_BORDER
        for cell in row[LABEL_COLUMNS:-1]:
            cell.alignment = Alignment(horizontal="center", vertical="top")
        row[-1].alignment = Alignment(vertical="top", wrap_text=True)

    file_width = max([len(COLUMNS[0])] + [len(str(cell.value)) for cell in sheet["A"][1:]])
    widths = [min(file_width + 2, 50), 8, 8] + [max(len(question.label) + 2, 8) for question in QUESTIONS] + [60] # widths for excel columns
    for index, width in enumerate(widths, 1):
        sheet.column_dimensions[get_column_letter(index)].width = width
    sheet.freeze_panes = sheet.cell(2, LABEL_COLUMNS + 1)
    sheet.auto_filter.ref = sheet.dimensions  # sort and filter buttons on the header
    book.save(xlsx_path)


def _score_value(text: str) -> int | str | None:
    text = text.strip()
    if text.isdigit():
        return int(text)  # "05" -> 5
    return text or None  # blank stays an empty cell


def _check_readable(doc: pymupdf.Document) -> None:
    if doc.needs_pass:
        raise ValueError("The PDF is password-protected.")


def _render_dpi(page: pymupdf.Page) -> int:
    # PyMuPDF only accepts a whole number of dots per inch.
    longest_side_inches = max(page.rect.width, page.rect.height) / 72
    return max(1, min(DEFAULT_DPI, int(MAX_RENDER_SIDE / longest_side_inches)))
