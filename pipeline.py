# Turn uploaded rubric PDFs into pages ready for review, and write the
# reviewed scores to an Excel workbook.
#
# This is everything the app does apart from drawing the screens, so it can
# be used and tested without a window:
#
#     template = get_template()
#     for page, image in scan_pdf("scans.pdf", template):
#         print(page.page_number, page.answers, page.notes)

import os
import tempfile
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import numpy as np
import pymupdf
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.worksheet import Worksheet

from aligner import AlignmentError, Template, align_all, load_template
from grader import QUESTIONS, read_page
from header_reader import HEADER_FIELDS, read_header
from rasterizer import DEFAULT_DPI, rasterize_page
from text_reader import MEMBER_KEYS, read_text

# Phone photos saved as PDF can have enormous pages (a 72 dpi photo of a
# sheet of paper is several feet across). Render those smaller: the aligner
# scales every page to the template's size anyway.
MAX_RENDER_SIDE = 3000  # pixels

# The handwritten Class Time, Team # and Round # blanks are read by
# header_reader.py; their labels and limits live there in HEADER_FIELDS.
HEADER_BY_KEY = {header.key: header for header in HEADER_FIELDS}


HEADER_AREA = (15, 30, 570, 72) # The "Class Time / Team # / Presentation Round #" line in PDF, (left, top, right, bottom)
COLUMNS = ["File", "Page #", "Rubric"] + [header.label for header in HEADER_FIELDS] + [question.label for question in QUESTIONS] + [f"{question.label} Name" for question in QUESTIONS if question.name_box is not None] + ["Comments"]
LABEL_COLUMNS = 3 + len(HEADER_FIELDS)  # File, Page, Rubric, Class Time, Team # and Round # name each row

QUESTIONS_BY_KEY = {question.key: question for question in QUESTIONS}
TOPICS = [question for question in QUESTIONS if question.name_box is None]  # the graded topics; team member participation isn't averaged

UNREAD_NOTE = "This page couldn't be read. Type the score from the paper."

SHEET_TITLE = "Grades"
AVERAGE_LABEL = "Average"  # in the File column of the row under the rubrics
KEY_COLUMNS = ("File", "Page #", "Rubric")  # a row already in a workbook is the same rubric if these match
REQUIRED_COLUMNS = ["File", "Page #"] + [topic.label for topic in TOPICS]  # what a workbook needs before rubrics can be added to it

HEADER_FILL = PatternFill("solid", fgColor="FFD9B3")
LABEL_FILL = PatternFill("solid", fgColor="F2F2F2")
HEADER_BORDER = Border(bottom=Side("medium"))
LABEL_BORDER = Border(right=Side("thin"))
AVERAGE_BORDER = Border(top=Side("medium"))


class GradesFileError(ValueError):
    # The chosen Excel file isn't one rubrics can be added to.
    pass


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
    header: dict[str, str] = field(default_factory=dict)  # Class Time, Team #, Round # as read or typed in, by HEADER_FIELDS key
    names: dict[str, str] = field(default_factory=dict)  # team member names as read or typed in, by question key ("member_1"...)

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
            result = PageResult(source, page_number, answers, notes, header=_read_header(alignment.image, template, notes))
            result.names, result.comments = _read_text(alignment.image, template)  # a first guess, for the TA to fix
        result.rubric, result.rubrics_on_page = number, len(alignments)
        results.append((result, alignment.image))
    return results


def _read_header(aligned: np.ndarray, template: Template, notes: dict[str, str]) -> dict[str, str]:
    # The handwritten Class Time, Team # and Round #. Anything the reader isn't
    # sure of gets a note, like an unsure score. A blank that was left empty
    # gets no note: the review screen asks for every empty blank anyway.
    try:
        readings = read_header(aligned, template, DEFAULT_DPI)
    except Exception:  # the scores were read fine, so the header is just typed in by hand
        return {}
    notes.update({key: reading.note for key, reading in readings.items() if reading.note})
    return {key: reading.text for key, reading in readings.items()}


def _read_text(aligned: np.ndarray, template: Template) -> tuple[dict[str, str], str]:
    # The handwritten names and comments, or nothing if reading them fails:
    # the scores were read fine, and the TA can type the rest in.
    try:
        return read_text(aligned, template.gray, DEFAULT_DPI)
    except Exception:
        return {}, ""


def header_strip(aligned: np.ndarray, dpi: int = DEFAULT_DPI) -> np.ndarray:
    # The handwritten "Class Time / Team # / Round #" line cut out of a
    # straightened rubric, so the review screen can show it up close.
    scale = dpi / 72
    left, top, right, bottom = (int(round(v * scale)) for v in HEADER_AREA)
    return aligned[top:bottom, left:right]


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
    if key in HEADER_BY_KEY:
        header = HEADER_BY_KEY[key]
        if header.highest is None: # Class time case, can be written any way ("9", "10 AM", "Noon")
            return ""
        if not text.isdigit() or not 1 <= int(text) <= header.highest: # Team # and Round # case, must be a whole number from 1 to the max of that range
            return f"Enter a whole number from 1 to {header.highest}."
        return ""
    highest = QUESTIONS_BY_KEY[key].max_score
    if not text.isdigit() or int(text) > highest:
        return f"Enter a whole number from 0 to {highest}."
    return ""


def missing_header(page: PageResult) -> list[str]:
    # Labels of the header blanks that haven't been typed in yet.
    return [header.label for header in HEADER_FIELDS if not page.header.get(header.key, "").strip()]


def write_xlsx(pages: Iterable[PageResult], xlsx_path: str | Path) -> None:
    # A new workbook (replacing any file already at xlsx_path): one row per
    # rubric under a header row naming every column, and each topic's average
    # underneath. The File to Round # columns label each row, and stay on
    # screen with the header while scrolling. Scores are saved as numbers so
    # Excel can add them up.
    book = Workbook()
    sheet = book.active
    sheet.title = SHEET_TITLE
    for index, label in enumerate(COLUMNS, 1):
        _style_header(sheet.cell(1, index, label))
    columns = {label: index for index, label in enumerate(COLUMNS, 1)}
    _merge(sheet, columns, [_row(page) for page in pages], replace_repeats=False)

    file_width = max([len(COLUMNS[0])] + [len(str(cell.value)) for cell in sheet["A"][1:]])
    widths = [min(file_width + 2, 50), 8, 8] + [max(len(header.label) + 2, 9) for header in HEADER_FIELDS] + [max(len(question.label) + 2, 8) for question in QUESTIONS] + [18] * len(MEMBER_KEYS) + [60] # widths for excel columns
    for index, width in enumerate(widths, 1):
        sheet.column_dimensions[get_column_letter(index)].width = width
    sheet.freeze_panes = sheet.cell(2, LABEL_COLUMNS + 1)
    _save(book, xlsx_path)


def add_to_xlsx(pages: Iterable[PageResult], xlsx_path: str | Path, replace_repeats: bool = True) -> tuple[int, int]:
    # Add rubrics to a workbook made earlier, keeping everything already in
    # it: other sheets, extra columns and formatting. A rubric that's already
    # in it (same File, Page and Rubric) replaces its old row if
    # replace_repeats, and is added as another row if not.
    # Returns (rubrics added, rubrics replaced).
    book, sheet, columns = _open_grades(xlsx_path)
    counts = _merge(sheet, columns, [_row(page) for page in pages], replace_repeats)
    _save(book, xlsx_path)
    return counts


def count_repeats(pages: Iterable[PageResult], xlsx_path: str | Path) -> int:
    # How many of the rubrics are already in the workbook (same File, Page and Rubric).
    _, sheet, columns = _open_grades(xlsx_path)
    return sum(number is not None for number in _match(sheet, columns, [_row(page) for page in pages]))


def check_grades_file(xlsx_path: str | Path) -> None:
    # Raises GradesFileError if rubrics can't be added to the workbook.
    _open_grades(xlsx_path)


def _open_grades(xlsx_path: str | Path) -> tuple[Workbook, Worksheet, dict[str, int]]:
    # The workbook, its grades sheet, and each column's number by its name.
    path = Path(xlsx_path)
    try:
        book = load_workbook(path)
    except OSError:
        raise  # missing, or not allowed to read it: the app explains those itself
    except Exception as error:  # not a workbook at all, or a damaged one
        raise GradesFileError(f"{path.name} couldn't be opened as an Excel workbook.") from error
    sheet = book[SHEET_TITLE] if SHEET_TITLE in book.sheetnames else book.active
    if not isinstance(sheet, Worksheet):  # a sheet that's only a chart
        raise GradesFileError(f"{path.name} doesn't have a sheet of grades in it.")
    columns = {}
    for cell in sheet[1]:
        if isinstance(cell.value, str):
            columns.setdefault(cell.value.strip(), cell.column)  # the first one wins if a name is repeated
    missing = [label for label in REQUIRED_COLUMNS if label not in columns]
    if missing:
        raise GradesFileError(f"{path.name} doesn't look like a rubric grades file. Its first row is missing: {', '.join(missing)}.")
    # Columns added to the app since the file was made go on the end.
    for label in COLUMNS:
        if label not in columns:
            columns[label] = sheet.max_column + 1
            _style_header(sheet.cell(1, columns[label], label))
    return book, sheet, columns


def _row(page: PageResult) -> dict[str, int | str | None]:
    # A rubric's values by column name.
    header = [_score_value(page.header.get(field.key, "")) for field in HEADER_FIELDS]
    scores = [_score_value(page.answers.get(question.key, "")) for question in QUESTIONS]
    names = [page.names.get(key, "").strip() or None for key in MEMBER_KEYS]
    return dict(zip(COLUMNS, [page.source.name, page.page_number, page.rubric, *header, *scores, *names, page.comments.strip() or None]))


def _merge(sheet: Worksheet, columns: dict[str, int], rows: list[dict], replace_repeats: bool) -> tuple[int, int]:
    # Put rows into the sheet, over the rows they repeat if replace_repeats
    # and otherwise under the last row, then put the average row back
    # underneath. Returns (rows added, rows replaced).
    _remove_averages(sheet, columns)
    targets = _match(sheet, columns, rows) if replace_repeats else [None] * len(rows)
    last = _last_row(sheet)
    for row, target in zip(rows, targets):
        new = target is None
        if new:
            last += 1
            target = last
        for label, value in row.items():
            cell = sheet.cell(target, columns[label])
            cell.value = value
            if isinstance(value, str):  # a comment like "= needs work" or a class time like "=9" stays text, not a formula
                cell.data_type = "s"
            if new:
                _style_cell(cell, label)
    _add_averages(sheet, columns, last)
    sheet.auto_filter.ref = f"A1:{get_column_letter(sheet.max_column)}{last}"  # sort and filter buttons on the header, leaving the averages out
    replaced = sum(target is not None for target in targets)
    return len(rows) - replaced, replaced


def _match(sheet: Worksheet, columns: dict[str, int], rows: list[dict]) -> list[int | None]:
    # For each row, the number of the sheet row holding the same rubric, or
    # None. A sheet row is only matched once, so a PDF that was scanned
    # twice keeps both of its rows.
    free = defaultdict(list)
    for number in range(2, _last_row(sheet) + 1):
        key = tuple(sheet.cell(number, columns[label]).value for label in KEY_COLUMNS)
        if key[0] not in (None, AVERAGE_LABEL):
            free[key].append(number)
    targets = []
    for row in rows:
        numbers = free.get(tuple(row[label] for label in KEY_COLUMNS))
        targets.append(numbers.pop(0) if numbers else None)
    return targets


def _last_row(sheet: Worksheet) -> int:
    # The last row with anything in it; 1 if there's only the header.
    for number in range(sheet.max_row, 1, -1):
        if any(cell.value is not None for cell in sheet[number]):
            return number
    return 1


def _remove_averages(sheet: Worksheet, columns: dict[str, int]) -> None:
    # The average row is written again under the last rubric after every change.
    for number in range(sheet.max_row, 1, -1):
        if sheet.cell(number, columns["File"]).value == AVERAGE_LABEL:
            sheet.delete_rows(number)


def _add_averages(sheet: Worksheet, columns: dict[str, int], last: int) -> None:
    # A row under the rubrics with each topic's average. SUBTOTAL leaves out
    # rows hidden by a filter, so filtering to one class or team shows its
    # averages. Blank scores aren't counted.
    if last < 2:
        return
    number = last + 1
    for column in range(1, sheet.max_column + 1):
        cell = sheet.cell(number, column)
        cell.font = Font(bold=True)
        cell.fill = HEADER_FILL
        cell.border = AVERAGE_BORDER
    sheet.cell(number, columns["File"]).value = AVERAGE_LABEL
    for topic in TOPICS:
        letter = get_column_letter(columns[topic.label])
        cell = sheet.cell(number, columns[topic.label])
        cell.value = f'=IFERROR(SUBTOTAL(101,{letter}2:{letter}{last}),"")'
        cell.number_format = "0.00"
        cell.alignment = Alignment(horizontal="center")


def _style_header(cell) -> None:
    cell.font = Font(bold=True)
    cell.fill = HEADER_FILL
    cell.border = HEADER_BORDER
    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)


def _style_cell(cell, label: str) -> None:
    # A new rubric row's cell, styled by its column.
    if label in COLUMNS[:LABEL_COLUMNS]:
        cell.font = Font(bold=True)
        cell.fill = LABEL_FILL
        cell.alignment = Alignment(horizontal="left", vertical="top")
        if label == COLUMNS[LABEL_COLUMNS - 1]:
            cell.border = LABEL_BORDER
    elif label == COLUMNS[-1]:  # Comments
        cell.alignment = Alignment(vertical="top", wrap_text=True)
    else:
        cell.alignment = Alignment(horizontal="center", vertical="top")


def _save(book: Workbook, xlsx_path: str | Path) -> None:
    # Save to a temporary file next to the real one, then swap it in, so a
    # failed save can't leave the grades half-written.
    path = Path(xlsx_path)
    handle, temporary = tempfile.mkstemp(prefix=f"{path.stem}-saving-", suffix=".xlsx", dir=path.parent)
    os.close(handle)
    try:
        book.save(temporary)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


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