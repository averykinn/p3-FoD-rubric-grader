# Checks reading whole PDFs, checking typed-in scores, and writing the Excel file.

import sys
from pathlib import Path

import numpy as np
import openpyxl
import pymupdf
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

import fakes  # noqa: E402
from pipeline import (  # noqa: E402
    COLUMNS,
    HEADER_AREA,
    GradesFileError,
    PageResult,
    _render_dpi,
    add_to_xlsx,
    check_answer,
    check_grades_file,
    count_pages,
    count_repeats,
    get_template,
    header_strip,
    missing_header,
    scan_page,
    scan_pdf,
    write_xlsx,
)

ANSWERS = {"presentation": 8, "quality": 10, "delivery": 9, "qa": 10, "member_1": 4, "member_2": 3, "member_3": 5}
EXPECTED_TEXT = {
    "presentation": "8", "quality": "10", "delivery": "9", "qa": "10",
    "member_1": "4", "member_2": "3", "member_3": "5", "member_4": "", "member_5": "", "member_6": "",
}


@pytest.fixture(scope="module")
def template():
    return get_template()


def test_scan_pdf_reads_every_page(tmp_path, template):
    good = fakes.filled_page(template, ANSWERS)
    unsure = fakes.filled_page(template, {**ANSWERS, "delivery": 6})
    fakes.mark(unsure, "delivery", 7)
    not_a_rubric = np.full_like(good, 255)
    pdf = fakes.save_pdf([fakes.tilt(good, 2), unsure, not_a_rubric], tmp_path / "batch.pdf")
    assert count_pages(pdf) == 3

    results = [rubric for page in scan_pdf(pdf, template) for rubric in page]  # one list per page
    assert [page.page_number for page, _ in results] == [1, 2, 3]
    assert all(page.source == pdf for page, _ in results)

    first, image = results[0]
    assert first.answers == EXPECTED_TEXT
    assert first.notes == {} and first.error == ""
    assert image.shape[:2] == template.gray.shape  # the straightened page

    second, _ = results[1]
    assert set(second.notes) == {"delivery"}

    third, _ = results[2]
    assert third.error
    assert third.answers == {key: "" for key in EXPECTED_TEXT}
    # The topic scores still need typing in, so they start out marked for checking.
    assert set(third.notes) == {"presentation", "quality", "delivery", "qa"}


def test_one_bad_page_doesnt_stop_the_rest(tmp_path, template, monkeypatch):
    import pipeline

    real_align_all = pipeline.align_all
    calls = []

    def flaky_align_all(image, template):
        calls.append(1)
        if len(calls) == 2:
            raise np.linalg.LinAlgError("Singular matrix")
        return real_align_all(image, template)

    monkeypatch.setattr(pipeline, "align_all", flaky_align_all)
    page = fakes.filled_page(template, ANSWERS)
    pdf = fakes.save_pdf([page, page, page], tmp_path / "three.pdf")
    results = [result for page in scan_pdf(pdf, template) for result, _ in page]
    assert [bool(result.error) for result in results] == [False, True, False]
    assert "LinAlgError" in results[1].error
    assert results[2].answers == EXPECTED_TEXT


def test_scan_page_reads_the_header(template):
    page = fakes.filled_page(template, ANSWERS)
    for key, text in (("class_time", "11"), ("team", "6"), ("round", "3")):
        fakes.write_header(page, key, text)
    [(result, _)] = scan_page(fakes.tilt(page, -2), Path("a.pdf"), 1, template)
    assert result.header == {"class_time": "11", "team": "6", "round": "3"}
    assert result.answers == EXPECTED_TEXT
    assert result.notes == {}


def test_unsure_header_gets_a_note(template):
    page = fakes.filled_page(template, ANSWERS)
    fakes.write_header(page, "team", "12")
    [(result, _)] = scan_page(page, Path("a.pdf"), 1, template)
    assert result.header == {"class_time": "", "team": "12", "round": ""}
    assert set(result.notes) == {"team"}  # blank ones get no note: the review screen asks for them anyway


def test_huge_pages_are_rendered_smaller(tmp_path, template):
    # A phone photo saved as a PDF at 20 dpi makes a page about 8 feet across.
    pdf = fakes.save_pdf([fakes.filled_page(template, ANSWERS)], tmp_path / "photo.pdf", dpi=20)
    with pymupdf.open(pdf) as doc:
        assert _render_dpi(doc[0]) == 32
    [[(page, _)]] = list(scan_pdf(pdf, template))
    assert page.answers == EXPECTED_TEXT


def test_password_protected_pdf_is_refused(tmp_path):
    pdf = tmp_path / "locked.pdf"
    with pymupdf.open() as doc:
        doc.new_page()
        doc.save(pdf, encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="owner", user_pw="user")
    with pytest.raises(ValueError, match="password"):
        count_pages(pdf)


def test_broken_pdf_is_refused(tmp_path):
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"this is not a PDF")
    with pytest.raises(pymupdf.FileDataError):
        count_pages(broken)


@pytest.mark.parametrize(
    "key, text, ok",
    [
        ("quality", "", True),
        ("quality", "0", True),
        ("quality", "10", True),
        ("quality", " 7 ", True),
        ("quality", "11", False),
        ("quality", "-1", False),
        ("quality", "4.5", False),
        ("quality", "x", False),
        ("member_2", "5", True),
        ("member_2", "6", False),
        ("team", "", True),
        ("team", "1", True),
        ("team", "10", True),
        ("team", "0", False),
        ("team", "11", False),
        ("team", "x", False),
        ("round", "5", True),
        ("round", "10", True),
        ("round", "11", False),
        ("round", "0", False),
        ("class_time", "9", True),
        ("class_time", "10 AM", True),
        ("class_time", "Noon", True),
    ],
)
def test_check_answer(key, text, ok):
    assert (check_answer(key, text) == "") == ok


def test_write_xlsx(tmp_path):
    pages = [
        PageResult(
            Path("scans/monday.pdf"), 1, dict(EXPECTED_TEXT), comments='Great demo, "clear" slides\nsecond line',
            header={"class_time": "10 AM", "team": "4", "round": " 2 "},
        ),
        PageResult(Path("scans/tuesday.pdf"), 3, {"presentation": " 7 "}, error="Could not find the table.", rubric=2, rubrics_on_page=2),
    ]
    out = tmp_path / "grades.xlsx"
    write_xlsx(pages, out)

    sheet = openpyxl.load_workbook(out).active
    rows = list(sheet.iter_rows(values_only=True))
    assert list(rows[0]) == COLUMNS == [
        "File", "Page", "Rubric", "Class Time", "Team #", "Round #", "Presentation", "Quality", "Delivery", "QA",
        "Member #1", "Member #2", "Member #3", "Member #4", "Member #5", "Member #6",
        "Member #1 Name", "Member #2 Name", "Member #3 Name", "Member #4 Name", "Member #5 Name", "Member #6 Name",
        "Comments",
    ]
    assert rows[1] == ("monday.pdf", 1, 1, "10 AM", 4, 2, 8, 10, 9, 10, 4, 3, 5, None, None, None, *(None,) * 6, 'Great demo, "clear" slides\nsecond line')
    assert rows[2] == ("tuesday.pdf", 3, 2, None, None, None, 7) + (None,) * 16
    assert len(rows) == 4  # and the averages

    # The header row and the File, Page, Rubric, Class Time, Team # and Round # columns are bold and stay on screen.
    assert all(cell.font.bold for cell in sheet[1])
    assert all(sheet.cell(2, column).font.bold for column in range(1, 7)) and not sheet["G2"].font.bold
    assert sheet.freeze_panes == "G2"


def test_xlsx_averages_each_topic(tmp_path):
    pages = [PageResult(Path("a.pdf"), n, {"presentation": "8", "quality": str(n), "member_1": "5"}) for n in (1, 2, 3)]
    out = tmp_path / "grades.xlsx"
    write_xlsx(pages, out)
    sheet = openpyxl.load_workbook(out).active
    assert sheet["A5"].value == "Average"
    # Only the four topics; SUBTOTAL leaves out rows a filter hides.
    assert [sheet.cell(5, column).value for column in range(7, 12)] == [
        '=IFERROR(SUBTOTAL(101,G2:G4),"")', '=IFERROR(SUBTOTAL(101,H2:H4),"")',
        '=IFERROR(SUBTOTAL(101,I2:I4),"")', '=IFERROR(SUBTOTAL(101,J2:J4),"")', None,
    ]
    assert sheet.auto_filter.ref == "A1:W4"  # sorting leaves the averages at the bottom


def test_add_to_xlsx_keeps_whats_there(tmp_path):
    out = tmp_path / "grades.xlsx"
    write_xlsx([PageResult(Path("monday.pdf"), 1, {"presentation": "6"}), PageResult(Path("monday.pdf"), 2, {"presentation": "8"})], out)
    # Things done to the workbook in Excel since: a highlight, an extra column, another sheet.
    book = openpyxl.load_workbook(out)
    book.active["A2"].fill = openpyxl.styles.PatternFill("solid", fgColor="FFFF00")
    book.active["X1"], book.active["X2"] = "Regrade?", "yes"
    book.create_sheet("Notes")["A1"] = "keep me"
    book.save(out)

    forgotten = PageResult(Path("tuesday.pdf"), 1, {"presentation": "10"}, comments="=late")
    assert count_repeats([forgotten], out) == 0
    assert add_to_xlsx([forgotten], out) == (1, 0)

    book = openpyxl.load_workbook(out)
    sheet = book["Grades"]
    assert [(row[0], row[6]) for row in sheet.iter_rows(min_row=2, values_only=True)] == [
        ("monday.pdf", 6), ("monday.pdf", 8), ("tuesday.pdf", 10), ("Average", '=IFERROR(SUBTOTAL(101,G2:G4),"")'),
    ]
    assert sheet["A2"].fill.fgColor.rgb == "00FFFF00" and sheet["X2"].value == "yes"
    assert book["Notes"]["A1"].value == "keep me"
    assert sheet["W4"].value == "=late" and sheet["W4"].data_type == "s"
    assert sheet["A4"].font.bold and sheet.auto_filter.ref == "A1:X4"


def test_add_to_xlsx_replaces_repeats_when_asked(tmp_path):
    out = tmp_path / "grades.xlsx"
    first = [PageResult(Path("scan.pdf"), 1, {"presentation": "6"}, comments="old"), PageResult(Path("scan.pdf"), 2, {"presentation": "7"})]
    write_xlsx(first, out)
    fixed = [PageResult(Path("scan.pdf"), 1, {"presentation": "9"}), PageResult(Path("scan.pdf"), 3, {"presentation": "5"})]
    assert count_repeats(fixed, out) == 1

    assert add_to_xlsx(fixed, out, replace_repeats=True) == (1, 1)
    rows = list(openpyxl.load_workbook(out).active.iter_rows(min_row=2, values_only=True))
    assert [(row[1], row[6], row[-1]) for row in rows[:-1]] == [(1, 9, None), (2, 7, None), (3, 5, None)]  # the old comment is gone too
    assert rows[-1][0] == "Average" and len(rows) == 4  # one average row, at the bottom

    assert add_to_xlsx(fixed[:1], out, replace_repeats=False) == (1, 0)
    assert [row[1] for row in openpyxl.load_workbook(out).active.iter_rows(min_row=2, values_only=True)] == [1, 2, 3, 1, None]


def test_a_pdf_scanned_twice_keeps_both_rows(tmp_path):
    out = tmp_path / "grades.xlsx"
    twice = [PageResult(Path("scan.pdf"), 1, {"presentation": "6"}), PageResult(Path("scan.pdf"), 1, {"presentation": "7"})]
    write_xlsx(twice, out)
    assert count_repeats(twice, out) == 2
    assert add_to_xlsx(twice, out) == (0, 2)  # each replaces its own row
    assert [row[6] for row in openpyxl.load_workbook(out).active.iter_rows(min_row=2, max_row=3, values_only=True)] == [6, 7]


def test_only_grades_files_can_be_added_to(tmp_path):
    text = tmp_path / "notes.xlsx"
    text.write_text("not a workbook")
    with pytest.raises(GradesFileError, match="couldn't be opened"):
        check_grades_file(text)

    other = tmp_path / "budget.xlsx"
    book = openpyxl.Workbook()
    book.active.append(["File", "Page", "Cost"])
    book.save(other)
    with pytest.raises(GradesFileError, match="missing: Presentation, Quality, Delivery, QA"):
        add_to_xlsx([PageResult(Path("a.pdf"), 1, {})], other)
    assert openpyxl.load_workbook(other).active.max_row == 1  # untouched


def test_older_grades_file_gets_the_new_columns(tmp_path):
    # Made before the Rubric, Class Time... columns existed.
    old = tmp_path / "old.xlsx"
    book = openpyxl.Workbook()
    book.active.append(["File", "Page", "Presentation", "Quality", "Delivery", "QA"])
    book.active.append(["a.pdf", 1, 7, 8, 9, 10])
    book.save(old)
    add_to_xlsx([PageResult(Path("b.pdf"), 1, {"presentation": "5"}, header={"team": "3"})], old)
    sheet = openpyxl.load_workbook(old).active
    header = [cell.value for cell in sheet[1]]
    assert header[:6] == ["File", "Page", "Presentation", "Quality", "Delivery", "QA"] and set(COLUMNS) <= set(header)
    assert sheet.cell(3, 1).value == "b.pdf" and sheet.cell(3, 3).value == 5 and sheet.cell(3, header.index("Team #") + 1).value == 3
    assert sheet.cell(4, 3).value == '=IFERROR(SUBTOTAL(101,C2:C3),"")'


def test_class_time_cant_turn_into_a_formula(tmp_path):
    page = PageResult(Path("a.pdf"), 1, {}, header={"class_time": "=9", "team": "3", "round": "1"})
    out = tmp_path / "grades.xlsx"
    write_xlsx([page], out)
    sheet = openpyxl.load_workbook(out).active
    assert sheet["D2"].value == "=9" and sheet["D2"].data_type == "s"
    assert sheet["E2"].value == 3 and sheet["F2"].value == 1


def test_missing_header():
    page = PageResult(Path("a.pdf"), 1, {}, header={"class_time": "9", "team": " "})
    assert missing_header(page) == ["Team #", "Round #"]
    page.header.update(team="2", round="5")
    assert missing_header(page) == []


def test_header_strip_is_the_top_line(template):
    strip = header_strip(fakes.blank_page(template))
    scale = 150 / 72
    left, top, right, bottom = (round(v * scale) for v in HEADER_AREA)
    assert strip.shape[:2] == (bottom - top, right - left)
    assert strip.mean() < 250  # the printed "Class Time: ... Team # ..." text is in it


def test_xlsx_comments_cant_turn_into_formulas_and_scores_are_tidied(tmp_path):
    comments = ["- needs more eye contact", "+ great energy", "=1+1", "@Glenn good", "fine"]
    pages = [PageResult(Path("a.pdf"), n, {"quality": "05"}, comments=text) for n, text in enumerate(comments, 1)]
    out = tmp_path / "grades.xlsx"
    write_xlsx(pages, out)
    sheet = openpyxl.load_workbook(out).active
    assert [cell.value for cell in sheet["W"][1:-1]] == comments  # [-1] is the averages
    assert {cell.data_type for cell in sheet["W"][1:-1]} == {"s"}  # text, not formulas
    assert {cell.value for cell in sheet["H"][1:-1]} == {5}