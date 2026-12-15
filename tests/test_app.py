# Checks the app's screens without opening a real window: uploading PDFs,
# fixing scores on the review screen, and exporting to Excel.

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # no window on screen

import numpy as np  # noqa: E402
import openpyxl  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QEventLoop, QMimeData, QPointF, QSettings, Qt, QTimer, QUrl  # noqa: E402
from PySide6.QtGui import QDropEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent.parent))

import app as rubric_app  # noqa: E402
import fakes  # noqa: E402
from pipeline import PageResult, get_template, write_xlsx  # noqa: E402

GOOD = {"presentation": 8, "quality": 10, "delivery": 9, "qa": 10, "member_1": 4, "member_2": 3}


class Dialogs:
    # Stands in for every pop-up, recording what was shown and giving set answers.
    def __init__(self):
        self.shown = []
        self.yes = True  # answer to yes/no questions
        self.add_or_new = "add"  # answer when the Excel file already exists
        self.repeats = "replace"  # answer when rubrics on screen are already in it
        self.elsewhere = None  # the path picked in the "new file" chooser (None = cancel)
        self.existing = None  # the path picked in the "existing file" chooser (None = cancel)

    def choose_new_path(self, parent, start):
        self.shown.append(("choose", "Save to a new Excel file", ""))
        return self.elsewhere

    def choose_existing_path(self, parent, start):
        self.shown.append(("choose", "Choose the Excel file to add the rubrics to", ""))
        return self.existing

    def choose_pdfs(self, parent):
        raise AssertionError("A test opened the real file chooser.")

    def ask_yes_no(self, parent, title, text):
        self.shown.append(("ask", title, text))
        return self.yes

    def ask_add_or_new(self, parent, path):
        self.shown.append(("add or new", str(path), ""))
        return self.add_or_new

    def ask_repeats(self, parent, path, repeats):
        self.shown.append(("repeats", str(path), str(repeats)))
        return self.repeats

    def show_warning(self, parent, title, text):
        self.shown.append(("warning", title, text))

    def show_info(self, parent, title, text):
        self.shown.append(("info", title, text))

    def titles(self, kind):
        return [title for shown_kind, title, _ in self.shown if shown_kind == kind]


@pytest.fixture(scope="session")
def qapp():
    application = QApplication.instance() or QApplication([])
    application.setStyleSheet(rubric_app.STYLE)
    return application


@pytest.fixture(scope="session")
def template():
    return get_template()


@pytest.fixture
def dialogs(monkeypatch):
    fake = Dialogs()
    for name in ("ask_yes_no", "ask_add_or_new", "ask_repeats", "show_warning", "show_info", "choose_new_path", "choose_existing_path", "choose_pdfs"):
        monkeypatch.setattr(rubric_app, name, getattr(fake, name))
    return fake


@pytest.fixture
def window(qapp, dialogs, tmp_path):
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    settings.setValue("export_path", str(tmp_path / "out" / "grades.xlsx"))
    main_window = rubric_app.MainWindow(settings)
    main_window.resize(1300, 900)
    main_window.show()
    yield main_window
    main_window.unsaved = False
    main_window.close()


@pytest.fixture
def demo_pdf(tmp_path, template):
    # Page 1 reads cleanly, page 2 has two doubtful boxes, page 3 isn't a rubric.
    good = fakes.filled_page(template, GOOD)
    unsure = fakes.filled_page(template, {"presentation": 6, "quality": 7, "qa": 4, "member_1": 2})
    fakes.mark(unsure, "quality", 8, shade=90)  # a second, lighter answer: the reader picks 7
    fakes.mark(unsure, "delivery", 3, fakes.FAINT_PENCIL)
    blank = np.full_like(good, 255)
    return fakes.save_pdf([fakes.tilt(good, 3), unsure, blank], tmp_path / "demo.pdf")


def scan(window, paths):
    # Read the PDFs and wait until the review screen is ready. Wait inside
    # Qt's event loop like the real app does: polling with QTest.qWait keeps
    # hold of Python's lock and starves the scanning thread.
    if paths:
        window.start_scan(paths)
    loop = QEventLoop()
    poll = QTimer()
    poll.timeout.connect(lambda: window.thread is None and loop.quit())
    poll.start(10)
    QTimer.singleShot(60_000, loop.quit)  # give up after a minute
    loop.exec()
    poll.stop()
    assert window.thread is None, "Scanning didn't finish."


def type_into(box, text):
    box.setFocus()
    box.selectAll()
    QTest.keyClicks(box, text)


def read_sheet(path):
    # The exported rows as dicts keyed by the header row, without the averages under them.
    header, *rows = openpyxl.load_workbook(path).active.iter_rows(values_only=True)
    assert rows[-1][0] == "Average"
    return [dict(zip(header, row)) for row in rows[:-1]]


def test_upload_screen_to_review_screen(window, demo_pdf):
    assert window.stack.currentWidget() is window.upload
    assert "grades.xlsx" in window.upload.destination.text()

    scan(window, [demo_pdf])

    assert window.stack.currentWidget() is window.review
    assert [page.page_number for page in window.pages] == [1, 2, 3]
    assert window.review.page_list.current == 0
    panel = window.review.panel
    assert {key: box.text() for key, box in panel.boxes.items()} == {
        "presentation": "8", "quality": "10", "delivery": "9", "qa": "10",
        "member_1": "4", "member_2": "3", "member_3": "", "member_4": "", "member_5": "", "member_6": "",
    }
    assert not panel.hint.isVisible()


def test_doubtful_boxes_are_yellow_until_checked(window, demo_pdf):
    scan(window, [demo_pdf])
    window.review.page_list.select(1)
    panel = window.review.panel
    page = window.pages[1]
    card = window.review.page_list.cards[1]
    assert panel.boxes["quality"].property("state") == "check"
    assert panel.boxes["delivery"].property("state") == "check"
    assert "More than one bubble" in panel.boxes["quality"].toolTip()
    assert panel.hint.isVisible()
    assert card.status()[0] == "2 to check"

    assert panel.boxes["quality"].text() == "7"
    type_into(panel.boxes["quality"], "8")  # the reader picked 7; say the right answer is 8
    assert page.answers["quality"] == "8"
    assert panel.boxes["quality"].property("state") == ""
    assert card.status()[0] == "1 to check"

    panel.boxes["delivery"].setFocus()
    QTest.keyClick(panel.boxes["delivery"], Qt.Key.Key_Return)  # keep the 3
    assert page.answers["delivery"] == "3"
    assert page.notes == {}
    assert panel.boxes["delivery"].property("state") == ""
    assert card.status()[0] == ""
    assert not panel.hint.isVisible()


def test_edits_stay_with_their_page(window, demo_pdf):
    scan(window, [demo_pdf])
    panel = window.review.panel
    type_into(panel.boxes["member_3"], "5")
    panel.comments.setFocus()
    QTest.keyClicks(panel.comments, "Strong demo")
    window.review.page_list.select(1)
    assert panel.boxes["member_3"].text() == ""
    assert panel.comments.toPlainText() == ""
    window.review.page_list.select(0)
    assert panel.boxes["member_3"].text() == "5"
    assert panel.comments.toPlainText() == "Strong demo"
    assert window.pages[0].comments == "Strong demo"


def test_out_of_range_score_blocks_export(window, demo_pdf, dialogs):
    scan(window, [demo_pdf])
    window.review.page_list.select(1)
    box = window.review.panel.boxes["member_1"]
    type_into(box, "9")  # participation only goes up to 5
    assert box.property("state") == "invalid"
    window.review.page_list.select(0)

    window.export()
    assert dialogs.titles("warning") == ["Can't export yet"]
    assert window.review.page_list.current == 1  # it jumped to the problem
    assert not window.export_path().exists()


def test_export_writes_every_page(window, demo_pdf, dialogs):
    scan(window, [demo_pdf])
    panel = window.review.panel
    panel.comments.setFocus()
    QTest.keyClicks(panel.comments, "Good, clear talk")
    window.review.page_list.select(2)  # the page that couldn't be read
    assert panel.hint.isVisible()
    type_into(panel.boxes["presentation"], "4")

    window.export()

    # Page 2 still has two yellow boxes and page 3 three blank topic scores, so it asked first.
    assert dialogs.titles("ask") == ["Export anyway?"]
    assert "5 yellow boxes" in dialogs.shown[0][2]
    rows = read_sheet(window.export_path())
    assert [(row["File"], row["Page"]) for row in rows] == [("demo.pdf", 1), ("demo.pdf", 2), ("demo.pdf", 3)]
    assert rows[0]["Presentation"] == 8 and rows[0]["Member #2"] == 3 and rows[0]["Comments"] == "Good, clear talk"
    assert rows[1]["Quality"] == 7
    assert rows[2]["Presentation"] == 4 and rows[2]["Quality"] is None
    assert not window.unsaved
    assert dialogs.titles("info") == ["Exported"]


def test_export_can_be_cancelled(window, demo_pdf, dialogs):
    scan(window, [demo_pdf])
    dialogs.yes = False
    window.export()
    assert not window.export_path().exists()
    assert window.unsaved


def earlier_export(path):
    # A workbook exported on another day, with one rubric in it.
    path.parent.mkdir(parents=True, exist_ok=True)
    write_xlsx([PageResult(Path("monday.pdf"), 1, {"presentation": "5"})], path)


def test_export_adds_to_an_existing_file(window, demo_pdf, dialogs):
    path = window.export_path()
    earlier_export(path)
    scan(window, [demo_pdf])
    assert window.review.panel.destination.text().startswith("Adds to")

    dialogs.add_or_new = "cancel"
    window.export()
    assert len(read_sheet(path)) == 1 and window.unsaved

    dialogs.add_or_new = "add"
    window.export()
    assert dialogs.titles("add or new") == [str(path)] * 2
    assert [(row["File"], row["Page"]) for row in read_sheet(path)] == [("monday.pdf", 1), ("demo.pdf", 1), ("demo.pdf", 2), ("demo.pdf", 3)]
    assert dialogs.shown[-1][2].startswith("Added 3 rubrics to")
    assert not window.unsaved


def test_exporting_again_replaces_its_own_rows(window, demo_pdf, dialogs):
    scan(window, [demo_pdf])
    path = window.export_path()
    earlier_export(path)
    window.export()
    type_into(window.review.panel.boxes["presentation"], "3")  # a fix after exporting
    dialogs.shown.clear()

    window.export()
    assert dialogs.titles("add or new") == []  # already chosen for this file
    assert dialogs.titles("repeats") == [str(path)]
    rows = read_sheet(path)
    assert len(rows) == 4 and rows[1]["Presentation"] == 3
    assert dialogs.shown[-1][2].startswith("Replaced 3 rubrics in")

    dialogs.repeats = "add"
    window.export()
    assert len(read_sheet(path)) == 7


def test_export_can_save_to_a_new_file_instead(window, demo_pdf, dialogs, tmp_path):
    scan(window, [demo_pdf])
    path = window.export_path()
    earlier_export(path)
    dialogs.add_or_new = "new"
    window.export()  # ...and the file chooser is cancelled
    assert len(read_sheet(path)) == 1 and window.unsaved

    dialogs.elsewhere = tmp_path / "fresh.xlsx"
    window.export()
    assert len(read_sheet(dialogs.elsewhere)) == 3
    assert len(read_sheet(path)) == 1  # the old file is left alone
    assert window.export_path() == dialogs.elsewhere


def test_a_file_that_isnt_grades_isnt_added_to(window, demo_pdf, dialogs, tmp_path):
    scan(window, [demo_pdf])
    path = window.export_path()
    path.parent.mkdir(parents=True)
    path.write_text("old")
    window.export()  # asked to save to a new file instead, then cancelled
    assert dialogs.titles("ask") == ["Export anyway?", "Can't add to this file"]
    assert "couldn't be opened" in dialogs.shown[-2][2]
    assert path.read_text() == "old"


def test_failed_export_offers_somewhere_else(window, demo_pdf, dialogs, tmp_path):
    scan(window, [demo_pdf])
    window.export_path().mkdir(parents=True)  # a folder where the file should go, so saving fails
    window.export()  # ...and the file chooser is cancelled
    assert dialogs.titles("ask") == ["Export anyway?", "Export failed"]
    assert window.unsaved

    dialogs.shown.clear()
    dialogs.elsewhere = tmp_path / "usb" / "grades.xlsx"
    window.export()
    assert dialogs.titles("ask") == ["Export anyway?", "Export failed"]
    assert len(read_sheet(dialogs.elsewhere)) == 3
    assert window.export_path() == dialogs.elsewhere
    assert not window.unsaved


def test_unreadable_page_stays_marked_until_the_topics_are_typed(window, demo_pdf):
    scan(window, [demo_pdf])
    window.review.page_list.select(2)
    panel = window.review.panel
    card = window.review.page_list.cards[2]
    assert [panel.boxes[key].property("state") for key in ("presentation", "quality", "delivery", "qa")] == ["check"] * 4
    type_into(panel.boxes["member_1"], "4")
    assert card.status()[0] == "Couldn't read this page"
    assert panel.hint.isVisible()
    for key in ("presentation", "quality", "delivery", "qa"):
        type_into(panel.boxes[key], "6")
    assert card.status()[0] == ""
    assert not panel.hint.isVisible()


def test_ctrl_page_down_moves_between_pages(window, demo_pdf):
    scan(window, [demo_pdf])
    box = window.review.panel.boxes["member_2"]
    box.setFocus()
    QTest.keyClick(box, Qt.Key.Key_PageDown, Qt.KeyboardModifier.ControlModifier)
    assert window.review.page_list.current == 1
    assert QApplication.focusWidget() is window.review.panel.header_boxes["class_time"]
    QTest.keyClick(QApplication.focusWidget(), Qt.Key.Key_PageUp, Qt.KeyboardModifier.ControlModifier)
    assert window.review.page_list.current == 0


def test_choosing_a_new_file(window, dialogs, demo_pdf, tmp_path):
    chosen = tmp_path / "elsewhere" / "fod_scores.xlsx"
    earlier_export(chosen)  # the file chooser already asked about replacing it
    dialogs.elsewhere = chosen
    window.upload.new_file_button.click()
    assert window.export_path() == chosen
    assert window.settings.value("export_path") == str(chosen)
    assert window.upload.destination.text() == f"Exports to {Path('elsewhere', 'fod_scores.xlsx')}"
    assert window.upload.destination.toolTip() == str(chosen)

    scan(window, [demo_pdf])
    window.export()
    assert dialogs.titles("add or new") == []
    assert len(read_sheet(chosen)) == 3  # replaced


def test_choosing_an_existing_file(window, dialogs, demo_pdf, tmp_path):
    dialogs.existing = tmp_path / "budget.xlsx"
    dialogs.existing.write_text("not a workbook")
    window.upload.existing_file_button.click()
    assert dialogs.titles("warning") == ["Can't add to this file"]
    assert window.export_path() != dialogs.existing

    dialogs.existing = tmp_path / "fall" / "grades.xlsx"
    earlier_export(dialogs.existing)
    window.upload.existing_file_button.click()
    assert window.export_path() == dialogs.existing
    assert window.upload.destination.text() == f"Adds to {Path('fall', 'grades.xlsx')}"

    scan(window, [demo_pdf])
    window.export()
    assert dialogs.titles("add or new") == []  # picked to add to, so not asked again
    assert len(read_sheet(dialogs.existing)) == 4


def test_old_csv_destination_becomes_xlsx(window, tmp_path):
    window.settings.setValue("export_path", str(tmp_path / "grades.csv"))
    assert window.export_path() == tmp_path / "grades.xlsx"
    assert rubric_app.as_xlsx(tmp_path / "grades") == tmp_path / "grades.xlsx"
    assert rubric_app.as_xlsx(tmp_path / "fod.v2") == tmp_path / "fod.v2.xlsx"


def drop(window, paths, modifiers=Qt.KeyboardModifier.NoModifier):
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(path)) for path in paths])
    actions = Qt.DropAction.CopyAction | Qt.DropAction.MoveAction | Qt.DropAction.LinkAction
    event = QDropEvent(QPointF(20, 20), actions, mime, Qt.MouseButton.LeftButton, modifiers)
    window.upload.dropEvent(event)
    return event


def test_shift_drop_is_a_copy_not_a_move(window, demo_pdf):
    # Accepting a move would tell Windows Explorer to delete the original PDF.
    event = drop(window, [demo_pdf], Qt.KeyboardModifier.ShiftModifier)
    assert event.isAccepted()
    assert event.dropAction() == Qt.DropAction.CopyAction
    scan(window, [])


def test_dropping_files(window, demo_pdf, tmp_path):
    notes = tmp_path / "notes.txt"
    notes.write_text("not a rubric")
    drop(window, [notes])
    assert window.thread is None
    assert "Only PDF files" in window.upload.message.text()

    drop(window, [demo_pdf, notes])
    assert window.thread is not None  # started reading the PDF
    assert "Skipped 1 file" in window.upload.message.text()
    scan(window, [])  # wait for it to finish
    assert len(window.pages) == 3


def test_unreadable_files_are_reported(window, tmp_path, dialogs):
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"this is not a PDF")
    scan(window, [broken])
    assert dialogs.titles("warning") == ["Some files couldn't be read"]
    assert "broken.pdf" in dialogs.shown[0][2]
    assert window.stack.currentWidget() is window.upload
    assert "No pages could be read" in window.upload.message.text()


def test_start_over(window, demo_pdf, dialogs):
    scan(window, [demo_pdf])
    dialogs.yes = False
    window.review.panel.start_over_button.click()
    assert window.stack.currentWidget() is window.review  # said no

    dialogs.yes = True
    window.review.panel.start_over_button.click()
    assert window.stack.currentWidget() is window.upload
    assert window.pages == [] and window.review.page_list.cards == []
    assert not window.review.panel.isEnabled()


def test_closing_with_unexported_scores_asks_first(window, demo_pdf, dialogs):
    scan(window, [demo_pdf])
    dialogs.yes = False
    window.close()
    assert window.isVisible()
    assert dialogs.titles("ask") == ["Quit without exporting?"]


def test_header_is_typed_in_and_exported(window, demo_pdf, dialogs):
    scan(window, [demo_pdf])
    panel = window.review.panel
    # The straightened pages show their handwritten header line up close; the unreadable one doesn't.
    assert not panel.header_picture.isHidden() and panel.header_picture.pixmap() is not None
    window.review.page_list.select(2)
    assert panel.header_picture.isHidden()

    window.review.page_list.select(0)
    type_into(panel.header_boxes["class_time"], "10 AM")
    type_into(panel.header_boxes["team"], "4")
    type_into(panel.header_boxes["round"], "2")
    assert window.pages[0].header == {"class_time": "10 AM", "team": "4", "round": "2"}
    window.review.page_list.select(1)
    assert panel.header_boxes["team"].text() == ""
    window.review.page_list.select(0)
    assert panel.header_boxes["team"].text() == "4"

    window.export()
    assert "2 rubrics are missing the Class Time, Team # or Round #." in dialogs.shown[0][2]
    rows = read_sheet(window.export_path())
    assert (rows[0]["Class Time"], rows[0]["Team #"], rows[0]["Round #"]) == ("10 AM", 4, 2)
    assert rows[1]["Team #"] is None


def test_header_is_read_from_the_scan(window, template, tmp_path):
    page = fakes.filled_page(template, GOOD)
    for key, text in (("class_time", "1"), ("team", "10"), ("round", "9")):
        fakes.write_header(page, key, text)
    scan(window, [fakes.save_pdf([fakes.tilt(page, 2)], tmp_path / "header.pdf")])
    boxes = window.review.panel.header_boxes
    assert {key: box.text() for key, box in boxes.items()} == {"class_time": "1", "team": "10", "round": "9"}
    assert [box.property("state") for box in boxes.values()] == [""] * 3


def test_unsure_header_is_yellow_until_checked(window, demo_pdf, monkeypatch):
    import pipeline
    from header_reader import HeaderReading

    readings = {"class_time": HeaderReading("9"), "team": HeaderReading("4", "This looks most like a 4, but not clearly."), "round": HeaderReading("")}
    monkeypatch.setattr(pipeline, "read_header", lambda image, template, dpi: readings)
    scan(window, [demo_pdf])
    panel = window.review.panel
    page = window.pages[0]
    card = window.review.page_list.cards[0]
    team = panel.header_boxes["team"]
    assert team.text() == "4" and team.property("state") == "check"
    assert "most like a 4" in team.toolTip()
    assert panel.header_boxes["class_time"].property("state") == ""
    assert panel.header_boxes["round"].property("state") == "check"  # blank: fill it in
    assert card.status()[0] == "1 to check"
    assert panel.hint.isVisible()

    team.setFocus()
    QTest.keyClick(team, Qt.Key.Key_Return)  # keep the 4
    assert page.header["team"] == "4" and page.notes == {}
    assert team.property("state") == ""
    assert card.status()[0] == ""
    assert QApplication.focusWidget() is panel.header_boxes["round"]

    # Typing over an unsure value counts as checking it too.
    window.review.page_list.select(1)
    type_into(panel.header_boxes["team"], "7")
    assert window.pages[1].header["team"] == "7" and "team" not in window.pages[1].notes
    assert panel.header_boxes["team"].property("state") == ""


@pytest.mark.parametrize("key, text", [("team", "11"), ("team", "0"), ("round", "11")])
def test_team_and_round_numbers_are_limited(window, demo_pdf, dialogs, key, text):
    scan(window, [demo_pdf])
    window.review.page_list.select(1)
    box = window.review.panel.header_boxes[key]
    type_into(box, text)
    assert box.property("state") == "invalid"
    window.review.page_list.select(0)

    window.export()
    assert dialogs.titles("warning") == ["Can't export yet"]
    assert window.review.page_list.current == 1
    assert QApplication.focusWidget() is box
    assert not window.export_path().exists()


def test_team_box_only_takes_numbers(window, demo_pdf):
    scan(window, [demo_pdf])
    box = window.review.panel.header_boxes["team"]
    type_into(box, "a1b23")
    assert box.text() == "12"