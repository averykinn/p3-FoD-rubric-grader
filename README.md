# p3-FoD-rubric-grader
Our project #3 for Software Development, creating a program to grade FoD student rubrics.

## Setup

```
py -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## Running the app

```
.venv\Scripts\python app.py
```

1. **Upload screen:** drag scanned rubric PDFs onto the orange panel, or click
   **Upload PDF(s)**. Every page is straightened and its bubbles are read.
   **New Excel File** picks a name for a new workbook; **Add to Existing File** picks
   a workbook exported before, e.g. to add a rubric that was missed (either is remembered).
2. **Review screen:** the pages are listed on the left. Click one to see its scores
   on the right, and type over any that are wrong. Yellow boxes are ones the reader
   wasn't sure about (hover for why); press Enter to keep a yellow box's value.
   **Class Time, Team # and Round #** are read from the handwriting at the top of
   the rubric and shown under a close-up of that line. A box the reader wasn't sure
   about is yellow (hover for why: a digit that could be another one, writing that
   isn't a number, a number out of range...); press Enter to keep it or type the
   right value. Empty boxes stay yellow until they're filled in. Team # and Round #
   must be 1-10, and an out-of-range number turns red and blocks the export;
   Class Time can be anything ("9", "10 AM", "Noon").
   Ctrl+PageDown / Ctrl+PageUp move to the next / previous page. If a page couldn't
   be lined up with the rubric, its topic boxes stay yellow until you type the
   scores in from the paper.
3. **Export to Excel** writes an `.xlsx` workbook with one row per rubric: file, page,
   rubric, class time, team #, round #, the four topic scores, each member's
   participation score and the comments. The header row names every column, the
   File, Page, Rubric, Class Time, Team # and Round # columns label every row, and
   they stay on screen while scrolling. Scores are saved as numbers. The last row
   averages each topic score (not member participation); with a filter on, it
   averages only the rows shown.
   If the workbook already exists, the rubrics are **added to it** (or saved to a new
   file, if you pick that instead), so one workbook can collect every class. Other
   sheets, extra columns and formatting in it are kept. A rubric that's already in it
   (same PDF name, page and rubric #, e.g. exported, fixed, then exported again) can
   replace its old row or be added as a new one: the app asks.

### Building RubricGrader.exe

To run the app on a computer without Python, build a single Windows program:

```
.venv\Scripts\python -m pip install pyinstaller
.venv\Scripts\python -m PyInstaller RubricGrader.spec --noconfirm
```

It's written to `dist\RubricGrader.exe` (about 150 MB, with Python, OpenCV and Qt
inside). Copy that one file anywhere and double-click it; it takes a few seconds to
open because it unpacks itself first. Rebuild it after changing the code.

The "Underachieved (score = 0-4)" column only has four bubbles, which are read as
1-4. A score of 0 has to be typed in on the review screen.

## How it works

- `rasterizer.py` renders PDF pages to OpenCV images.
- `aligner.py` finds the border of the scoring table, uses its four corners to
  undo skew and perspective, and picks the right way up by comparing with the
  blank rubric in `templates/FoD_rubric_blank.pdf`.
- `grader.py` knows where every bubble is on the blank rubric, measures how dark
  each one is on the straightened page, and notes anything doubtful (nothing
  filled in, a faint mark, two bubbles filled in).
- `header_reader.py` reads the handwritten Class Time, Team # and Round #. Like
  `grader.py` it works on the straightened page: it takes away the printed form
  (using the blank rubric) to leave just the handwriting in each blank, splits that
  into characters, and hands each one to `digit_reader.py`.
- `digit_reader.py` recognises a handwritten digit from its shape, with no trained
  model: it measures the character's loops, stroke ends and strokes (with OpenCV),
  and checks them against a list of rules for each digit ("one loop, in the lower
  half, with one stroke going up from it" is a 6). A digit is only read as sure when
  it passes every rule for exactly one digit; otherwise the box gets a note.
  Writing that sits on the printed line or runs into the printed words is noted
  too, because part of it can't be told apart from the print.
- `text_reader.py` reads the handwritten team member names and comments. It cleans
  up each line with OpenCV first: it lines the blank rubric up with the scan around
  the line and wipes out the print (and any long straight printed line), joins up
  strokes that crossed it, and keeps only the marks that sit on this line, so faint
  pencil is found and the tail of a "y" from the line above isn't. The writing is
  then cut out and read by RapidOCR's small text recogniser, as letters only for
  names. Handwriting is hard for it (about one letter in five is wrong), so names
  and comments are a first guess for the TA to check.
- `pipeline.py` ties those together for whole PDFs and writes the Excel file.
- `app.py` is the window: the upload and review screens.

A point at `(x, y)` PDF points on the blank rubric is at `(x, y) * dpi / 72` pixels
in an aligned image (default `dpi` is 150).

### Straightening scans from the command line

```
.venv\Scripts\python aligner.py scans.pdf -o aligned --debug
```

Each page of `scans.pdf` is written to `aligned/` as a PNG that lines up with the
blank rubric. `--debug` also saves the original scan with the detected table corners
drawn on it.

## Tests

```
.venv\Scripts\python -m pytest tests
```

`tests/fixtures/real_photo.jpg` is a phone photo of a real filled-in rubric, and
`tests/fixtures/handwritten_headers.png`, `handwritten_headers_2.png` and
`handwritten_headers_3.png` are each the
top line of four real rubrics with the Class Time, Team # and Round # written in by
hand; the other tests use fake scans made from the blank
rubric (see `tests/fakes.py`).