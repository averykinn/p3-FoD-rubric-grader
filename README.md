# p3-FoD-rubric-grader
Our project #3 for Software Development, creating a program to grade FoD student rubrics.

The app takes scanned FoD rubric PDFs, straightens every page, reads the filled-in
score bubbles and the handwritten Class Time, Team #, Round #, team member names
and comments, lets a TA check and fix everything on screen, and saves it all to an
Excel workbook. It runs on Windows, either from Python or as a single
`RubricGrader.exe` that doesn't need Python installed.

## Setup

You need Windows and Python 3.12 or newer (the tests on GitHub use 3.14).

```
py -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## Running the app

```
.venv\Scripts\python app.py
```

1. **Upload screen:** drag scanned rubric PDFs onto the orange panel, or click
   **Upload PDF(s)**. Every page is straightened and its bubbles are read. A page
   with more than one rubric on it (e.g. two rubrics scanned side by side) is split
   up, and each rubric is listed on its own ("page 2, rubric 1 of 2").
   **New Excel File** picks a name for a new workbook; **Add to Existing File** picks
   a workbook exported before, e.g. to add a rubric that was missed (either is
   remembered). Until you pick one, it saves to `Documents\rubric_grades.xlsx`.
2. **Review screen:** the pages are listed on the left. Click one to see its scores
   on the right, and type over any that are wrong.
   - **Yellow boxes** are ones the reader wasn't sure about. Hover over one to see
     why (nothing filled in, two bubbles filled in, a digit that could be another
     one, writing that isn't a number...). Press Enter to keep its value, or type
     the right one. Empty boxes stay yellow until they're filled in.
   - **Class Time, Team # and Round #** are read from the handwriting at the top of
     the rubric and shown under a close-up of that line. Team # and Round # must be
     1-10. An out-of-range number turns red and blocks the export. Class Time can be
     anything ("9", "10 AM", "Noon").
   - **Team member names and comments** are read from the handwriting too, but
     handwriting is hard to read, so treat them as a first guess and fix them from
     the paper.
   - If a page couldn't be lined up with the rubric, its topic boxes stay yellow
     until you type the scores in from the paper.
   - **+ Add PDF(s)** (top right) reads more PDFs without losing the pages already
     here. Their pages are added to the end of the list, and a PDF that's already
     on the screen is skipped.
   - **‹ Start over** (top left) clears the pages and goes back to the upload
     screen. It asks first if the scores haven't been exported yet.
   - Ctrl+PageDown / Ctrl+PageUp move to the next / previous page.
3. **Export to Excel** writes an `.xlsx` workbook with one row per rubric: file, page,
   rubric, class time, team #, round #, the four topic scores, each member's
   participation score, each member's name and the comments. The header row names
   every column, the File, Page, Rubric, Class Time, Team # and Round # columns label
   every row, and they stay on screen while scrolling. Scores are saved as numbers.
   The last row averages each topic score (not member participation); with a filter
   on, it averages only the rows shown.
   If the workbook already exists, the rubrics are **added to it** (or saved to a new
   file, if you pick that instead), so one workbook can collect every class. Other
   sheets, extra columns and formatting in it are kept. A rubric that's already in it
   (same PDF name, page and rubric #, e.g. exported, fixed, then exported again) can
   replace its old row or be added as a new one: the app asks.

The "Underachieved (score = 0-4)" column only has four bubbles, which are read as
1-4. A score of 0 has to be typed in on the review screen.

## Building RubricGrader.exe

To run the app on a computer without Python, build it into one Windows program.
`RubricGrader.spec` holds the build settings. It packs Python, OpenCV, Qt, the blank
rubric (`templates/FoD_rubric_blank.pdf`) and RapidOCR's handwriting model into one
file, and leaves out what the app doesn't use (pytest, tkinter...).

### Building it

1. Do the [Setup](#setup) steps above first, on a Windows computer. PyInstaller
   only builds for the system it runs on, so a Mac or Linux build won't run on
   Windows.
2. Optionally run the [tests](#tests) to make sure the code works before you
   package it.
3. Install PyInstaller (only needed once):

   ```
   .venv\Scripts\python -m pip install pyinstaller
   ```

4. Build:

   ```
   .venv\Scripts\python -m PyInstaller RubricGrader.spec --noconfirm
   ```

   This takes a few minutes. When it finishes, the program is at
   `dist\RubricGrader.exe` (about 150 MB). The `build\` folder holds PyInstaller's
   working files and can be deleted.
5. Double-click `dist\RubricGrader.exe` to check that it opens. The first launch
   takes a few seconds because it unpacks itself first. No console window shows
   behind it.

Rebuild it after any change to the code; the `.exe` doesn't update by itself.

### Sharing it

- `RubricGrader.exe` is the only file you need to share. Copy it anywhere (a USB
  drive, OneDrive, a GitHub release) and double-click it. Nothing needs to be
  installed.
- `build/` and `dist/` are in `.gitignore`, so the `.exe` is never committed. It's
  too big for a normal git commit anyway. To share a build through GitHub, attach it
  to a **Release** instead.
- The `.exe` isn't signed, so on a computer that downloaded it, Windows may show
  "Windows protected your PC". Click **More info**, then **Run anyway**. Some
  antivirus programs also flag programs made with PyInstaller. If that happens,
  allow the file or build it yourself on that computer.

### If the build goes wrong

- **`PermissionError` / "Access is denied" on `dist\RubricGrader.exe`:** the old
  `.exe` is still open. Close it (check Task Manager) and build again.
- **Strange errors after changing requirements or the spec:** do a clean build,
  which throws away PyInstaller's cache:

  ```
  .venv\Scripts\python -m PyInstaller RubricGrader.spec --noconfirm --clean
  ```

- **The `.exe` opens and closes straight away, or says a file is missing:** a file
  the app reads at runtime isn't bundled. Add it to `datas=` in `RubricGrader.spec`.
  To see the error, set `console=True` in the spec, rebuild, and run the `.exe` from
  a terminal.
- **`No module named PyInstaller`:** it was installed somewhere other than `.venv`.
  Run the install command above exactly as written.

## How it works

- `rasterizer.py` renders PDF pages to OpenCV images.
- `aligner.py` finds the border of each scoring table on a page (there can be
  several), uses its four corners to undo skew and perspective, and picks the right
  way up by comparing with the blank rubric in `templates/FoD_rubric_blank.pdf`.
  Anything that doesn't match the blank rubric well enough is reported instead of
  read.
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
  names. It still gets a lot of handwriting wrong, so names and comments are a
  first guess for the TA to check.
- `pipeline.py` ties those together for whole PDFs and writes or adds to the Excel
  file. It doesn't need a window, so it can be used and tested on its own.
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

Most tests use fake scans made from the blank rubric (see `tests/fakes.py`). The
handwriting tests use real writing cut from filled-in rubrics, in `tests/fixtures/`:

- `handwritten_headers.png`: the top line of four real rubrics, with the Class Time,
  Team # and Round # written in by hand.
- `handwritten_names.png` and `handwritten_names_3.png`: the team member name lines
  of real rubrics.
- `handwritten_names_pencil.png`: names written faintly in pencil.

Some tests also look for `real_photo.jpg`, `handwritten_headers_2.png` and
`handwritten_headers_3.png` in `tests/fixtures/`. Those aren't in the repo, so the
tests that need them are skipped.

### Tests on GitHub

`.github/workflows/tests.yml` runs the whole test suite on Windows every time
someone pushes to `main` or opens a pull request. The result shows as a green check
or red X next to the commit or PR. To run it by hand, open the **Actions** tab, pick
**Tests**, and click **Run workflow**.
