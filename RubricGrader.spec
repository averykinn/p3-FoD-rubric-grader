# Builds RubricGrader.exe, a single file that runs the app without Python
# installed. Build it with:
#
#     .venv\Scripts\python -m pip install pyinstaller
#     .venv\Scripts\python -m PyInstaller RubricGrader.spec --noconfirm
#
# The program is written to dist\RubricGrader.exe.

a = Analysis(
    ["app.py"],
    pathex=[],
    binaries=[],
    # The blank rubric every scan is lined up against. aligner.py looks for it
    # next to itself, which inside the .exe is this folder.
    datas=[("templates/FoD_rubric_blank.pdf", "templates")],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    # Not used by the app; leaving them out keeps the .exe smaller.
    excludes=["pytest", "tkinter", "matplotlib", "IPython", "PySide6.QtNetwork", "PySide6.QtQml", "PySide6.QtQuick"],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="RubricGrader",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    runtime_tmpdir=None,
    console=False,  # a window app: no black console window behind it
)
