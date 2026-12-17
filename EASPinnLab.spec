# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec untuk EAS SPS — PINN Signal Lab (PySide6 + QML)."""

from pathlib import Path
from PyInstaller.utils.hooks import collect_submodules
import PySide6

ROOT = Path(SPECPATH)

hiddenimports = [
    "PySide6.QtCore",
    "PySide6.QtGui",
    "PySide6.QtQml",
    "PySide6.QtQuick",
    "PySide6.QtQuickControls2",
    "PySide6.QtNetwork",
    "PySide6.QtOpenGL",
    "PySide6.QtSvg",
    "eas_physics",
    "eas_data",
]
hiddenimports += collect_submodules("src")

excludes = [
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtWebChannel",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.Qt3DInput",
    "PySide6.Qt3DLogic",
    "PySide6.Qt3DExtras",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtCharts",
    "PySide6.QtDataVisualization",
    "PySide6.QtGraphs",
    "PySide6.QtBluetooth",
    "PySide6.QtNfc",
    "PySide6.QtPositioning",
    "PySide6.QtSensors",
    "PySide6.QtSerialPort",
    "PySide6.QtSpatialAudio",
    "PySide6.QtSql",
    "PySide6.QtTest",
    "PySide6.QtVirtualKeyboard",
    "tkinter",
    "pytest",
]

pyside_dir = Path(PySide6.__file__).resolve().parent
qml_src = pyside_dir / "qml"
qml_datas = []
for sub in (
    "QtQml",
    "QtQuick",
    "Qt/labs/folderlistmodel",
    "Qt/labs/platform",
    "Qt/labs/settings",
):
    p = qml_src / sub
    if p.exists():
        qml_datas.append((str(p), f"PySide6/qml/{sub}"))

a = Analysis(
    [str(ROOT / "gui" / "app.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=[
        (str(ROOT / "qml"), "qml"),
        (str(ROOT / "results"), "results"),
        (str(ROOT / "data" / "cache"), "data/cache"),
        (str(ROOT / "data" / "processed" / "uci308_clean_5hz.npz"), "data/processed"),
        *qml_datas,
    ],
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="EASPinnLab",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="EASPinnLab",
)
