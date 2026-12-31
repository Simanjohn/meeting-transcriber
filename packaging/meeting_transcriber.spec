# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for Meeting Transcriber (Windows, onedir).

Build through ``packaging\\build.ps1`` (it generates the icon/version assets,
runs PyInstaller, then copies the bundled speech models next to the .exe and
compiles the Inno Setup installer).

Layout after build:
    dist\\MeetingTranscriber\\MeetingTranscriber.exe
    dist\\MeetingTranscriber\\_internal\\...        Python, Qt, faster-whisper ...
    dist\\MeetingTranscriber\\models\\base.en\\...  bundled accurate model
    dist\\MeetingTranscriber\\models\\tiny.en\\...  bundled fast live model
"""

import os
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

APP_ROOT = Path(SPECPATH).resolve().parent
GENERATED = APP_ROOT / "packaging" / "generated"
ICON_FILE = GENERATED / "MeetingTranscriber.ico"
VERSION_FILE = GENERATED / "version_info.txt"

if not ICON_FILE.is_file() or not VERSION_FILE.is_file():
    raise SystemExit(
        "Build assets are missing. Run: .venv\\Scripts\\python.exe packaging\\make_assets.py"
    )

datas = [
    # Checkbox/radio SVG icons used by the stylesheet.
    (str(APP_ROOT / "ui" / "assets"), "ui/assets"),
    # faster-whisper's built-in VAD model (assets/silero_vad_v6.onnx).
    *collect_data_files("faster_whisper"),
]

# CTranslate2 ships its native DLLs inside the package folder and loads them
# from there; PyInstaller has no built-in hook for it.
binaries = collect_dynamic_libs("ctranslate2")

hiddenimports = []

# Heavy modules this app never imports. PySide6 installs WebEngine, Pdf, Qml,
# Multimedia, etc.; keeping them out of the build saves hundreds of MB.
excludes = [
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtWebChannel",
    "PySide6.QtWebSockets",
    "PySide6.QtWebView",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.QtQuick",
    "PySide6.QtQuickWidgets",
    "PySide6.QtQuick3D",
    "PySide6.QtQml",
    "PySide6.QtQmlModels",
    "PySide6.QtQmlWorkerScript",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.Qt3DInput",
    "PySide6.Qt3DLogic",
    "PySide6.Qt3DAnimation",
    "PySide6.Qt3DExtras",
    "PySide6.QtCharts",
    "PySide6.QtDataVisualization",
    "PySide6.QtGraphs",
    "PySide6.QtBluetooth",
    "PySide6.QtNfc",
    "PySide6.QtPositioning",
    "PySide6.QtLocation",
    "PySide6.QtSensors",
    "PySide6.QtSerialPort",
    "PySide6.QtSerialBus",
    "PySide6.QtSql",
    "PySide6.QtTest",
    "PySide6.QtDesigner",
    "PySide6.QtHelp",
    "PySide6.QtUiTools",
    "PySide6.QtScxml",
    "PySide6.QtStateMachine",
    "PySide6.QtRemoteObjects",
    "PySide6.QtSpatialAudio",
    "PySide6.QtTextToSpeech",
    "PySide6.QtHttpServer",
    "PySide6.QtNetworkAuth",
    "PySide6.QtOpenGL",
    "PySide6.QtOpenGLWidgets",
    "PySide6.QtVulkan",
    "tkinter",
    "matplotlib",
    "scipy",
    "pandas",
    "PIL",
    "torch",
    "tensorflow",
    "jax",
    "onnx",
]

a = Analysis(
    [str(APP_ROOT / "main.py")],
    pathex=[str(APP_ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="MeetingTranscriber",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(ICON_FILE),
    version=str(VERSION_FILE),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="MeetingTranscriber",
    icon=str(ICON_FILE),
)
