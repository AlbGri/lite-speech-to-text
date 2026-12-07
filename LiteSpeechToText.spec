# -*- mode: python ; coding: utf-8 -*-
# PyInstaller spec per Lite Speech-to-Text
# Build: pyinstaller LiteSpeechToText.spec --noconfirm
# Nota: i modelli vanno nella cartella models/ accanto all'exe
# L'exe gira sul processore (Parakeet, Whisper Turbo per i file): fuori Vosk e le DLL CUDA (2 GB)

import os
from pathlib import Path

from PyInstaller.utils.hooks import collect_all

conda_env = os.environ.get("CONDA_PREFIX", "")

# DLL del conda env che PyInstaller potrebbe non trovare
binaries = []
if conda_env:
    dll_dir = Path(conda_env) / "Library" / "bin"
    for dll_name in ("ffi.dll", "liblzma.dll", "libbz2.dll", "libexpat.dll"):
        dll_path = dll_dir / dll_name
        if dll_path.exists():
            binaries.append((str(dll_path), "."))

# Modello VAD di faster-whisper, usato prima di Parakeet
import faster_whisper as _faster_whisper
datas = [(os.path.join(os.path.dirname(_faster_whisper.__file__), "assets",
                       "silero_vad_v6.onnx"), "faster_whisper/assets")]

# Caratteri del riquadro di avviso, con le licenze OFL che li accompagnano
datas += [("caratteri-app/*.ttf", "caratteri-app"), ("caratteri-app/OFL-*.txt", "caratteri-app")]

# onnxruntime (VAD) e sherpa_onnx (Parakeet, separazione delle voci): DLL native e dati
hiddenimports = []
for _package in ("onnxruntime", "sherpa_onnx"):
    _datas, _binaries, _hiddenimports = collect_all(_package)
    datas += _datas
    binaries += _binaries
    hiddenimports += _hiddenimports

a = Analysis(
    ["lite_speech_to_text.py"],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=[
        "pyaudio",
        "numpy",
        "pynput",
        "pynput.keyboard",
        "pynput.keyboard._win32",
        "pyperclip",
        "stt_core",
        "trascrivi_file",
        "av",
        "sherpa_onnx",
        "PyQt6",
        "PyQt6.QtCore",
        "PyQt6.QtGui",
        "PyQt6.QtWidgets",
        "faster_whisper",
        "ctranslate2",
    ] + hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "vosk",
        "nvidia",
        "matplotlib",
        "PIL",
        "pandas",
    ],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="LiteSpeechToText",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="LiteSpeechToText",
)
