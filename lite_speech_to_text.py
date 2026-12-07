#!/usr/bin/env python3
"""Lite Speech-to-Text: interfaccia system tray con PyQt6."""

import json
import logging
import multiprocessing
import os
import signal
import sys
import threading
from pathlib import Path

import ctypes.wintypes
import winreg

from PyQt6.QtCore import QAbstractNativeEventFilter, QRectF, Qt, pyqtSignal, QObject, QTimer
from PyQt6.QtGui import (
    QAction, QColor, QFont, QFontDatabase, QIcon, QPainter, QPen, QPixmap,
)
from PyQt6.QtWidgets import (
    QApplication, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout,
    QGroupBox, QHBoxLayout, QLabel, QMessageBox, QPushButton, QRadioButton, QSystemTrayIcon,
    QMenu, QVBoxLayout, QProgressDialog, QSpinBox, QWidget,
)
from pynput import keyboard

from stt_core import (
    EXE, SUPPORTED_LANGUAGES, ENGINE_INFO, MIC_TEST_THRESHOLD,
    STTEngine, get_microphones, test_microphone, get_available_engines,
)
from trascrivi_file import (
    EMBEDDING_MODEL, FILE_ENGINES, SEGMENTATION_MODEL, TranscriptionCancelled,
    diarization_available, format_transcript, transcribe_file,
)

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)

CONFIG_FILE = "config.json"

# Stile comune versione 2026-12-05.1
STYLE = {
    "light": {"bg": "#e7e9ef", "ink": "#26242b", "muted": "#625f69", "accent": "#f6eb61"},
    "dark": {"bg": "#19171c", "ink": "#e7e7ee", "muted": "#a6a5af", "accent": "#f6eb61"},
}

# Colori propri dell'app: pronto e registra
READY_COLOR = "#4CAF50"
RECORDING_COLOR = "#F44336"

# Nell'exe i file inclusi stanno in sys._MEIPASS (_internal), non accanto all'exe
FONT_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent)) / "caratteri-app"
FONT_FILES = ("alegreya_700.ttf", "atkinson_next_400.ttf")

PERSONALIZE_KEY = r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize"
WM_SETTINGCHANGE = 0x001A


def get_base_dir() -> Path:
    """Directory base del progetto (o dell'exe se frozen)."""
    if EXE:
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def load_config() -> dict | None:
    """Carica configurazione da config.json."""
    config_path = get_base_dir() / CONFIG_FILE
    if not config_path.exists():
        return None
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def save_config(config: dict) -> None:
    """Salva configurazione in config.json."""
    config_path = get_base_dir() / CONFIG_FILE
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)


def load_fonts() -> None:
    """Registra i caratteri dello stile comune, usati solo nel riquadro di avviso."""
    for name in FONT_FILES:
        if QFontDatabase.addApplicationFont(str(FONT_DIR / name)) == -1:
            log.warning("Carattere non caricato: %s", FONT_DIR / name)


def app_palette() -> dict:
    """Colori dello stile per la modalità delle app, quella che Qt legge."""
    dark = QApplication.styleHints().colorScheme() == Qt.ColorScheme.Dark
    return STYLE["dark" if dark else "light"]


def taskbar_is_light() -> bool:
    """Modalità della barra delle applicazioni, che può differire da quella delle app."""
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, PERSONALIZE_KEY) as key:
            return winreg.QueryValueEx(key, "SystemUsesLightTheme")[0] == 1
    except OSError:
        return False


def create_icon(color: str, border: str | None = None) -> QIcon:
    """Crea icona circolare colorata per il system tray.

    Una misura per ogni scala dello schermo, perché il bordo resti di 1 px.
    """
    icon = QIcon()
    for size in (16, 20, 24, 32, 48, 64):
        pixmap = QPixmap(size, size)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(QColor(color))
        painter.setPen(QPen(QColor(border), 1) if border else Qt.PenStyle.NoPen)
        margin = size / 16
        painter.drawEllipse(QRectF(margin, margin, size - 2 * margin, size - 2 * margin)
                            .adjusted(0.5, 0.5, -0.5, -0.5))
        painter.end()
        icon.addPixmap(pixmap)
    return icon


def create_icons() -> dict[str, QIcon]:
    """Icone degli stati secondo la modalità della barra delle applicazioni."""
    palette = STYLE["light" if taskbar_is_light() else "dark"]
    return {
        "ready": create_icon(READY_COLOR),
        "recording": create_icon(RECORDING_COLOR),
        "processing": create_icon(palette["accent"],
                                  palette["ink"] if taskbar_is_light() else None),
        "loading": create_icon(palette["muted"]),
    }


class ThemeChangeFilter(QAbstractNativeEventFilter):
    """Avvisa quando Windows cambia modalità chiara o scura (anche solo della barra)."""

    def __init__(self, callback) -> None:
        super().__init__()
        self.callback = callback

    def nativeEventFilter(self, event_type, message):
        if event_type == b"windows_generic_MSG":
            msg = ctypes.wintypes.MSG.from_address(int(message))
            if (msg.message == WM_SETTINGCHANGE and msg.lParam
                    and ctypes.wstring_at(msg.lParam) == "ImmersiveColorSet"):
                QTimer.singleShot(0, self.callback)
        return False, 0


class Toast(QWidget):
    """Avviso in basso a destra, al posto delle notifiche di Windows che si possono spegnere.

    Non prende il focus: la dettatura incolla nella finestra attiva.
    Fondo disegnato a mano: un foglio Qt non arrotonda gli angoli di una finestra senza cornice.
    """

    def __init__(self) -> None:
        super().__init__(None, Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint
                         | Qt.WindowType.WindowStaysOnTopHint
                         | Qt.WindowType.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setFixedWidth(360)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        title_font = QFont("Alegreya")
        title_font.setPixelSize(17)
        title_font.setWeight(QFont.Weight.Bold)
        text_font = QFont("Atkinson Hyperlegible Next")
        text_font.setPixelSize(16)
        self.title = QLabel(font=title_font)
        self.text = QLabel(wordWrap=True, font=text_font)
        layout.addWidget(self.title)
        layout.addWidget(self.text)
        self.timer = QTimer(self, singleShot=True, timeout=self.hide)
        QApplication.styleHints().colorSchemeChanged.connect(self._apply_theme)
        self._apply_theme()
        # Finestra creata subito: WM_SETTINGCHANGE (cambio di modalità) arriva solo a quelle esistenti
        self.winId()

    def _apply_theme(self) -> None:
        self.colors = app_palette()
        self.setStyleSheet(f"QLabel {{ color: {self.colors['bg']}; background: transparent; }}")
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(self.colors["ink"]))
        painter.drawRoundedRect(QRectF(self.rect()), 6, 6)
        painter.end()

    def show_message(self, title: str, text: str, milliseconds: int) -> None:
        """Mostra l'avviso; uno nuovo sostituisce il precedente."""
        self.title.setText(title)
        self.text.setText(text)
        self.text.setVisible(bool(text))
        self.adjustSize()
        area = QApplication.primaryScreen().availableGeometry()
        self.move(area.right() - self.width() - 16, area.bottom() - self.height() - 16)
        self.show()
        self.timer.start(milliseconds)

    def mousePressEvent(self, event) -> None:
        self.hide()


# --- Thread-safe bridge per segnali dal worker thread alla UI ---

class SignalBridge(QObject):
    """Ponte segnali tra thread di lavoro STTEngine e thread Qt principale."""
    status_changed = pyqtSignal(str)
    result_ready = pyqtSignal(str, float)
    error_occurred = pyqtSignal(str)


class ModelLoaderSignals(QObject):
    """Segnali thread-safe per il caricamento modello.

    Usa threading.Thread invece di QThread per evitare problemi
    di inizializzazione CUDA/CTranslate2 dal contesto QThread.
    """
    finished = pyqtSignal()
    error = pyqtSignal(str)
    progress = pyqtSignal(str)


class FileJobSignals(QObject):
    """Segnali thread-safe per la trascrizione di un file."""
    progress = pyqtSignal(str, int)
    finished = pyqtSignal(str)
    error = pyqtSignal(str)
    cancelled = pyqtSignal()


# --- Finestra Trascrivi file ---

class FileOptionsDialog(QDialog):
    """Scelta di motore e lingua per la trascrizione di un file."""

    def __init__(self, file_name: str, allow_internet: bool) -> None:
        super().__init__()
        self.setWindowTitle("Lite Speech-to-Text - Trascrivi file")
        self.setMinimumWidth(420)
        layout = QFormLayout(self)

        self.engine_combo = QComboBox()
        available = get_available_engines(allow_internet)
        for engine_type in FILE_ENGINES:
            if available[engine_type]:
                info = ENGINE_INFO[engine_type]
                self.engine_combo.addItem(f"{info['name']} - {info['desc']}", engine_type)
        self.lang_combo = QComboBox()
        self.lang_combo.addItem("Riconoscimento automatico", None)
        for code, name in SUPPORTED_LANGUAGES.items():
            self.lang_combo.addItem(f"{name} ({code})", code)
        self.engine_combo.currentIndexChanged.connect(self._update_language)
        self.speakers_spin = QSpinBox()
        self.speakers_spin.setRange(1, 9)
        self.speakers_spin.setSpecialValueText("Non separare le voci")
        if not diarization_available():
            self.speakers_spin.setEnabled(False)
            self.speakers_spin.setToolTip(
                f"Servono in models/ {SEGMENTATION_MODEL} e {EMBEDDING_MODEL}")

        layout.addRow("File:", QLabel(file_name))
        layout.addRow("Engine:", self.engine_combo)
        layout.addRow("Lingua:", self.lang_combo)
        layout.addRow("Persone che parlano:", self.speakers_spin)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)
        self._update_language()

    def _update_language(self) -> None:
        # Parakeet riconosce la lingua da solo e non accetta una scelta
        self.lang_combo.setEnabled(self.engine_combo.currentData() != "parakeet")


# --- Finestra Impostazioni ---

class SettingsDialog(QDialog):
    """Dialog per configurazione microfono, lingua, engine."""

    def __init__(self, parent=None, config: dict | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Lite Speech-to-Text - Impostazioni")
        self.setMinimumWidth(420)
        self.result_config: dict | None = None

        layout = QVBoxLayout(self)

        # Connessione
        conn_group = QGroupBox("Connessione")
        conn_layout = QHBoxLayout()
        self.offline_radio = QRadioButton("OFFLINE (raccomandato)")
        self.online_radio = QRadioButton("ONLINE (modelli mancanti)")
        self.offline_radio.setChecked(True)
        conn_layout.addWidget(self.offline_radio)
        conn_layout.addWidget(self.online_radio)
        conn_group.setLayout(conn_layout)
        layout.addWidget(conn_group)

        # Microfono
        mic_group = QGroupBox("Microfono")
        mic_layout = QHBoxLayout()
        self.mic_combo = QComboBox()
        self.mic_test_btn = QPushButton("Testa")
        self.mic_test_btn.clicked.connect(self._test_microphone)
        mic_layout.addWidget(self.mic_combo, 1)
        mic_layout.addWidget(self.mic_test_btn)
        mic_group.setLayout(mic_layout)
        layout.addWidget(mic_group)

        # Lingua
        lang_group = QGroupBox("Lingua")
        lang_layout = QHBoxLayout()
        self.lang_combo = QComboBox()
        for code, name in SUPPORTED_LANGUAGES.items():
            self.lang_combo.addItem(f"{name} ({code})", code)
        lang_layout.addWidget(self.lang_combo)
        lang_group.setLayout(lang_layout)
        layout.addWidget(lang_group)

        # Engine
        engine_group = QGroupBox("Engine")
        engine_layout = QHBoxLayout()
        self.engine_combo = QComboBox()
        engine_layout.addWidget(self.engine_combo)
        engine_group.setLayout(engine_layout)
        layout.addWidget(engine_group)

        # Bottoni
        btn_layout = QHBoxLayout()
        save_btn = QPushButton("Salva")
        cancel_btn = QPushButton("Annulla")
        save_btn.clicked.connect(self._save)
        cancel_btn.clicked.connect(self.reject)
        btn_layout.addStretch()
        btn_layout.addWidget(save_btn)
        btn_layout.addWidget(cancel_btn)
        layout.addLayout(btn_layout)

        # Nell'exe non si scarica niente e si detta solo con Parakeet, che riconosce la lingua
        for group in (conn_group, lang_group):
            group.setVisible(not EXE)

        # Popola
        self._load_microphones()
        if not self._devices:
            self.mic_combo.hide()
            self.mic_test_btn.hide()
            no_mic = QLabel(
                "Nessun microfono: la dettatura resta spenta, "
                "i file si trascrivono dal menu dell'icona.")
            no_mic.setWordWrap(True)
            mic_layout.addWidget(no_mic)
        self.offline_radio.toggled.connect(self._update_engines)
        self._update_engines()

        if config:
            self._apply_config(config)

    def _load_microphones(self) -> None:
        self.mic_combo.clear()
        self._devices = get_microphones()
        for idx, name in self._devices:
            self.mic_combo.addItem(name, idx)

    def _update_engines(self) -> None:
        allow_internet = self.online_radio.isChecked()
        available = get_available_engines(allow_internet)
        current = self.engine_combo.currentData()
        self.engine_combo.clear()
        for engine_type, is_available in available.items():
            # Nell'exe Turbo gira sul processore: circa 30 s per frase, solo per i file
            if is_available and not (EXE and engine_type == "whisper_turbo"):
                info = ENGINE_INFO[engine_type]
                self.engine_combo.addItem(
                    f"{info['name']} - {info['desc']}", engine_type)
        if current:
            idx = self.engine_combo.findData(current)
            if idx >= 0:
                self.engine_combo.setCurrentIndex(idx)

    def _test_microphone(self) -> None:
        device_index = self.mic_combo.currentData()
        if device_index is None:
            return
        self.mic_test_btn.setEnabled(False)
        self.mic_test_btn.setText("Parla adesso...")
        QApplication.processEvents()
        try:
            level = test_microphone(device_index)
            if level < MIC_TEST_THRESHOLD:
                QMessageBox.warning(
                    self, "Test microfono",
                    f"Segnale molto basso ({level:.4f}).\n"
                    "Verifica che il microfono sia attivo.")
            else:
                QMessageBox.information(
                    self, "Test microfono",
                    f"Microfono OK (livello: {level:.4f})")
        except OSError as e:
            QMessageBox.critical(
                self, "Errore", f"Errore apertura microfono: {e}")
        finally:
            self.mic_test_btn.setEnabled(True)
            self.mic_test_btn.setText("Testa")

    def _apply_config(self, config: dict) -> None:
        if config.get("allow_internet"):
            self.online_radio.setChecked(True)
        idx = self.mic_combo.findText(config.get("device_name") or "")
        if idx < 0:
            idx = self.mic_combo.findData(config.get("device_index"))
        if idx >= 0:
            self.mic_combo.setCurrentIndex(idx)
        idx = self.lang_combo.findData(config.get("lang_code"))
        if idx >= 0:
            self.lang_combo.setCurrentIndex(idx)
        self._update_engines()
        idx = self.engine_combo.findData(config.get("engine_type"))
        if idx >= 0:
            self.engine_combo.setCurrentIndex(idx)

    def _save(self) -> None:
        if self.engine_combo.currentData() is None:
            QMessageBox.warning(
                self, "Errore",
                "Nessun engine disponibile.\n"
                "Prova la modalità ONLINE per scaricare i modelli.")
            return
        self.result_config = {
            "allow_internet": self.online_radio.isChecked(),
            "device_name": self.mic_combo.currentText(),
            "lang_code": self.lang_combo.currentData(),
            "engine_type": self.engine_combo.currentData(),
        }
        self.accept()


# --- Applicazione System Tray ---

class TrayApp(QObject):
    """Applicazione system tray principale."""

    def __init__(self) -> None:
        super().__init__()
        self.engine: STTEngine | None = None
        self.listener: keyboard.Listener | None = None
        self._loader: threading.Thread | None = None
        self._file_job_running = False
        self._status = ("loading", "Avvio...")

        # Bridge segnali thread-safe
        self._bridge = SignalBridge()
        self._bridge.status_changed.connect(self._on_status)
        self._bridge.result_ready.connect(self._on_result)
        self._bridge.error_occurred.connect(self._on_error)

        self.icons = create_icons()
        self._theme_filter = ThemeChangeFilter(self._update_icons)
        QApplication.instance().installNativeEventFilter(self._theme_filter)

        # System tray
        self.tray = QSystemTrayIcon(self.icons["loading"])
        self.tray.setToolTip("Lite Speech-to-Text")

        self._menu = QMenu()
        self.status_action = QAction("Stato: Avvio...", self._menu)
        self.status_action.setEnabled(False)
        self._menu.addAction(self.status_action)
        self._menu.addSeparator()
        self.pause_action = QAction("Sospendi dettatura", self._menu, checkable=True)
        self.pause_action.setChecked(True)
        self.pause_action.toggled.connect(lambda: self._set_status(*self._status))
        self._menu.addAction(self.pause_action)
        self.enter_action = QAction("Invio automatico", self._menu, checkable=True)
        self.enter_action.setChecked((load_config() or {}).get("auto_enter", True))
        self.enter_action.toggled.connect(self._toggle_auto_enter)
        self._menu.addAction(self.enter_action)
        self._menu.addSeparator()
        self.file_action = QAction("Trascrivi file...", self._menu)
        self.file_action.triggered.connect(self._transcribe_file)
        self._menu.addAction(self.file_action)
        settings_action = QAction("Impostazioni...", self._menu)
        settings_action.triggered.connect(self._show_settings)
        self._menu.addAction(settings_action)
        self._menu.addSeparator()
        quit_action = QAction("Esci", self._menu)
        quit_action.triggered.connect(self._quit)
        self._menu.addAction(quit_action)
        self.tray.setContextMenu(self._menu)
        self.tray.show()
        self.toast = Toast()

        # Avvio
        config = load_config()
        # Un motore tolto in una versione nuova (Whisper Small) va riscelto
        if config and config.get("engine_type") in ENGINE_INFO:
            self._start_engine(config)
        else:
            self._show_settings(first_run=True)

    def _show_settings(self, first_run: bool = False) -> None:
        config = load_config()
        dialog = SettingsDialog(config=config)
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.result_config:
            # Le scelte fatte dal menu (es. auto_enter) non sono nel dialogo: si conservano
            new_config = {**(config or {}), **dialog.result_config}
            new_config["auto_enter"] = self.enter_action.isChecked()
            save_config(new_config)
            self._start_engine(new_config)
            if first_run:
                use = ("La dettatura parte sospesa: togli la spunta da Sospendi dettatura nel "
                       "menu, poi CTRL sinistro per dettare. Clic destro sull'icona per il menu "
                       "e per trascrivere un file."
                       if new_config["device_name"]
                       else "Clic destro sull'icona per trascrivere un file.")
                self.toast.show_message(
                    "Lite Speech-to-Text",
                    "L'app è nelle icone accanto all'orologio (se non la vedi, sotto la "
                    f"freccia ^). {use}", 15000)
        elif first_run:
            self._quit()

    def _toggle_auto_enter(self, checked: bool) -> None:
        config = load_config()
        if config:
            config["auto_enter"] = checked
            save_config(config)
        if self.engine:
            self.engine.auto_enter = checked

    def _transcribe_file(self) -> None:
        source, _ = QFileDialog.getOpenFileName(
            None, "Trascrivi file", "",
            "Audio e video (*.m4a *.mp3 *.wav *.ogg *.opus *.flac *.aac *.wma "
            "*.mp4 *.mkv *.mov *.avi *.webm);;Tutti i file (*)")
        if not source:
            return
        source_path = Path(source)
        allow_internet = (load_config() or {}).get("allow_internet", False)
        options = FileOptionsDialog(source_path.name, allow_internet)
        if options.engine_combo.count() == 0:
            QMessageBox.warning(None, "Trascrivi file", "Nessun engine disponibile per i file.")
            return
        if options.exec() != QDialog.DialogCode.Accepted:
            return
        output, _ = QFileDialog.getSaveFileName(
            None, "Salva trascrizione", str(source_path.with_suffix(".txt")),
            "Testo (*.txt)")
        if not output:
            return

        engine_type = options.engine_combo.currentData()
        lang_code = options.lang_combo.currentData()
        speakers = options.speakers_spin.value()
        cancel = threading.Event()
        self._file_progress = QProgressDialog(
            "Lettura del file...", "Annulla", 0, 100)
        self._file_progress.setWindowTitle(f"Trascrizione di {source_path.name}")
        self._file_progress.setMinimumWidth(420)
        self._file_progress.setMinimumDuration(0)
        self._file_progress.setAutoClose(False)
        self._file_progress.setAutoReset(False)
        self._file_progress.canceled.connect(cancel.set)
        self._file_progress.show()
        self.file_action.setEnabled(False)
        self._file_job_running = True
        self._set_status(*self._status)

        self._file_signals = FileJobSignals()
        self._file_signals.progress.connect(self._on_file_progress)
        self._file_signals.finished.connect(self._on_file_done)
        self._file_signals.error.connect(self._on_file_error)
        self._file_signals.cancelled.connect(self._on_file_cancelled)

        def _job() -> None:
            try:
                parts = transcribe_file(
                    source_path, engine_type, lang_code, allow_internet, speakers,
                    on_progress=lambda m, f: self._file_signals.progress.emit(m, int(f * 100)),
                    cancel=cancel)
                Path(output).write_text(format_transcript(parts), encoding="utf-8")
                self._file_signals.finished.emit(output)
            except TranscriptionCancelled:
                self._file_signals.cancelled.emit()
            except Exception as e:
                log.error("Errore trascrizione file: %s", e)
                self._file_signals.error.emit(str(e))

        threading.Thread(target=_job, daemon=True).start()

    def _on_file_progress(self, message: str, percent: int) -> None:
        if not self._file_progress.wasCanceled():
            self._file_progress.setLabelText(message)
            self._file_progress.setValue(percent)

    def _end_file_job(self) -> None:
        self._file_progress.close()
        self.file_action.setEnabled(True)
        self._file_job_running = False
        self._set_status(*self._status)

    def _on_file_done(self, output: str) -> None:
        self._end_file_job()
        self.toast.show_message("Trascrizione salvata", output, 5000)

    def _on_file_error(self, error: str) -> None:
        self._end_file_job()
        QMessageBox.critical(None, "Errore trascrizione", error)

    def _on_file_cancelled(self) -> None:
        self._end_file_job()
        self.toast.show_message("Trascrizione annullata", "Nessun testo salvato.", 3000)

    def _start_engine(self, config: dict) -> None:
        # Ferma engine precedente
        self._stop_listener()
        if self.engine:
            self.engine.close()
            self.engine = None

        # Salvate senza microfoni collegati: si trascrivono solo i file
        if config.get("device_name") == "":
            self._set_status("loading", "Senza microfono")
            return

        self._set_status("loading", "Caricamento modello...")

        self.engine = STTEngine(config)
        # Collega callback dell'engine ai segnali Qt (thread-safe)
        self.engine.on_status = self._bridge.status_changed.emit
        self.engine.on_result = self._bridge.result_ready.emit
        self.engine.on_error = self._bridge.error_occurred.emit

        # Progress dialog per download modelli
        self._progress_dialog = QProgressDialog(
            "Caricamento modello...", None, 0, 0)
        self._progress_dialog.setWindowTitle("Lite Speech-to-Text")
        self._progress_dialog.setWindowModality(Qt.WindowModality.ApplicationModal)
        self._progress_dialog.setCancelButton(None)
        self._progress_dialog.setMinimumDuration(0)
        self._progress_dialog.show()

        self._loader_signals = ModelLoaderSignals()
        self._loader_signals.finished.connect(self._on_model_loaded)
        self._loader_signals.error.connect(self._on_model_error)
        self._loader_signals.progress.connect(self._on_load_progress)

        def _load_model_target() -> None:
            try:
                self.engine.on_load_progress = self._loader_signals.progress.emit
                self.engine.load_model()
                self._loader_signals.finished.emit()
            except Exception as e:
                self._loader_signals.error.emit(str(e))

        self._loader = threading.Thread(
            target=_load_model_target, daemon=True)
        self._loader.start()

    def _on_load_progress(self, message: str) -> None:
        if hasattr(self, "_progress_dialog"):
            self._progress_dialog.setLabelText(message)

    def _on_model_loaded(self) -> None:
        if hasattr(self, "_progress_dialog"):
            self._progress_dialog.close()
        self._set_status("ready", "Pronto")
        self._start_listener()

    def _on_model_error(self, error: str) -> None:
        if hasattr(self, "_progress_dialog"):
            self._progress_dialog.close()
        self._set_status("loading", "Errore")
        self.toast.show_message("Errore caricamento", error, 5000)

    def _start_listener(self) -> None:
        self.listener = keyboard.Listener(
            on_press=self._on_key_press,
            on_release=self._on_key_release,
        )
        self.listener.start()

    def _stop_listener(self) -> None:
        if self.listener:
            self.listener.stop()
            self.listener = None

    def _on_key_press(self, key) -> bool:
        if (not self.engine or self.engine._pasting or self._file_job_running
                or self.pause_action.isChecked()):
            return True
        try:
            if key == keyboard.Key.ctrl_l:
                self.engine.start_recording()
        except Exception as e:
            log.error("Errore key_press: %s", e)
        return True

    def _on_key_release(self, key) -> bool:
        if not self.engine or self.engine._pasting:
            return True
        try:
            if key == keyboard.Key.ctrl_l:
                self.engine.stop_recording()
        except Exception as e:
            log.error("Errore key_release: %s", e)
        return True

    def _on_status(self, status: str) -> None:
        labels = {
            "ready": "Pronto",
            "recording": "Registrazione...",
            "processing": "Elaborazione...",
            "loading": "Caricamento...",
        }
        self._set_status(status, labels.get(status, status))

    def _on_result(self, text: str, elapsed: float) -> None:
        preview = text[:80] + "..." if len(text) > 80 else text
        self.toast.show_message(f"Incollato ({elapsed:.1f}s)", preview, 3000)

    def _on_error(self, error: str) -> None:
        self.toast.show_message("Errore", error, 5000)

    def _set_status(self, icon_key: str, label: str) -> None:
        self._status = (icon_key, label)
        if self._file_job_running:
            icon_key, label = "loading", "Trascrizione di un file"
        elif self.pause_action.isChecked():
            icon_key, label = "loading", "Sospesa"
        if icon_key in self.icons:
            self.tray.setIcon(self.icons[icon_key])
        self.status_action.setText(f"Stato: {label}")
        engine_name = self.engine.engine_name if self.engine else ""
        tooltip = f"Lite STT - {label}"
        if engine_name:
            tooltip += f" ({engine_name})"
        self.tray.setToolTip(tooltip)

    def _update_icons(self) -> None:
        self.icons = create_icons()
        self._set_status(*self._status)

    def _quit(self) -> None:
        self._stop_listener()
        if self.engine:
            self.engine.close()
        self.tray.hide()
        QApplication.instance().quit()


def main() -> None:
    """Entry point dell'applicazione."""
    # Nell'exe il processo che separa le voci riparte da qui: freeze_support lo devia
    multiprocessing.freeze_support()
    if EXE:
        os.chdir(Path(sys.executable).resolve().parent)

    # Ctrl+C nel terminale chiude l'app (PyQt su Windows non gestisce SIGINT)
    signal.signal(signal.SIGINT, signal.SIG_DFL)

    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    load_fonts()

    tray_app = TrayApp()  # noqa: F841 (must keep reference)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
