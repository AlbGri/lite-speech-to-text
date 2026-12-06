#!/usr/bin/env python3
"""Trascrizione di un file audio o video (m4a, mp3, ogg, wav, mp4, ...) in testo con i tempi.

Uso: python trascrivi_file.py FILE [--engine whisper_turbo|whisper_small|parakeet]
     [--lingua it] [-o USCITA.txt]
"""

import argparse
import logging
import sys
import threading
import time
from pathlib import Path
from typing import Callable

import av
import numpy as np

from stt_core import (
    AUDIO_RATE, ENGINE_INFO, SUPPORTED_LANGUAGES,
    detect_cpu_config, load_parakeet, load_whisper, setup_environment, transcribe_parakeet,
)

log = logging.getLogger(__name__)

FILE_ENGINES = ("whisper_turbo", "whisper_small", "parakeet")


class TranscriptionCancelled(Exception):
    """L'utente ha annullato la trascrizione."""


def decode_audio_file(path: Path) -> np.ndarray:
    """Legge la prima traccia audio del file e la porta a 16 kHz mono.

    Raises:
        ValueError: Se il file non si legge o non ha audio.
    """
    resampler = av.AudioResampler(format="flt", layout="mono", rate=AUDIO_RATE)
    blocks: list[np.ndarray] = []
    try:
        with av.open(str(path)) as container:
            if not container.streams.audio:
                raise ValueError(f"Nessuna traccia audio in {path.name}")
            for frame in container.decode(audio=0):
                blocks += [f.to_ndarray().reshape(-1) for f in resampler.resample(frame)]
        blocks += [f.to_ndarray().reshape(-1) for f in resampler.resample(None)]
    except av.FFmpegError as error:
        raise ValueError(f"File non leggibile: {error}") from error
    if not blocks:
        raise ValueError(f"Audio vuoto in {path.name}")
    return np.concatenate(blocks)


def transcribe_file(path: Path, engine_type: str, lang_code: str | None,
                    allow_internet: bool = False,
                    on_progress: Callable[[str, float], None] = lambda m, f: None,
                    cancel: threading.Event | None = None) -> list[tuple[float, str]]:
    """Trascrive un file audio o video.

    Args:
        path: Il file da trascrivere.
        engine_type: Uno di FILE_ENGINES.
        lang_code: Lingua per Whisper; None la riconosce da solo. Parakeet la riconosce sempre.
        allow_internet: Permette di scaricare il modello Whisper se manca.
        on_progress: Riceve un messaggio e la frazione fatta (fra 0 e 1).
        cancel: Se impostato, la trascrizione si ferma al segmento successivo.

    Returns:
        Coppie (inizio in secondi, testo).

    Raises:
        TranscriptionCancelled: Se `cancel` viene impostato.
    """
    on_progress("Lettura del file...", 0.0)
    audio = decode_audio_file(path)
    duration = len(audio) / AUDIO_RATE
    threads, _ = detect_cpu_config()
    setup_environment(allow_internet, threads)

    on_progress(f"Caricamento {ENGINE_INFO[engine_type]['name']}...", 0.0)
    if engine_type == "parakeet":
        recognizer = load_parakeet(threads)
        parts = transcribe_parakeet(recognizer, audio)
    else:
        model = load_whisper(engine_type, allow_internet)
        # Senza il testo precedente come contesto Whisper non entra in cicli di ripetizioni
        segments, _ = model.transcribe(audio, language=lang_code, beam_size=5, vad_filter=True,
                                       condition_on_previous_text=False)
        parts = ((s.start, min(s.end / duration, 1.0), s.text.strip()) for s in segments)

    result = []
    for start, done, text in parts:
        if cancel is not None and cancel.is_set():
            raise TranscriptionCancelled()
        if text:
            result.append((start, text))
        on_progress(f"Trascrizione: {format_time(start)} di {format_time(duration)}", done)
    return result


def format_time(seconds: float) -> str:
    """Secondi come h:mm:ss."""
    minutes, secs = divmod(int(seconds), 60)
    return f"{minutes // 60}:{minutes % 60:02d}:{secs:02d}"


def format_transcript(parts: list[tuple[float, str]]) -> str:
    """Una riga per segmento, con l'inizio fra parentesi quadre."""
    return "".join(f"[{format_time(start)}] {text}\n" for start, text in parts)


def main() -> None:
    """Riga di comando: trascrive FILE e scrive il testo accanto, o in -o."""
    parser = argparse.ArgumentParser(description="Trascrive un file audio o video in testo.")
    parser.add_argument("file", type=Path, help="audio o video da trascrivere")
    parser.add_argument("--engine", choices=FILE_ENGINES, default="whisper_turbo")
    parser.add_argument("--lingua", choices=SUPPORTED_LANGUAGES,
                        help="lingua per Whisper (se manca la riconosce da solo)")
    parser.add_argument("-o", "--uscita", type=Path,
                        help="file di testo da scrivere (predefinito: FILE.txt accanto a FILE)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    output = args.uscita or args.file.with_suffix(".txt")
    if not args.file.is_file():
        sys.exit(f"File non trovato: {args.file}")
    if output.exists():
        sys.exit(f"Esiste gia' {output}: indica un altro file di uscita")

    last_logged = [0]

    def progress(message: str, fraction: float) -> None:
        percent = int(fraction * 100)
        # Le fasi iniziali (frazione 0) sempre, la trascrizione ogni 5%
        if percent == 0 or percent >= last_logged[0] + 5:
            last_logged[0] = percent
            log.info("%3d%%  %s", percent, message)

    started = time.perf_counter()
    try:
        parts = transcribe_file(args.file, args.engine, args.lingua, on_progress=progress)
    except (ValueError, FileNotFoundError) as error:
        sys.exit(str(error))
    output.write_text(format_transcript(parts), encoding="utf-8")
    log.info("Scritto %s in %.0f s", output, time.perf_counter() - started)


if __name__ == "__main__":
    main()
