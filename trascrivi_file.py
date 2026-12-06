#!/usr/bin/env python3
"""Trascrizione di un file audio o video (m4a, mp3, ogg, wav, mp4, ...) in testo con i tempi.

Uso: python trascrivi_file.py FILE [--engine whisper_turbo|whisper_small|parakeet]
     [--lingua it] [--persone N] [-o USCITA.txt]
"""

import argparse
import logging
import multiprocessing
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Iterator

import av
import numpy as np

from stt_core import (
    AUDIO_RATE, ENGINE_INFO, SUPPORTED_LANGUAGES,
    detect_cpu_config, get_models_dir, load_parakeet, load_whisper, setup_environment,
    transcribe_parakeet,
)

log = logging.getLogger(__name__)

FILE_ENGINES = ("whisper_turbo", "whisper_small", "parakeet")
# Separazione delle voci: pyannote trova i cambi di voce, titanet riconosce chi parla
SEGMENTATION_MODEL = "sherpa-onnx-pyannote-segmentation-3-0/model.onnx"
EMBEDDING_MODEL = "nemo_en_titanet_small.onnx"
Turn = tuple[float, float, int]  # inizio, fine, persona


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


def diarization_available() -> bool:
    """Vero se ci sono i modelli per separare le voci."""
    models = get_models_dir()
    return (models / SEGMENTATION_MODEL).exists() and (models / EMBEDDING_MODEL).exists()


def _diarize_process(audio: np.ndarray, speakers: int, threads: int, models: str,
                     channel: multiprocessing.Queue) -> None:
    """Corpo del processo di diarize: manda ("progress", frazione) e infine ("turns", lista)."""
    import sherpa_onnx

    config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                model=str(Path(models) / SEGMENTATION_MODEL)),
            num_threads=threads),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(Path(models) / EMBEDDING_MODEL), num_threads=threads),
        clustering=sherpa_onnx.FastClusteringConfig(num_clusters=speakers),
        min_duration_on=0.3, min_duration_off=0.5)

    def callback(done: int, total: int) -> int:
        channel.put(("progress", done / max(total, 1)))
        return 0

    result = sherpa_onnx.OfflineSpeakerDiarization(config).process(audio, callback=callback)
    channel.put(("turns", [(s.start, s.end, s.speaker) for s in result.sort_by_start_time()]))


def diarize(audio: np.ndarray, speakers: int, threads: int,
            on_progress: Callable[[float], None], cancel: threading.Event | None) -> list[Turn]:
    """Divide l'audio in turni di parola, numerando le persone in ordine di prima apparizione.

    Gira in un processo a parte: sherpa-onnx tiene bloccato Python (GIL) per tutto il lavoro,
    che in un thread congelerebbe la finestra, e ignora la richiesta di interruzione.

    Raises:
        TranscriptionCancelled: Se `cancel` viene impostato.
        RuntimeError: Se il processo si chiude senza risultato.
    """
    context = multiprocessing.get_context("spawn")
    channel = context.Queue()
    process = context.Process(
        target=_diarize_process,
        args=(audio, speakers, threads, str(get_models_dir()), channel), daemon=True)
    process.start()
    try:
        while True:
            if cancel is not None and cancel.is_set():
                raise TranscriptionCancelled()
            try:
                kind, value = channel.get(timeout=0.2)
            except queue.Empty:
                if not process.is_alive() and channel.empty():
                    raise RuntimeError("Separazione delle voci non riuscita") from None
                continue
            if kind == "turns":
                break
            on_progress(value)
    finally:
        if process.is_alive():
            process.terminate()
        process.join()

    numbers: dict[int, int] = {}
    turns = []
    for start, end, speaker in value:
        numbers.setdefault(speaker, len(numbers) + 1)
        turns.append((start, end, numbers[speaker]))
    return turns


def speaker_at(turns: list[Turn], start: float, end: float) -> int:
    """La persona che parla di piu' fra start ed end, o quella del turno piu' vicino."""
    overlap: dict[int, float] = {}
    for turn_start, turn_end, speaker in turns:
        shared = min(end, turn_end) - max(start, turn_start)
        if shared > 0:
            overlap[speaker] = overlap.get(speaker, 0) + shared
    if overlap:
        return max(overlap, key=overlap.get)
    middle = (start + end) / 2
    return min(turns, key=lambda t: min(abs(t[0] - middle), abs(t[1] - middle)))[2]


def with_speaker(turns: list[Turn], start: float, end: float, text: str) -> str:
    """Il testo con "Persona N:" davanti, se le voci sono state separate."""
    return f"Persona {speaker_at(turns, start, end)}: {text}" if turns and text else text


def transcribe_file(path: Path, engine_type: str, lang_code: str | None,
                    allow_internet: bool = False, speakers: int = 0,
                    on_progress: Callable[[str, float], None] = lambda m, f: None,
                    cancel: threading.Event | None = None) -> list[tuple[float, str]]:
    """Trascrive un file audio o video.

    Args:
        path: Il file da trascrivere.
        engine_type: Uno di FILE_ENGINES.
        lang_code: Lingua per Whisper; None la riconosce da solo. Parakeet la riconosce sempre.
        allow_internet: Permette di scaricare il modello Whisper se manca.
        speakers: Persone che parlano; da 2 in su separa le voci, con "Persona N:" nel testo.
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

    turns: list[Turn] = []
    if speakers >= 2:
        on_progress("Separazione delle voci...", 0.0)
        turns = diarize(audio, speakers, threads,
                        lambda f: on_progress("Separazione delle voci...", f), cancel)

    on_progress(f"Caricamento {ENGINE_INFO[engine_type]['name']}...", 0.0)
    if engine_type == "parakeet":
        recognizer = load_parakeet(threads)
        parts = ((start, done, with_speaker(turns, start, done * duration, text))
                 for start, done, text in transcribe_parakeet(recognizer, audio))
    else:
        model = load_whisper(engine_type, allow_internet)
        # Senza il testo precedente come contesto Whisper non entra in cicli di ripetizioni
        segments, _ = model.transcribe(audio, language=lang_code, beam_size=5, vad_filter=True,
                                       condition_on_previous_text=False,
                                       word_timestamps=bool(turns))
        parts = whisper_parts(segments, duration, turns)

    result = []
    for start, done, text in parts:
        if cancel is not None and cancel.is_set():
            raise TranscriptionCancelled()
        if text:
            result.append((start, text))
        on_progress(f"Trascrizione: {format_time(start)} di {format_time(duration)}", done)
    return result


def absorb_single_words(groups: list[list]) -> list[list]:
    """Unisce ogni gruppo [persona, inizio, parole] di una parola sola al vicino piu' lungo."""
    while len(groups) > 1:
        i = next((i for i, group in enumerate(groups) if len(group[2]) == 1), None)
        if i is None:
            break
        single = groups.pop(i)
        before = groups[i - 1] if i > 0 else None
        after = groups[i] if i < len(groups) else None
        if after is None or (before is not None and len(before[2]) >= len(after[2])):
            before[2] += single[2]
        else:
            after[1] = single[1]
            after[2][:0] = single[2]
        merged = [groups[0]]
        for group in groups[1:]:  # vicini rimasti della stessa persona
            if group[0] == merged[-1][0]:
                merged[-1][2] += group[2]
            else:
                merged.append(group)
        groups = merged
    return groups


def whisper_parts(segments, duration: float,
                  turns: list[Turn]) -> Iterator[tuple[float, float, str]]:
    """(inizio, frazione fatta, testo) dai segmenti di Whisper.

    Con i turni di parola ogni parola va alla persona che parla in quel momento, e il segmento
    si spezza dove cambia voce: Whisper a volte unisce in un segmento due persone. I confini dei
    turni sono imprecisi di qualche decimo di secondo, quindi una parola isolata va con il
    gruppo vicino piu' lungo.
    """
    for seg in segments:
        done = min(seg.end / duration, 1.0)
        if not turns or not seg.words:
            yield seg.start, done, with_speaker(turns, seg.start, seg.end, seg.text.strip())
            continue
        groups: list[list] = []  # persona, inizio, parole
        for word in seg.words:
            speaker = speaker_at(turns, word.start, word.end)
            if groups and groups[-1][0] == speaker:
                groups[-1][2].append(word.word)
            else:
                groups.append([speaker, word.start, [word.word]])
        for speaker, start, words in absorb_single_words(groups):
            text = "".join(words).strip()
            if text:
                yield start, done, f"Persona {speaker}: {text}"


def format_time(seconds: float) -> str:
    """Secondi come h:mm:ss."""
    minutes, secs = divmod(int(seconds), 60)
    return f"{minutes // 60}:{minutes % 60:02d}:{secs:02d}"


def format_transcript(parts: list[tuple[float, str]]) -> str:
    """Una riga per segmento, con l'inizio fra parentesi quadre."""
    return "".join(f"[{format_time(start)}] {text}\n" for start, text in parts)


def main() -> None:
    """Riga di comando: trascrive FILE e scrive il testo accanto, o in -o."""
    multiprocessing.freeze_support()
    parser = argparse.ArgumentParser(description="Trascrive un file audio o video in testo.")
    parser.add_argument("file", type=Path, help="audio o video da trascrivere")
    parser.add_argument("--engine", choices=FILE_ENGINES, default="whisper_turbo")
    parser.add_argument("--lingua", choices=SUPPORTED_LANGUAGES,
                        help="lingua per Whisper (se manca la riconosce da solo)")
    parser.add_argument("--persone", type=int, default=0,
                        help="quante persone parlano: da 2 in su separa le voci")
    parser.add_argument("-o", "--uscita", type=Path,
                        help="file di testo da scrivere (predefinito: FILE.txt accanto a FILE)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    output = args.uscita or args.file.with_suffix(".txt")
    if not args.file.is_file():
        sys.exit(f"File non trovato: {args.file}")
    if output.exists():
        sys.exit(f"Esiste gia' {output}: indica un altro file di uscita")
    if args.persone >= 2 and not diarization_available():
        sys.exit(f"Per separare le voci servono in models/ {SEGMENTATION_MODEL} "
                 f"e {EMBEDDING_MODEL}")

    last_logged = [0, ""]

    def progress(message: str, fraction: float) -> None:
        percent = int(fraction * 100)
        phase = message.split(":")[0]
        # L'inizio di ogni fase, poi un passo ogni 5%
        if phase != last_logged[1] or percent >= last_logged[0] + 5:
            last_logged[:] = [percent, phase]
            log.info("%3d%%  %s", percent, message)

    started = time.perf_counter()
    try:
        parts = transcribe_file(args.file, args.engine, args.lingua,
                                speakers=args.persone, on_progress=progress)
    except (ValueError, FileNotFoundError) as error:
        sys.exit(str(error))
    output.write_text(format_transcript(parts), encoding="utf-8")
    log.info("Scritto %s in %.0f s", output, time.perf_counter() - started)


if __name__ == "__main__":
    main()
