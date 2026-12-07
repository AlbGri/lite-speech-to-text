# Lite Speech-to-Text

Dettatura vocale e trascrizione di file audio e video, con più motori di riconoscimento e più lingue.

Applicazione system tray: tieni premuto **CTRL sinistro** per registrare, rilascia per trascrivere. Il testo viene incollato dove si trova il cursore, seguito da Invio. Togliendo la spunta a "Invio automatico" nel menu, l'Invio non parte e le frasi successive si accodano, comodo nelle chat con un'AI dove si rilegge prima di inviare.

![Impostazioni](docs/screenshot.png)

## Engines

| Engine | Device | Accuratezza | Dettatura di 12 s | File di 15 min |
|--------|--------|-------------|-------------------|----------------|
| Whisper Turbo | GPU CUDA | La migliore nelle prove | 2,2 s | 79 s |
| Whisper Turbo | CPU | La stessa | non adatto, circa 30 s per frase (stima) | circa 15 min (3 min in 178 s) |
| Parakeet | CPU | Buona con voce chiara; con rumore perde frasi e a tratti passa all'inglese | 1,7 s | 141 s |
| Vosk | CPU | La più bassa: modello piccolo, senza punteggiatura | 2,0 s | non usato per i file |

Nella dettatura i tempi dei tre motori sono vicini, quindi la scelta dipende dall'accuratezza: con una scheda NVIDIA conviene Whisper Turbo, senza conviene Parakeet. Per i file Whisper Turbo resta il più accurato anche senza scheda NVIDIA, e sul processore impiega circa quanto dura l'audio. Whisper Turbo è il modello large-v3-turbo; Parakeet è parakeet-tdt-0.6b-v3 in versione int8 e riconosce la lingua da solo.

Tempi misurati su una GTX 1050 Ti da 4 GB e un Ryzen 5 1600 (l'app usa 6 thread), con audio registrato in un ambiente rumoroso e caricamento del modello escluso.

## Eseguibile per Windows

Dalla pagina [Releases](https://github.com/AlbGri/lite-speech-to-text/releases) si scarica `LiteSpeechToText-v1.1.0-windows.zip`, si estrae in una cartella e si avvia `LiteSpeechToText.exe`. Non serve installare Python né scaricare altro, perché dentro ci sono Parakeet e i modelli per separare le voci, e l'app non si collega a internet.

L'eseguibile gira sul processore e funziona su qualunque PC Windows a 64 bit. Detta con Parakeet. Per i file offre anche Whisper Turbo, più accurato sulle registrazioni rumorose e lento quanto la durata dell'audio: si aggiunge scaricando `LiteSpeechToText-v1.1.0-whisper-turbo.zip` ed estraendolo nella cartella di `LiteSpeechToText.exe`. Vosk, il download dei modelli e la scheda video NVIDIA restano alla versione da sorgente.

## Lingue supportate

Italiano, English, Espanol, Francais, Deutsch, Portugues.

## Setup

```bash
conda create -n speech-to-text python=3.12 -y
conda activate speech-to-text
pip install -r requirements.txt
```

### Requisiti di sistema

- **Vosk e Parakeet (CPU)**: qualsiasi CPU
- **Whisper Turbo**: scheda NVIDIA con un driver recente. Le librerie CUDA arrivano con i pacchetti `nvidia-cublas-cu12` e `nvidia-cudnn-cu12` di `requirements.txt` e non serve installare il CUDA Toolkit. Restano alla versione 12 perché la 13 non supporta le schede Pascal (GTX 10xx). Senza scheda NVIDIA gira sul processore, adatto solo ai file

### Modelli

Tutti i modelli vanno nella cartella `models/`:

```
lite-speech-to-text/
  models/
    vosk-model-small-it-0.22/                                 <-- Vosk (download automatico)
    models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/    <-- Whisper (download automatico)
    parakeet-tdt-0.6b-v3-int8/                                <-- Parakeet (a mano)
    sherpa-onnx-pyannote-segmentation-3-0/                    <-- separazione delle voci (a mano)
    nemo_en_titanet_small.onnx                                <-- separazione delle voci (a mano)
```

**Download automatico**: selezionare modalità ONLINE nelle impostazioni al primo avvio. Whisper e Vosk vengono scaricati in `models/`, con una finestra che mostra l'avanzamento.

**Download manuale**: Vosk da [alphacephei.com/vosk/models](https://alphacephei.com/vosk/models), Whisper Turbo da [HuggingFace](https://huggingface.co/mobiuslabsgmbh/faster-whisper-large-v3-turbo). Parakeet e i modelli per separare le voci vengono dalle release di [k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx/releases) e si scaricano solo a mano.

- Parakeet: release `asr-models`, archivio `sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2` (sha256 `1495e91b59d7fc53ddca91f3431758ec99f8fa253fdb0e1e851be0f72b14b0f9`). Bastano `encoder.int8.onnx`, `decoder.int8.onnx`, `joiner.int8.onnx` e `tokens.txt`, da mettere in `models/parakeet-tdt-0.6b-v3-int8/`
- Separazione delle voci: dalla release `speaker-segmentation-models` l'archivio `sherpa-onnx-pyannote-segmentation-3-0.tar.bz2`, da estrarre in `models/`; dalla release `speaker-recongition-models` (il refuso è nel nome della release) il file `nemo_en_titanet_small.onnx`, da mettere in `models/`

## Utilizzo

```bash
conda activate speech-to-text
python lite_speech_to_text.py
```

L'applicazione parte nel system tray (icona accanto all'orologio). Al primo avvio si apre la finestra impostazioni per configurare microfono, lingua e engine. Le impostazioni vengono salvate in `config.json`. Il microfono è salvato per nome: se all'avvio non è collegato, l'icona lo segnala e l'app resta aperta. All'avvio la dettatura è sospesa e si attiva togliendo la spunta da Sospendi dettatura nel menu.

### Controlli

- **CTRL sinistro** (tenere premuto): registra
- **CTRL sinistro** (rilasciare): trascrive e incolla. Se non c'è voce non incolla niente
- **Click destro** sull'icona tray: menu con Sospendi dettatura, Invio automatico, Trascrivi file, Impostazioni ed Esci

### Icona tray

- Verde: pronto
- Rosso: registrazione in corso
- Giallo: elaborazione in corso
- Grigio: la dettatura non è attiva (caricamento del modello, errore, dettatura sospesa, nessun microfono, trascrizione di un file in corso)

## Trascrizione di file

"Trascrivi file..." nel menu chiede il file (audio o video, per esempio m4a, mp3, wav, ogg, flac, mp4, mkv, mov), il motore, la lingua e quante persone parlano, poi dove salvare il testo. Ogni riga riporta l'orario d'inizio, per esempio `[0:01:05] Buongiorno a tutti, partiamo dal primo punto.` Durante il lavoro una barra mostra l'avanzamento, con il pulsante Annulla, e la dettatura resta ferma fino alla fine.

Conviene indicare la lingua. In automatico Whisper la decide dai primi 30 secondi e la usa per tutto il file.

Da riga di comando:

```bash
python trascrivi_file.py riunione.m4a --lingua it --persone 2 -o riunione.txt
```

`--engine` sceglie fra `whisper_turbo` (predefinito) e `parakeet`. Senza `-o` il testo va in un `.txt` accanto al file, e un `.txt` che esiste già non viene sovrascritto.

### Separazione delle voci

Indicando 2 o più persone, ogni riga comincia con `Persona 1:`, `Persona 2:` e così via, numerate nell'ordine in cui parlano la prima volta. Il numero va indicato perché nelle prove, lasciato al modello, le voci finivano tutte in una. Con Whisper le righe si spezzano dove cambia voce, con Parakeet ogni pezzo (fino a 20 s) va a una persona sola. Le battute molto brevi e i cambi rapidi possono finire alla persona sbagliata. Su 15 minuti di audio la separazione aggiunge circa due minuti di CPU.

## Struttura

| File | Descrizione |
|------|-------------|
| `lite_speech_to_text.py` | UI PyQt6: system tray, impostazioni, trascrizione di file dal menu, entry point |
| `stt_core.py` | Logica core: audio, trascrizione, modelli |
| `trascrivi_file.py` | Trascrizione di file e separazione delle voci, anche da riga di comando |
| `config.json` | Impostazioni utente (generato automaticamente) |

## Build eseguibile

```bash
pip install pyinstaller
pyinstaller LiteSpeechToText.spec --noconfirm
```

L'eseguibile viene creato in `dist/LiteSpeechToText/`, senza Vosk e senza le librerie CUDA. I modelli vanno nella cartella `models/` accanto all'exe e si distribuiscono in due zip, perché insieme supererebbero i 2 GB che GitHub accetta per un file:

- `LiteSpeechToText-v<VERSIONE>-windows.zip`: il contenuto di `dist/LiteSpeechToText/`, con in `models/` la cartella `parakeet-tdt-0.6b-v3-int8/`, `nemo_en_titanet_small.onnx` con la licenza Apache 2.0 e `sherpa-onnx-pyannote-segmentation-3-0/` (bastano `model.onnx`, `LICENSE` e `README.md`)
- `LiteSpeechToText-v<VERSIONE>-whisper-turbo.zip`: `models/faster-whisper-large-v3-turbo/`, con i file dello snapshot di HuggingFace (`model.bin`, `config.json`, `preprocessor_config.json`, `tokenizer.json`, `vocabulary.json`) e la licenza MIT

## Licenza

Il codice è distribuito con licenza [AGPL-3.0](LICENSE).

I modelli inclusi negli zip dell'eseguibile hanno le loro licenze, copiate accanto ai file:

- Parakeet TDT 0.6B v3 di NVIDIA, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), convertito per sherpa-onnx dal progetto k2-fsa
- TitaNet small di NVIDIA (NeMo), Apache 2.0
- pyannote segmentation 3.0 del CNRS, MIT, convertito per sherpa-onnx dal progetto k2-fsa
- Whisper large-v3-turbo di OpenAI, MIT, convertito per CTranslate2 da Mobius Labs

I caratteri del riquadro degli avvisi, Alegreya e Atkinson Hyperlegible Next, hanno la licenza SIL Open Font License 1.1, copiata accanto ai file in `caratteri-app/`.
