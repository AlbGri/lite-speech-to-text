# Changelog

## Non ancora rilasciato

Diventerà la versione 1.1.0 con il prossimo eseguibile.

- Trascrizione di file audio e video dal menu "Trascrivi file..." e da riga di comando, con l'orario d'inizio di ogni riga e il pulsante Annulla
- Separazione delle voci nei file: indicando quante persone parlano, ogni riga dice chi parla ("Persona 1", "Persona 2")
- Nuovo motore Parakeet, veloce anche senza scheda video, per la dettatura e per i file
- Voce di menu "Invio automatico": senza la spunta il testo dettato si accoda senza inviare
- Voce di menu "Sospendi dettatura"; durante la trascrizione di un file CTRL non registra
- Parakeet e Vosk non incollano più parole inventate quando non si parla
- Il microfono si ritrova per nome, e se all'avvio manca l'app lo segnala invece di chiudersi
- Il test del microfono nelle impostazioni funziona anche con le cuffie Bluetooth
- Whisper su GPU non richiede più il CUDA Toolkit installato a parte

## 1.0.0 - 11 febbraio 2026

Prima versione: dettatura con CTRL sinistro, motori Whisper Small, Whisper Turbo e Vosk, sei lingue, eseguibile per Windows.
