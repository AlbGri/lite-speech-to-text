# Changelog

## 1.2.0 - 7 dicembre 2026

- All'avvio la dettatura parte sospesa e si attiva togliendo la spunta da "Sospendi dettatura" nel menu
- Il riquadro degli avvisi ha colori e caratteri nuovi e segue il tema chiaro o scuro di Windows
- Le icone gialla e grigia hanno tinte nuove e seguono il colore della barra delle applicazioni

## 1.1.0 - 7 dicembre 2026

- L'eseguibile per Windows, allegato alla release, gira sul processore con Parakeet e la separazione delle voci inclusi. Whisper Turbo per i file si aggiunge con uno zip a parte
- Trascrizione di file audio e video dal menu "Trascrivi file..." e da riga di comando, con l'orario d'inizio di ogni riga e il pulsante Annulla
- Separazione delle voci nei file: indicando quante persone parlano, ogni riga dice chi parla ("Persona 1", "Persona 2")
- Nuovo motore Parakeet, veloce anche senza scheda video, per la dettatura e per i file
- Voce di menu "Invio automatico": senza la spunta il testo dettato si accoda senza inviare
- Voce di menu "Sospendi dettatura"; durante la trascrizione di un file CTRL non registra
- Parakeet e Vosk non incollano più parole inventate quando non si parla
- Il microfono si ritrova per nome, e se all'avvio manca l'app lo segnala invece di chiudersi
- Il test del microfono nelle impostazioni funziona anche con le cuffie Bluetooth
- Whisper su GPU non richiede più il CUDA Toolkit installato a parte
- Gli avvisi compaiono in un riquadro dell'app in basso a destra, anche con le notifiche di Windows spente
- Senza microfono l'app parte lo stesso e trascrive i file
- Durante la trascrizione di un file l'icona diventa grigia, perché la dettatura è ferma
- Tolto Whisper Small, che sbagliava più di Parakeet e di Turbo

## 1.0.0 - 11 febbraio 2026

Prima versione: dettatura con CTRL sinistro, motori Whisper Small, Whisper Turbo e Vosk, sei lingue.
