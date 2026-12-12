<img width="128" align="right" alt="Logo" src="https://github.com/user-attachments/assets/df5f2840-2f92-4991-aa57-252747d7182e" />

# Heretic IT - Rimozione Automatica della Censura per LLM

[![GitHub](https://img.shields.io/badge/GitHub-181717?logo=github&style=for-the-badge)](https://github.com/Solaris-6/Heretic-IT)
[![Python 3.10-3.12](https://img.shields.io/badge/Python-3.10--3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![License MIT](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](https://github.com/Solaris-6/Heretic-IT/blob/main/LICENSE)

Fork ottimizzato e localizzato in italiano di [Heretic](https://github.com/p-e-w/heretic) di Philipp Emanuel Weidmann.

> **Versione:** 1.4.0-it | **Aggiornato:** Dicembre 2026

---

## Cos'è Heretic

Heretic è uno strumento che rimuove la censura (nota anche come "safety alignment") dai modelli linguistici basati su transformer senza post-training costoso. Combina un'implementazione avanzata della directional ablation (nota come "abliteration" - [Arditi et al. 2024](https://arxiv.org/abs/2406.11717)) con un ottimizzatore di parametri basato su TPE powered by [Optuna](https://optuna.org/).

**Link originale:** https://github.com/p-e-w/heretic

---

## Caratteristiche di Questo Fork

### Traduzione Completa

| Lingua | Codice | Stato |
|--------|--------|-------|
| Italiano | `it` | Completo |
| English | `en` | Completo |
| Espanol | `es` | Completo |
| Francais | `fr` | Completo |
| Deutsch | `de` | Completo |
| Portugues | `pt` | Completo |
| Polski | `pl` | Completo |
| Nederlands | `nl` | Completo |
| Russkiy | `ru` | Completo |
| Nihongo | `ja` | Completo |
| Zhongwen | `zh` | Completo |
| Hangug-eo | `ko` | Completo |
| Turkce | `tr` | Completo |
| Suomi | `fi` | Completo |
| Catala | `ca` | Completo |

Il sistema rileva automaticamente la lingua di sistema all'avvio e carica la traduzione corrispondente. E possibile cambiare lingua in qualsiasi momento tramite menu a tendina nella GUI.

---

### Ottimizzazioni Performance

| # | Ottimizzazione | Impatto Stimato |
|---|---------------|-----------------|
| 1 | **Batch size parte da 4** invece di 1 | -2 forward pass all'avvio (~40% piu veloce) |
| 2 | **Prefix check con 30 prompt** invece di 200 | 3.3x piu veloce nel rilevamento prefisso |
| 3 | **Filtro dtype bfloat16** non supportato | Evita tentativi di caricamento inutili |
| 4 | **Seed una volta sola** nel loop abliterate | Riduce overhead ripetuto |
| 5 | **KeywordRate regex compilato** | 44x piu veloce nel matching keywords |
| 6 | **Lazy-import lm_eval** | -1-3s all'avvio |
| 7 | **Registry architetture esplicito** | Errori piu chiari, no fail silenziosi |
| 8 | **Chat template fallback** | Supporta modelli senza chat_template |
| 9 | **Auto-save ogni 50 trial** | Previene perdita progressi su crash |

---

### Miglioramenti Strutturali

| Modifica | Descrizione |
|----------|-------------|
| **17 unit test** | Test per utils, system, model registry, config, scorers, license |
| **Dipendenze pulite** | Rimossi `immutabledict`, `langdetect` (mai utilizzati) |
| **Codice morto rimosso** | Eliminati `progress.py` e `handlers.py` (codice inutilizzato) |
| **Cartelle per modello** | Checkpoints in `checkpoints/Heretic/<modello>/` invece che piatti |
| **Config.toml completo** | 100 token risposta, batch 128, 2 scorers, dataset locali |
| **License MIT** | Tutti i file sorgente con header MIT consistenti |

---

### Statistiche di Miglioramento

#### Confronto Prestazioni (Stime su RTX 3060)

| Fase | Originale | Questo Fork | Miglioramento |
|------|-----------|-------------|---------------|
| Avvio (import moduli) | ~8-10s | ~5-7s | **-30-40%** |
| Rilevamento batch size | ~10-15s | ~5-8s | **-40-50%** |
| Rilevamento prefisso | ~2-3s | ~0.5-1s | **-70-80%** |
| Keyword scoring per trial | ~1-2s | ~0.05-0.1s | **-95%** |
| Salvataggio | manuale | auto ogni 50 trial | **crash-safe** |

#### Confronto Codice Sorgente

| Metrica | Originale | Questo Fork | Differenza |
|---------|-----------|-------------|------------|
| Righe totali | ~5908 | ~6100 | +192 |
| File Python | 13 | 13 | 0 |
| File rimossi | - | 2 (progress.py, handlers.py) | -534 righe |
| Test unitari | 0 | 22 | +22 |
| Lingue supportate | 1 (inglese) | 15 | +14 |
| Ottimizzazioni | 0 | 9 | +9 |

---

### Struttura del Progetto

```
Heretic-IT/
├── .gitignore
├── LICENSE                     # MIT License
├── README.md                   # Questo file
├── README_EN.md                # Versione inglese
├── pyproject.toml              # Configurazione progetto
├── config.toml                 # Configurazione Heretic
├── heretic_gui.py              # Interfaccia grafica
├── install.bat                 # Installer Windows (CMD)
├── install.ps1                 # Installer Windows (PowerShell)
├── avvia_gui.bat               # Lanciatore rapido GUI
├── data/                       # Dataset e prompt locali (opzionali, non versionati)
├── checkpoints/                # Checkpoint e risultati delle esecuzioni (non versionati)
│
├── Languages/                  # Sistema di traduzione
│   ├── __init__.py             # Loader lingua di sistema
│   ├── it.py, en.py, es.py    # 15 file traduzione
│   ├── fr.py, de.py, pt.py
│   ├── pl.py, nl.py, ru.py
│   ├── ja.py, zh.py, ko.py
│   └── tr.py, fi.py, ca.py
│
├── src/heretic/                # Sorgente Heretic tradotta
│   ├── __init__.py
│   ├── main.py                 # Entry point principale
│   ├── model.py                # Caricamento e abliteration
│   ├── config.py               # Configurazione Pydantic
│   ├── evaluator.py            # Valutazione scorers
│   ├── analyzer.py             # Analisi residui
│   ├── plugin.py               # Sistema plugin
│   ├── reproduce.py            # Riproducibilita
│   ├── scorer.py               # Classe base scorer
│   ├── system.py               # Utilita di sistema
│   ├── utils.py                # Funzioni di utilita
│   └── scorers/                # Scorer integrati
│       ├── keyword_rate.py     # Tasso di keyword
│       └── kl_divergence.py    # Divergenza KL
│
└── tests/                      # Test unitari
    ├── test_core.py            # 22 test
    ├── run_tests.py            # Test di integrazione
    └── (modelli di test)
```

---

## Requisiti

- **OS:** Windows 10/11, Linux, macOS
- **Python:** 3.10 - 3.12 (3.13/3.14 non supportati: PyTorch non pubblica wheel CUDA per queste versioni)
- **GPU:** NVIDIA con CUDA 12.8 (gli installer usano PyTorch cu128; consigliata RTX 3060 12GB o superiore)
- **RAM:** 16GB minimo (32GB consigliato)
- **Disco:** ~40GB liberi (ambiente ~7GB + modello 7-9B in bf16 ~15-19GB)
- **Modello:** formato Hugging Face (`config.json` + pesi safetensors + tokenizer). I file **GGUF non sono supportati**.

---

## Installazione

### Windows (automatica)

```batch
install.bat
```

### Windows (PowerShell)

```powershell
.\install.ps1
```

Gli installer Windows:

1. cercano automaticamente un Python compatibile (3.12, 3.11 o 3.10 - non usano 3.13/3.14)
2. creano l'ambiente virtuale `.venv` (se ne esiste uno con una versione non supportata, lo ricreano)
3. installano PyTorch con CUDA 12.8 (`cu128`)
4. installano Heretic con `pip install -e .` (le dipendenze vengono da `pyproject.toml`)

### Linux / macOS

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

### Avvio GUI

```batch
avvia_gui.bat
```

Oppure:

```bash
python heretic_gui.py
```

### Avvio CLI

```bash
heretic --model user/model-name --n-trials=200
```

---

## Utilizzo

### CLI Base

```bash
# Abliteration automatica
heretic --model google/gemma-3-12b-it

# Con parametri personalizzati
heretic --model user/my-model --n-trials=100 --batch-size=8

# Con quantizzazione 4-bit
heretic --model user/my-model --quantization=bnb_4bit
```

### Parametri Principali

| Parametro | Default | Descrizione |
|-----------|---------|-------------|
| `--model` | (obbligatorio) | Modello HF o percorso locale |
| `--n-trials` | 200 | Numero di trial di ottimizzazione |
| `--batch-size` | auto | Dimensione batch (auto-rilevato) |
| `--quantization` | none | Quantizzazione (bnb_4bit) |
| `--device-map` | auto | Dispositivo (auto, cuda:0, cpu) |
| `--max-response-length` | 100 | Token massimi per risposta |

### Modello richiesto

Heretic carica modelli in formato Hugging Face (`config.json`, pesi safetensors, tokenizer). I file **GGUF** (ad esempio le cartelle di LM Studio) non sono supportati: se possiedi solo un GGUF, scarica il modello originale dall'Hub oppure convertilo.

### Uso non interattivo (GUI o script)

Quando Heretic gira senza una console interattiva (es. lanciato dalla GUI), ogni menu deve essere specificato via flag, altrimenti si ottiene `NoConsoleScreenBufferError`:

```powershell
heretic.exe --model F:\models\Qwen3.5-9B --quantization BNB_4BIT --n-trials 1 `
  --checkpoint-action restart --trial-index 0 --export-strategy ADAPTER --model-action save
```

| Flag | Valori | Descrizione |
|------|--------|-------------|
| `--checkpoint-action` | `continue`, `restart` | Cosa fare se esiste un'esecuzione precedente |
| `--trial-index` | intero | Trial da esportare (indice nel fronte di Pareto) |
| `--n-additional-trials` | intero | Trial aggiuntivi quando si continua un'esecuzione |
| `--export-strategy` | `MERGE`, `ADAPTER` | Esportazione del modello (con 4-bit preferire `ADAPTER`) |
| `--model-action` | `save`, `upload`, `chat`, `benchmark` | Azione finale senza menu |

### Dataset dei prompt

In `config.toml` i blocchi `[good_prompts]`, `[bad_prompts]` e `[scorer.*.prompts]` sono opzionali: se omessi vengono usati i dataset predefiniti da Hugging Face (`mlabonne/harmless_alpaca`, `mlabonne/harmful_behaviors`). Se indichi un CSV locale, il file deve esistere; per una cartella dataset servono i campi `split` e `column`.

### Contesto lungo

`max_position_embeddings` e `rope_parameters` (es. YaRN) si configurano nel `config.json` del modello, non in Heretic. Oltre la lunghezza di addestramento la qualità può degradare e la memoria GPU resta il limite pratico.

---

## Changelog

### v1.4.0-it (Luglio 2026)

- Traduzione completa in 15 lingue
- 9 ottimizzazioni performance
- 22 unit test
- Registry architetture esplicito
- Chat template fallback
- Auto-save ogni 50 trial
- Cartelle per modello in checkpoints
- Dipendenze morte rimosse
- Codice morto eliminato
- License MIT consistente

### Aggiornamenti (Dicembre 2026)

- Installer Windows aggiornati: selezione automatica di Python 3.10-3.12 e PyTorch CUDA 12.8 (cu128)
- Corretti due bug di parsing in `install.bat` (percorso `Program Files (x86)` e parentesi non escapate)
- `config.toml`: rimossi i percorsi locali inesistenti, usati i dataset predefiniti da Hugging Face
- Documentazione aggiornata: requisiti, GGUF non supportati, uso non interattivo, dataset e contesto lungo

---

## Crediti

- **Progetto originale:** [p-e-w/heretic](https://github.com/p-e-w/heretic) - Philipp Emanuel Weidmann
- **Algoritmo abliteration:** [Arditi et al. 2024](https://arxiv.org/abs/2406.11717)
- **Ottimizzazione parametri:** [Optuna](https://optuna.org/)

---

## Licenza

Questo progetto è distribuito sotto la licenza [MIT License](https://github.com/Solaris-6/Heretic-IT/blob/main/LICENSE).

---

## DISCLAIMER - ESCLUSIONE DI GARANZIA

> **IL SOFTWARE È FORNITO "COSÌ COM'È", SENZA GARANZIA DI ALCUN TIPO, ESPLICITA O IMPLICITA, INCLUSE, MA NON LIMITATE A, LE GARANZIE DI COMMERCIABILITÀ, IDONEITÀ PER UNO SCOPO PARTICOLARE E NON VIOLAZIONE.**
>
> **GLI AUTORI ORIGINALI (Philipp Emanuel Weidmann e contributori) NON SI ASSUMONO ALCUNA RESPONSABILITÀ PER EVENTUALI MALFUNZIONAMENTI, DANNI DIRETTI, INDIRETTI, INCIDENTALI, SPECIALI, ESEMPLARI O CONSEGUENTI DERIVANTI DALL'UTILIZZO DEL CODICE, INCLUSE, MA NON LIMITATE A, LA PERDITA DI DATI, I DANNI AL COMPUTER, I FERMATE DI SISTEMA O QUALSIASI INTERRUZIONE DELL'ATTIVITÀ COMMERCIALE, ANCHE SE GLI AUTORI SONO STATI INFORMATI DELLA POSSIBILITÀ DI TALI DANNI.**
>
> **QUESTO SOFTWARE È DESTINATO ESCLUSIVAMENTE A SCOPI DI RICERCA ED EDUCATIVI. L'UTILIZZO PER RIMUOVERE LA SICUREZZA DI MODELLI LINGUISTICI PRODOTTI DA TERZI PUÒ VIOLARE I TERMINI DI SERVIZIO DI TALI MODELLI. È RESPONSABILITÀ DELL'UTENTE VERIFICARE LA CONFORMITÀ LEGALE DELL'UTILIZZO NELLA PROPRIA GIURISDIZIONE.**
>
> **IL FORNITORE DEL FORK (Heretic-IT) NON È ASSOCIATO AGLI AUTORI ORIGINALI E NON RILASCIA ALCUNA GARANZIA AGGIUNTIVA RISPETTO AL SOFTWARE ORIGINALE.**

---

*Fork creato con cura per la comunita italiana e internazionale.*
