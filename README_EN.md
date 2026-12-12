<img width="128" align="right" alt="Logo" src="https://github.com/user-attachments/assets/df5f2840-2f92-4991-aa57-252747d7182e" />

# Heretic IT - Automatic Censorship Removal for LLMs

[![GitHub](https://img.shields.io/badge/GitHub-181717?logo=github&style=for-the-badge)](https://github.com/Solaris-6/Heretic-IT)
[![Python 3.10-3.12](https://img.shields.io/badge/Python-3.10--3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![License MIT](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](https://github.com/Solaris-6/Heretic-IT/blob/main/LICENSE)

Optimized and Italian-localized fork of [Heretic](https://github.com/p-e-w/heretic) by Philipp Emanuel Weidmann.

> **Version:** 1.4.0-it | **Updated:** December 2026

---

## What is Heretic

Heretic is a tool that removes censorship (aka "safety alignment") from transformer-based language models without expensive post-training. It combines an advanced implementation of directional ablation, also known as "abliteration" ([Arditi et al. 2024](https://arxiv.org/abs/2406.11717)), with a TPE-based parameter optimizer powered by [Optuna](https://optuna.org/).

**Original repository:** https://github.com/p-e-w/heretic

---

## Features of This Fork

### Full Translation

| Language | Code | Status |
|----------|------|--------|
| Italiano | `it` | Complete |
| English | `en` | Complete |
| Espanol | `es` | Complete |
| Francais | `fr` | Complete |
| Deutsch | `de` | Complete |
| Portugues | `pt` | Complete |
| Polski | `pl` | Complete |
| Nederlands | `nl` | Complete |
| Russkiy | `ru` | Complete |
| Nihongo | `ja` | Complete |
| Zhongwen | `zh` | Complete |
| Hangug-eo | `ko` | Complete |
| Turkce | `tr` | Complete |
| Suomi | `fi` | Complete |
| Catala | `ca` | Complete |

The system automatically detects the system language at startup and loads the corresponding translation. You can change the language at any time via the dropdown menu in the GUI.

---

### Performance Optimizations

| # | Optimization | Estimated Impact |
|---|-------------|------------------|
| 1 | **Batch size starts from 4** instead of 1 | -2 forward passes at startup (~40% faster) |
| 2 | **Prefix check with 30 prompts** instead of 200 | 3.3x faster prefix detection |
| 3 | **dtype bfloat16 filter** for unsupported hardware | Avoids unnecessary load attempts |
| 4 | **Seed set once** in abliterate loop | Reduces repeated overhead |
| 5 | **KeywordRate compiled regex** | 44x faster keyword matching |
| 6 | **Lazy-import lm_eval** | -1-3s at startup |
| 7 | **Explicit architecture registry** | Clearer errors, no silent failures |
| 8 | **Chat template fallback** | Supports models without chat_template |
| 9 | **Auto-save every 50 trials** | Prevents progress loss on crash |

---

### Structural Improvements

| Change | Description |
|--------|-------------|
| **22 unit tests** | Tests for utils, system, model registry, config, scorers, license |
| **Clean dependencies** | Removed `immutabledict`, `langdetect` (never used) |
| **Dead code removed** | Eliminated `progress.py` and `handlers.py` (unused code) |
| **Per-model folders** | Checkpoints in `checkpoints/Heretic/<model>/` instead of flat |
| **Full config.toml** | 100 response tokens, batch 128, 2 scorers, local datasets |
| **MIT License** | Consistent MIT headers across all source files |

---

### Improvement Statistics

#### Performance Comparison (Estimated on RTX 3060)

| Phase | Original | This Fork | Improvement |
|-------|----------|-----------|-------------|
| Startup (module imports) | ~8-10s | ~5-7s | **-30-40%** |
| Batch size detection | ~10-15s | ~5-8s | **-40-50%** |
| Prefix detection | ~2-3s | ~0.5-1s | **-70-80%** |
| Keyword scoring per trial | ~1-2s | ~0.05-0.1s | **-95%** |
| Saving | manual | auto every 50 trials | **crash-safe** |

#### Source Code Comparison

| Metric | Original | This Fork | Difference |
|--------|----------|-----------|------------|
| Total lines | ~5908 | ~6100 | +192 |
| Python files | 13 | 13 | 0 |
| Files removed | - | 2 (progress.py, handlers.py) | -534 lines |
| Unit tests | 0 | 22 | +22 |
| Languages supported | 1 (English) | 15 | +14 |
| Optimizations | 0 | 9 | +9 |

---

### Project Structure

```
Heretic-IT/
├── .gitignore
├── LICENSE                     # MIT License
├── README.md                   # Italian README
├── README_EN.md                # This file
├── pyproject.toml              # Project configuration
├── config.toml                 # Heretic configuration
├── heretic_gui.py              # Graphical user interface
├── install.bat                 # Windows installer (CMD)
├── install.ps1                 # Windows installer (PowerShell)
├── avvia_gui.bat               # Quick GUI launcher
├── data/                       # Local datasets and prompts (optional, not versioned)
├── checkpoints/                # Run checkpoints and results (not versioned)
│
├── Languages/                  # Translation system
│   ├── __init__.py             # System language loader
│   ├── it.py, en.py, es.py    # 15 translation files
│   ├── fr.py, de.py, pt.py
│   ├── pl.py, nl.py, ru.py
│   ├── ja.py, zh.py, ko.py
│   └── tr.py, fi.py, ca.py
│
├── src/heretic/                # Translated Heretic source
│   ├── __init__.py
│   ├── main.py                 # Main entry point
│   ├── model.py                # Model loading and abliteration
│   ├── config.py               # Pydantic configuration
│   ├── evaluator.py            # Scorer evaluation
│   ├── analyzer.py             # Residual analysis
│   ├── plugin.py               # Plugin system
│   ├── reproduce.py            # Reproducibility
│   ├── scorer.py               # Base scorer class
│   ├── system.py               # System utilities
│   ├── utils.py                # Utility functions
│   └── scorers/                # Built-in scorers
│       ├── keyword_rate.py     # Keyword rate
│       └── kl_divergence.py    # KL divergence
│
└── tests/                      # Unit tests
    ├── test_core.py            # 22 tests
    ├── run_tests.py            # Integration tests
    └── (test models)
```

---

## Requirements

- **OS:** Windows 10/11, Linux, macOS
- **Python:** 3.10 - 3.12 (3.13/3.14 unsupported: PyTorch does not publish CUDA wheels for them)
- **GPU:** NVIDIA with CUDA 12.8 (installers use PyTorch cu128; RTX 3060 12GB or higher recommended)
- **RAM:** 16GB minimum (32GB recommended)
- **Disk:** ~40GB free (~7GB environment + 7-9B model in bf16 ~15-19GB)
- **Model:** Hugging Face format (`config.json` + safetensors weights + tokenizer). **GGUF files are not supported.**

---

## Installation

### Windows (automatic)

```batch
install.bat
```

### Windows (PowerShell)

```powershell
.\install.ps1
```

The Windows installers:

1. automatically look for a compatible Python (3.12, 3.11 or 3.10 - they do not use 3.13/3.14)
2. create the `.venv` virtual environment (an existing one with an unsupported version is recreated)
3. install PyTorch with CUDA 12.8 (`cu128`)
4. install Heretic with `pip install -e .` (dependencies come from `pyproject.toml`)

### Linux / macOS

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

### Launch GUI

```batch
avvia_gui.bat
```

Or:

```bash
python heretic_gui.py
```

### Launch CLI

```bash
heretic --model user/model-name --n-trials=200
```

---

## Usage

### Basic CLI

```bash
# Automatic abliteration
heretic --model google/gemma-3-12b-it

# With custom parameters
heretic --model user/my-model --n-trials=100 --batch-size=8

# With 4-bit quantization
heretic --model user/my-model --quantization=bnb_4bit
```

### Main Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--model` | (required) | HF model or local path |
| `--n-trials` | 200 | Number of optimization trials |
| `--batch-size` | auto | Batch size (auto-detected) |
| `--quantization` | none | Quantization (bnb_4bit) |
| `--device-map` | auto | Device (auto, cuda:0, cpu) |
| `--max-response-length` | 100 | Max tokens per response |

### Required model

Heretic loads models in Hugging Face format (`config.json`, safetensors weights, tokenizer). **GGUF** files (e.g. LM Studio folders) are not supported: if you only have a GGUF, download the original model from the Hub or convert it.

### Non-interactive usage (GUI or script)

When Heretic runs without an interactive console (e.g. launched from the GUI), every menu must be passed as a flag, otherwise you get `NoConsoleScreenBufferError`:

```powershell
heretic.exe --model F:\models\Qwen3.5-9B --quantization BNB_4BIT --n-trials 1 `
  --checkpoint-action restart --trial-index 0 --export-strategy ADAPTER --model-action save
```

| Flag | Values | Description |
|------|--------|-------------|
| `--checkpoint-action` | `continue`, `restart` | What to do if a previous run exists |
| `--trial-index` | integer | Trial to export (index in the Pareto front) |
| `--n-additional-trials` | integer | Additional trials when continuing a run |
| `--export-strategy` | `MERGE`, `ADAPTER` | Model export (prefer `ADAPTER` with 4-bit) |
| `--model-action` | `save`, `upload`, `chat`, `benchmark` | Final action without a menu |

### Prompt datasets

In `config.toml` the `[good_prompts]`, `[bad_prompts]` and `[scorer.*.prompts]` blocks are optional: when omitted, the default Hugging Face datasets are used (`mlabonne/harmless_alpaca`, `mlabonne/harmful_behaviors`). If you point to a local CSV, the file must exist; for a dataset directory the `split` and `column` fields are required.

### Long context

`max_position_embeddings` and `rope_parameters` (e.g. YaRN) are configured in the model's `config.json`, not in Heretic. Beyond the trained length quality may degrade and GPU memory remains the practical limit.

---

## Changelog

### v1.4.0-it (July 2026)

- Full translation in 15 languages
- 9 performance optimizations
- 22 unit tests
- Explicit architecture registry
- Chat template fallback
- Auto-save every 50 trials
- Per-model checkpoint folders
- Dead dependencies removed
- Dead code eliminated
- Consistent MIT license

### Updates (December 2026)

- Windows installers updated: automatic Python 3.10-3.12 selection and PyTorch CUDA 12.8 (cu128)
- Fixed two parsing bugs in `install.bat` (`Program Files (x86)` path and unescaped parentheses)
- `config.toml`: removed non-existent local paths, default Hugging Face datasets are used
- Documentation updated: requirements, unsupported GGUF, non-interactive usage, datasets and long context

---

## Credits

- **Original project:** [p-e-w/heretic](https://github.com/p-e-w/heretic) - Philipp Emanuel Weidmann
- **Abliteration algorithm:** [Arditi et al. 2024](https://arxiv.org/abs/2406.11717)
- **Parameter optimization:** [Optuna](https://optuna.org/)

---

## License

This project is distributed under the [MIT License](https://github.com/Solaris-6/Heretic-IT/blob/main/LICENSE).

---

## DISCLAIMER - WARRANTY EXCLUSION

> **THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING, BUT NOT LIMITED TO, THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NON-INFRINGEMENT.**
>
> **THE ORIGINAL AUTHORS (Philipp Emanuel Weidmann and contributors) SHALL NOT BE LIABLE FOR ANY MALFUNCTION, DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY OR CONSEQUENTIAL DAMAGES ARISING FROM THE USE OF THE SOFTWARE, INCLUDING, BUT NOT LIMITED TO, LOSS OF DATA, COMPUTER DAMAGE, SYSTEM FAILURES OR ANY INTERRUPTION OF COMMERCIAL ACTIVITY, EVEN IF THE AUTHORS HAVE BEEN INFORMED OF THE POSSIBILITY OF SUCH DAMAGES.**
>
> **THIS SOFTWARE IS INTENDED EXCLUSIVELY FOR RESEARCH AND EDUCATIONAL PURPOSES. REMOVING THE SAFETY OF LANGUAGE MODELS PRODUCED BY THIRD PARTIES MAY VIOLATE THE TERMS OF SERVICE OF SUCH MODELLI. IT IS THE USER'S RESPONSIBILITY TO VERIFY LEGAL COMPLIANCE IN THEIR JURISDICTION.**
>
> **THE FORK PROVIDER (Heretic-IT) IS NOT AFFILIATED WITH THE ORIGINAL AUTHORS AND DOES NOT PROVIDE ANY ADDITIONAL WARRANTY BEYOND THE ORIGINAL SOFTWARE.**

---

*Fork created with care for the Italian and international community.*
