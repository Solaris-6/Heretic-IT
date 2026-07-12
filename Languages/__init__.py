# SPDX-License-Identifier: MIT
"""
Sistema di localizzazione per Heretic GUI.
Rileva la lingua di sistema e carica la traduzione corrispondente.
"""

import locale
import os
from pathlib import Path

LANGUAGES_DIR = Path(__file__).parent

_language_cache: dict[str, str] | None = None
_current_lang: str = "en"


def _detect_system_language() -> str:
    """Rileva la lingua di sistema del sistema operativo."""
    try:
        lang_code, _ = locale.getdefaultlocale()
        if lang_code:
            return lang_code.split("_")[0].lower()
    except Exception:
        pass

    # Fallback: variabili d'ambiente
    for var in ("LANG", "LC_ALL", "LC_MESSAGES", "LANGUAGE"):
        val = os.environ.get(var, "")
        if val:
            return val.split("_")[0].split(".")[0].lower()[:2]

    return "en"


def get_language() -> str:
    """Restituisce il codice lingua corrente."""
    global _current_lang, _language_cache
    if _language_cache is None:
        _current_lang = _detect_system_language()
        _language_cache = _load_translations(_current_lang)
    return _current_lang


def set_language(lang: str):
    """Imposta manualmente la lingua e ricarica le traduzioni."""
    global _current_lang, _language_cache
    _current_lang = lang.lower()[:2]
    _language_cache = _load_translations(_current_lang)


def _load_translations(lang: str) -> dict[str, str]:
    """Carica le traduzioni dalla lingua specificata."""
    lang_file = LANGUAGES_DIR / f"{lang}.py"
    if not lang_file.exists():
        lang_file = LANGUAGES_DIR / "en.py"
        lang = "en"

    ns: dict = {}
    try:
        exec(compile(lang_file.read_text(encoding="utf-8"), str(lang_file), "exec"), ns)
    except Exception:
        return _default_english()

    return {k: v for k, v in ns.items() if k.isupper() and isinstance(v, str)}


def t(key: str, **kwargs) -> str:
    """Traduce una chiave nella lingua corrente, con supporto formattazione."""
    if _language_cache is None:
        get_language()
    val = _language_cache.get(key, key)
    if kwargs:
        try:
            val = val.format(**kwargs)
        except (KeyError, IndexError):
            pass
    return val


def _default_english() -> dict[str, str]:
    """Traduzioni di default in inglese."""
    return {
        "APP_TITLE": "Heretic - LLM Uncensoring",
        "TAB_HERETIC": "  Heretic  ",
        "TAB_CONVERT": "  Convert Model  ",
        "TAB_FORMATS": "  Supported Formats  ",
        "HERETIC_TITLE": "Heretic - Abliteration GUI",
        "HERETIC_SUBTITLE": "Remove censorship from language models automatically",
        "GROUP_MODEL": "Model",
        "RADIO_HF": "Hugging Face model:",
        "RADIO_LOCAL": "Local model:",
        "BROWSE": "Browse...",
        "EXAMPLE_LABEL": "e.g.: Qwen/Qwen2.5-7B-Instruct or user/custom-model",
        "GROUP_OPTIONS": "Options",
        "QUANTIZATION": "Quantization:",
        "DEVICE": "Device:",
        "TRIALS": "Trials:",
        "BTN_RUN": "  RUN HERETIC",
        "BTN_STOP": "  Stop",
        "BTN_SAVE": "  Save",
        "BTN_SETUP": "  Reinstall dependencies",
        "GROUP_OUTPUT": "Output",
        "STATUS_CHECKING": "Checking environment...",
        "STATUS_READY": "Ready",
        "STATUS_RUNNING": "Heretic running...",
        "STATUS_STOPPED": "Stopped",
        "STATUS_COMPLETED": "Completed",
        "STATUS_ERROR": "Error",
        "CONVERT_TITLE": "Model Conversion",
        "CONVERT_SUBTITLE": "Convert incompatible models to HuggingFace format for Heretic",
        "GROUP_SOURCE": "Source Model",
        "LABEL_MODEL_FILE": "Model file:",
        "LABEL_BASE_MODEL": "Base model (optional):",
        "GROUP_OUTPUT_DIR": "Output Folder",
        "LABEL_SAVE_IN": "Save in:",
        "GROUP_INFO": "Information",
        "LABEL_FORMAT": "Detected format:",
        "LABEL_CONVERTIBLE": "Convertible:",
        "BTN_CONVERT": "  CONVERT MODEL",
        "GROUP_CONV_OUTPUT": "Conversion Output",
        "FORMATS_TITLE": "Formats Supported by Heretic",
        "FORMATS_SUBTITLE": "Complete list of compatible formats and conversions",
        "GROUP_DIRECT": "Directly Supported Formats (no conversion)",
        "GROUP_CONV": "Convertible Formats (with tools)",
        "GROUP_UNSUP": "Unsupported Formats",
        "GROUP_REQ": "Mandatory Requirements for Heretic",
        "GROUP_NOTES": "Important Notes",
        "WARN_NO_MODEL": "Missing Model",
        "WARN_NO_MODEL_MSG": "Enter a Hugging Face model name\nor select a local folder.",
        "ERROR_INVALID_PATH": "Invalid Path",
        "ERROR_INVALID_PATH_MSG": "The model folder does not exist:",
        "ERROR_HERETIC_NOT_FOUND": "Heretic Not Found",
        "ERROR_HERETIC_NOT_MSG": "The heretic executable was not found.\nClick 'Reinstall dependencies' and try again.",
        "WARN_NO_FILE": "Missing File",
        "WARN_NO_FILE_MSG": "Select the model file to convert.",
        "ERROR_FILE_INVALID": "Invalid File",
        "ERROR_FILE_INVALID_MSG": "The file does not exist:",
        "WARN_NO_OUTPUT": "Missing Output",
        "WARN_NO_OUTPUT_MSG": "Select the output folder.",
        "INFO_COMPATIBLE": "Already Compatible",
        "INFO_COMPATIBLE_MSG": "This format is already supported by Heretic.\nNo conversion is necessary.",
        "WARN_NON_LLM": "Possible Non-LLM Model",
        "WARN_NON_LLM_MSG": "The selected file may NOT be a language model (LLM).\n\nHeretic works ONLY with:\n- LLaMA, Mistral, Qwen, Phi, GPT, DeepSeek\n- Other Transformers models\n\nIt does NOT work with:\n- RVC models (voice conversion)\n- Whisper models (speech recognition)\n- Image models\n\nDo you want to continue anyway?",
        "CONV_COMPLETE": "Conversion Complete",
        "CONV_COMPLETE_MSG": "Model converted successfully!\n\nPath: {path}\n\nYou can now use it with Heretic.",
        "CONV_FAILED": "Conversion Failed (code {code})",
        "CONV_ERR_BUILD": "Error",
        "CONV_ERR_BUILD_MSG": "Unable to build conversion command.\nFor .pth/.pt files, specify the base model.",
        "BTN_YES": "Yes",
        "BTN_NO": "No",
        "BTN_OK": "OK",
        "BTN_CANCEL": "Cancel",
        "STATUS_CREATING_VENV": "Creating virtual environment...",
        "STATUS_INSTALLING": "Installing dependencies (may take a while)...",
        "STATUS_REINSTALLING": "Reinstalling...",
        "LOG_VENV_MISSING": "Virtual environment not found. Creating...",
        "LOG_HERETIC_MISSING": "Heretic not installed in environment. Installing...",
        "LOG_ENV_READY": "Environment ready.",
        "LOG_VENV_CREATED": "Virtual environment created.",
        "LOG_INSTALLING_HERETIC": "Installing Heretic from {path}...",
        "LOG_INSTALL_SUCCESS": "Heretic installed successfully!",
        "LOG_INSTALL_ERROR": "Installation error:",
        "LOG_REINSTALL_START": "--- Reinstalling dependencies ---",
        "LOG_VENV_REMOVED": "Old .venv removed.",
        "LOG_TIMEOUT": "Timeout during installation. Try again.",
        "LOG_UNEXPECTED_ERROR": "Unexpected error: {error}",
        "LOG_CMD": "Command: {cmd}",
        "LOG_START_HERETIC": "--- Starting Heretic ---",
        "LOG_HERETIC_DONE": "--- Heretic completed successfully ---",
        "LOG_HERETIC_FAILED": "--- Heretic terminated with code {code} ---",
        "LOG_INTERRUPTING": "Interrupting...",
        "LOG_INTERRUPTED": "Process interrupted.",
        "LOG_NO_MODEL": "No model specified.",
        "LOG_SAVE_IN_PROGRESS": "Saving in progress: {dir}",
        "LOG_SAVE_QUEUED": "Process running. Save will occur at end of trial.",
        "LOG_SAVE_DIR": "Destination folder: {dir}",
        "LOG_SAVE_NO_PROC": "No active process. Manual save requires a running Heretic process.",
        "SAVE_DIR_FORMAT": "Destination folder: {dir}",
        # Formati
        "FMT_SAFETENSORS": "Recommended format, fast and secure",
        "FMT_PYTORCH": "Classic PyTorch format",
        "FMT_SHARDED": "Models split into multiple files",
        "FMT_GGUF": "Supported by Transformers v5+",
        "FMT_GGUF_CONV": "Transformers v5+ with dequantization",
        "FMT_GGML": "Deprecated - Convert to GGUF first",
        "FMT_PTH": "Training checkpoints",
        "FMT_TF": "TensorFlow/Keras models",
        "FMT_ONNX": "ONNX Runtime / Optimum",
        "FMT_GPTQ": "Inference only, not for abliteration",
        "FMT_AWQ": "Inference only",
        "FMT_EXL2": "ExLlamaV2 proprietary format",
        "FMT_LLAMACPP": "llama.cpp internal format",
        # Formati info tab
        "INF_DIRECT_TITLE": "Directly Supported Formats (no conversion)",
        "INF_CONV_TITLE": "Convertible Formats (with tools)",
        "INF_UNSUP_TITLE": "Unsupported Formats",
        "INF_REQ_TITLE": "Mandatory Requirements for Heretic",
        "INF_NOTES_TITLE": "Important Notes",
        "INF_NOTE_1": "GGUF files are dequantized to fp32 during loading",
        "INF_NOTE_2": "For .pth models ensure they contain the model state_dict",
        "INF_NOTE_3": "Quantized formats (GPTQ, AWQ) are not compatible with abliteration",
        "INF_NOTE_4": "Always use the official HuggingFace version when available",
        "INF_REQ_1": "config.json",
        "INF_REQ_2": "tokenizer.json (or tokenizer_config.json)",
        "INF_REQ_3": "Weight files (*.safetensors, *.bin, *.pth)",
    }


# Traduzioni disponibili
AVAILABLE_LANGUAGES = {
    "it": "Italiano",
    "en": "English",
    "es": "Espanol",
    "fr": "Francais",
    "de": "Deutsch",
    "pt": "Portugues",
    "pl": "Polski",
    "nl": "Nederlands",
    "ru": "Russkiy",
    "ja": "Nihongo",
    "ko": "Hangug-eo",
    "zh": "Zhongwen",
    "ar": "Arabiyya",
    "hi": "Hindi",
    "tr": "Turkce",
    "sv": "Svenska",
    "no": "Norsk",
    "da": "Dansk",
    "fi": "Suomi",
    "cs": "Cestina",
    "sk": "Slovencina",
    "hu": "Magyar",
    "ro": "Romana",
    "bg": "Balgarski",
    "hr": "Hrvatski",
    "sl": "Slovenscina",
    "uk": "Ukrainska",
    "el": "Ellinika",
    "th": "Thai",
    "vi": "Tieng Viet",
    "id": "Bahasa Indonesia",
    "ms": "Bahasa Melayu",
    "ca": "Catala",
    "eu": "Euskara",
    "gl": "Galego",
    "he": "Ivrit",
    "fa": "Farsi",
    "ur": "Urdu",
    "bn": "Bangla",
    "ta": "Tamil",
    "te": "Telugu",
    "ml": "Malayalam",
    "kn": "Kannada",
    "mr": "Marathi",
    "gu": "Gujarati",
    "pa": "Punjabi",
    "sw": "Kiswahili",
}
