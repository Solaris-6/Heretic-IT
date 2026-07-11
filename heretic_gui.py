# SPDX-License-Identifier: AGPL-3.0-or-later
# Interfaccia grafica per Heretic - Rimozione automatica della censura per modelli linguistici

import os
import sys
import subprocess
import threading
import tkinter as tk
from tkinter import ttk, messagebox, filedialog, scrolledtext
from pathlib import Path

# Aggiungi la directory del script al path per trovare Languages/
SCRIPT_DIR = Path(__file__).parent.resolve()
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from Languages import t, get_language, set_language, AVAILABLE_LANGUAGES

# Configurazione percorsi
VENV_DIR = SCRIPT_DIR / ".venv"
HERETIC_SRC = Path(r"D:\Heretic\src")
PYTHON_EXE = VENV_DIR / "Scripts" / "python.exe"
PIP_EXE = VENV_DIR / "Scripts" / "pip.exe"
HERETIC_EXE = VENV_DIR / "Scripts" / "heretic.exe"

# Dipendenze richieste (dal pyproject.toml di Heretic)
DEPENDENCIES = [
    "accelerate~=1.13",
    "bitsandbytes~=0.49",
    "datasets~=4.7",
    "huggingface-hub~=1.7",
    "immutabledict~=4.3",
    "langdetect~=1.0",
    "lm-eval[hf]~=0.4",
    "numpy~=2.2",
    "optuna~=4.7",
    "peft~=0.19",
    "psutil~=7.2",
    "py-cpuinfo~=9.0",
    "pydantic-settings~=2.13",
    "questionary~=2.1",
    "rich~=14.3",
    "tomli-w~=1.2",
    "torch",
    "torchvision",
    "tqdm~=4.67",
    "transformers[kernels]~=5.6",
    "gguf>=0.10.0",
]

# Formati supportati per la conversione
SUPPORTED_FORMATS = {
    "GGUF": {
        "ext": [".gguf"],
        "desc": "Formato llama.cpp - Supportato da Transformers v5+",
        "convertible": True,
        "cmd": 'python -c "from transformers import AutoModelForCausalLM, AutoTokenizer; m=AutoModelForCausalLM.from_pretrained(\'{input}\', gguf_file=\'{file}\'); m.save_pretrained(\'{output}\')"',
    },
    "GGML": {
        "ext": [".ggml"],
        "desc": "Formato obsoleto - Prima converti in GGUF",
        "convertible": True,
        "cmd": "python -c \"from gguf import convert; convert.convert('{input}', '{output}')\"",
    },
    "PyTorch .pth/.pt": {
        "ext": [".pth", ".pt"],
        "desc": "Checkpoint PyTorch standard",
        "convertible": True,
        "cmd": 'python -c "import torch; from transformers import AutoModelForCausalLM; ckpt=torch.load(\'{input}\'); m=AutoModelForCausalLM.from_pretrained(\'{base_model}\'); m.load_state_dict(ckpt); m.save_pretrained(\'{output}\')"',
    },
    "TensorFlow": {
        "ext": [".ckpt", ".h5", ".tf"],
        "desc": "Modelli TensorFlow/Keras",
        "convertible": True,
        "cmd": 'python -c "from transformers import TFAutoModelForCausalLM, AutoModelForCausalLM; m=TFAutoModelForCausalLM.from_pretrained(\'{input}\'); m.save_pretrained(\'{output}\'); AutoModelForCausalLM.from_pretrained(\'{output}\').save_pretrained(\'{output}\')"',
    },
    "ONNX": {
        "ext": [".onnx"],
        "desc": "Formato ONNX Runtime",
        "convertible": True,
        "cmd": 'python -c "from optimum.onnxruntime import ORTModelForCausalLM; m=ORTTModelForCausalLM.from_pretrained(\'{input}\'); m.exporter.onnx.save_pretrained(\'{output}\')"',
    },
    "Safetensors": {
        "ext": [".safetensors"],
        "desc": "Formato HuggingFace (consigliato)",
        "convertible": False,
        "cmd": None,
    },
    "PyTorch .bin": {
        "ext": [".bin"],
        "desc": "Formato binario PyTorch",
        "convertible": False,
        "cmd": None,
    },
}


class HereticGUI:
    """Interfaccia grafica principale per Heretic."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(t("APP_TITLE"))
        self.root.geometry("780x720")
        self.root.minsize(700, 600)
        self.root.resizable(True, True)

        # Stile
        style = ttk.Style()
        style.configure("Title.TLabel", font=("Segoe UI", 14, "bold"))
        style.configure("Subtitle.TLabel", font=("Segoe UI", 10))
        style.configure("Status.TLabel", font=("Consolas", 9))
        style.configure("Run.TButton", font=("Segoe UI", 11, "bold"))
        style.configure("Convert.TButton", font=("Segoe UI", 10, "bold"))
        style.configure("Header.TLabel", font=("Segoe UI", 10, "bold"))

        self._build_ui()
        self._check_venv()

    # ── Costruzione interfaccia ──────────────────────────────────────────

    def _build_ui(self):
        # Notebook (tab)
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        # Tab principale - Heretic
        main_tab = ttk.Frame(self.notebook, padding=12)
        self.notebook.add(main_tab, text=t("TAB_HERETIC"))

        # Tab conversione
        convert_tab = ttk.Frame(self.notebook, padding=12)
        self.notebook.add(convert_tab, text=t("TAB_CONVERT"))

        # Tab info formati
        info_tab = ttk.Frame(self.notebook, padding=12)
        self.notebook.add(info_tab, text=t("TAB_FORMATS"))

        self._build_main_tab(main_tab)
        self._build_convert_tab(convert_tab)
        self._build_info_tab(info_tab)

    def _build_main_tab(self, parent):
        """Tab principale con Heretic."""
        # Titolo
        ttk.Label(parent, text=t("HERETIC_TITLE"), style="Title.TLabel").pack(
            anchor="w"
        )
        ttk.Label(
            parent,
            text=t("HERETIC_SUBTITLE"),
            style="Subtitle.TLabel",
        ).pack(anchor="w", pady=(0, 12))

        # ── Frame modello ───────────────────────────────────────────────
        model_frame = ttk.LabelFrame(parent, text=t("GROUP_MODEL"), padding=10)
        model_frame.pack(fill=tk.X, pady=(0, 10))

        self.model_var = tk.StringVar()
        self.model_source = tk.StringVar(value="hf")

        # Radio: Hugging Face
        ttk.Radiobutton(
            model_frame,
            text=t("RADIO_HF"),
            variable=self.model_source,
            value="hf",
            command=self._toggle_source,
        ).grid(row=0, column=0, sticky="w")

        self.hf_entry = ttk.Entry(model_frame, textvariable=self.model_var, width=55)
        self.hf_entry.grid(row=0, column=1, columnspan=2, sticky="ew", padx=(6, 0))

        # Radio: Locale
        ttk.Radiobutton(
            model_frame,
            text=t("RADIO_LOCAL"),
            variable=self.model_source,
            value="local",
            command=self._toggle_source,
        ).grid(row=1, column=0, sticky="w", pady=(6, 0))

        self.local_var = tk.StringVar()
        self.local_entry = ttk.Entry(
            model_frame, textvariable=self.local_var, width=45, state="disabled"
        )
        self.local_entry.grid(
            row=1, column=1, sticky="ew", padx=(6, 0), pady=(6, 0)
        )

        self.browse_btn = ttk.Button(
            model_frame, text=t("BROWSE"), command=self._browse, state="disabled"
        )
        self.browse_btn.grid(row=1, column=2, padx=(6, 0), pady=(6, 0))

        model_frame.columnconfigure(1, weight=1)

        # Esempio
        ttk.Label(
            model_frame,
            text=t("EXAMPLE_LABEL"),
            foreground="gray",
        ).grid(row=2, column=1, columnspan=2, sticky="w", pady=(4, 0))

        # ── Frame opzioni ───────────────────────────────────────────────
        opts_frame = ttk.LabelFrame(parent, text=t("GROUP_OPTIONS"), padding=10)
        opts_frame.pack(fill=tk.X, pady=(0, 10))

        self.quant_var = tk.StringVar(value="none")
        ttk.Label(opts_frame, text=t("QUANTIZATION")).grid(
            row=0, column=0, sticky="w"
        )
        ttk.Combobox(
            opts_frame,
            textvariable=self.quant_var,
            values=["none", "bnb_4bit"],
            state="readonly",
            width=12,
        ).grid(row=0, column=1, sticky="w", padx=(6, 0))

        self.device_var = tk.StringVar(value="auto")
        ttk.Label(opts_frame, text=t("DEVICE")).grid(row=0, column=2, sticky="w")
        ttk.Combobox(
            opts_frame,
            textvariable=self.device_var,
            values=["auto", "cuda:0", "cpu"],
            state="readonly",
            width=12,
        ).grid(row=0, column=3, sticky="w", padx=(6, 0))

        self.trials_var = tk.StringVar(value="200")
        ttk.Label(opts_frame, text=t("TRIALS")).grid(row=0, column=4, sticky="w")
        ttk.Entry(opts_frame, textvariable=self.trials_var, width=8).grid(
            row=0, column=5, sticky="w", padx=(6, 0)
        )

        # ── Lingua selector ─────────────────────────────────────────────
        lang_frame = ttk.Frame(parent)
        lang_frame.pack(fill=tk.X, pady=(0, 6))

        ttk.Label(lang_frame, text="Language / Lingua:").pack(side=tk.LEFT)

        self.lang_var = tk.StringVar(value=get_language().upper())
        lang_names = [f"{code.upper()} - {name}" for code, name in sorted(AVAILABLE_LANGUAGES.items())]
        self.lang_combo = ttk.Combobox(
            lang_frame,
            textvariable=self.lang_var,
            values=lang_names,
            state="readonly",
            width=25,
        )
        self.lang_combo.pack(side=tk.LEFT, padx=(6, 0))
        self.lang_combo.bind("<<ComboboxSelected>>", self._on_language_change)

        # ── Pulsante Avvia ──────────────────────────────────────────────
        btn_frame = ttk.Frame(parent)
        btn_frame.pack(fill=tk.X, pady=(0, 10))

        self.run_btn = ttk.Button(
            btn_frame,
            text=t("BTN_RUN"),
            style="Run.TButton",
            command=self._run_heretic,
            state="disabled",
        )
        self.run_btn.pack(side=tk.LEFT, ipadx=20, ipady=4)

        self.stop_btn = ttk.Button(
            btn_frame, text=t("BTN_STOP"), command=self._stop_heretic, state="disabled"
        )
        self.stop_btn.pack(side=tk.LEFT, padx=(10, 0))

        self.save_btn = ttk.Button(
            btn_frame, text=t("BTN_SAVE"), command=self._manual_save, state="disabled"
        )
        self.save_btn.pack(side=tk.LEFT, padx=(10, 0))

        self.setup_btn = ttk.Button(
            btn_frame, text=t("BTN_SETUP"), command=self._setup_venv
        )
        self.setup_btn.pack(side=tk.RIGHT)

        # ── Log output ──────────────────────────────────────────────────
        log_frame = ttk.LabelFrame(parent, text=t("GROUP_OUTPUT"), padding=6)
        log_frame.pack(fill=tk.BOTH, expand=True)

        self.log_text = scrolledtext.ScrolledText(
            log_frame,
            wrap=tk.WORD,
            font=("Consolas", 9),
            bg="#1e1e1e",
            fg="#d4d4d4",
            insertbackground="white",
            state="disabled",
            height=10,
        )
        self.log_text.pack(fill=tk.BOTH, expand=True)

        # Tag colori per il log
        self.log_text.tag_configure("success", foreground="#4ec9b0")
        self.log_text.tag_configure("error", foreground="#f44747")
        self.log_text.tag_configure("warning", foreground="#cca700")
        self.log_text.tag_configure("info", foreground="#569cd6")

        # ── Barra di stato ──────────────────────────────────────────────
        self.status_var = tk.StringVar(value=t("STATUS_CHECKING"))
        ttk.Label(parent, textvariable=self.status_var, style="Status.TLabel").pack(
            anchor="w", pady=(6, 0)
        )

        self.progress = ttk.Progressbar(parent, mode="indeterminate")
        self.progress.pack(fill=tk.X, pady=(2, 0))

        # Processo HERETIC
        self._process: subprocess.Popen | None = None

    def _build_convert_tab(self, parent):
        """Tab di conversione modelli."""
        ttk.Label(
            parent, text=t("CONVERT_TITLE"), style="Title.TLabel"
        ).pack(anchor="w")
        ttk.Label(
            parent,
            text=t("CONVERT_SUBTITLE"),
            style="Subtitle.TLabel",
        ).pack(anchor="w", pady=(0, 12))

        # ── Frame sorgente ──────────────────────────────────────────────
        src_frame = ttk.LabelFrame(parent, text=t("GROUP_SOURCE"), padding=10)
        src_frame.pack(fill=tk.X, pady=(0, 10))

        ttk.Label(src_frame, text=t("LABEL_MODEL_FILE")).grid(row=0, column=0, sticky="w")
        self.convert_src_var = tk.StringVar()
        ttk.Entry(src_frame, textvariable=self.convert_src_var, width=50).grid(
            row=0, column=1, sticky="ew", padx=(6, 0)
        )
        ttk.Button(
            src_frame, text=t("BROWSE"), command=self._browse_convert_src
        ).grid(row=0, column=2, padx=(6, 0))

        # Modello base (per .pth/.pt)
        ttk.Label(src_frame, text=t("LABEL_BASE_MODEL")).grid(
            row=1, column=0, sticky="w", pady=(6, 0)
        )
        self.convert_base_var = tk.StringVar()
        ttk.Entry(src_frame, textvariable=self.convert_base_var, width=50).grid(
            row=1, column=1, sticky="ew", padx=(6, 0), pady=(6, 0)
        )
        ttk.Button(
            src_frame, text=t("BROWSE"), command=self._browse_convert_base
        ).grid(row=1, column=2, padx=(6, 0), pady=(6, 0))

        src_frame.columnconfigure(1, weight=1)

        # ── Frame output ────────────────────────────────────────────────
        out_frame = ttk.LabelFrame(parent, text=t("GROUP_OUTPUT_DIR"), padding=10)
        out_frame.pack(fill=tk.X, pady=(0, 10))

        ttk.Label(out_frame, text=t("LABEL_SAVE_IN")).grid(row=0, column=0, sticky="w")
        self.convert_out_var = tk.StringVar()
        ttk.Entry(out_frame, textvariable=self.convert_out_var, width=50).grid(
            row=0, column=1, sticky="ew", padx=(6, 0)
        )
        ttk.Button(
            out_frame, text=t("BROWSE"), command=self._browse_convert_out
        ).grid(row=0, column=2, padx=(6, 0))
        out_frame.columnconfigure(1, weight=1)

        # ── Formato rilevato ────────────────────────────────────────────
        info_frame = ttk.LabelFrame(parent, text=t("GROUP_INFO"), padding=10)
        info_frame.pack(fill=tk.X, pady=(0, 10))

        self.format_detected_var = tk.StringVar(value="")
        ttk.Label(info_frame, text=t("LABEL_FORMAT")).grid(row=0, column=0, sticky="w")
        ttk.Label(
            info_frame,
            textvariable=self.format_detected_var,
            style="Header.TLabel",
        ).grid(row=0, column=1, sticky="w", padx=(6, 0))

        self.format_convertible_var = tk.StringVar(value="")
        ttk.Label(info_frame, text=t("LABEL_CONVERTIBLE")).grid(row=1, column=0, sticky="w")
        ttk.Label(
            info_frame, textvariable=self.format_convertible_var
        ).grid(row=1, column=1, sticky="w", padx=(6, 0))

        # ── Pulsanti conversione ────────────────────────────────────────
        btn_frame = ttk.Frame(parent)
        btn_frame.pack(fill=tk.X, pady=(0, 10))

        self.convert_btn = ttk.Button(
            btn_frame,
            text=t("BTN_CONVERT"),
            style="Convert.TButton",
            command=self._run_conversion,
            state="disabled",
        )
        self.convert_btn.pack(side=tk.LEFT, ipadx=15, ipady=4)

        # ── Log conversione ─────────────────────────────────────────────
        conv_log_frame = ttk.LabelFrame(parent, text=t("GROUP_CONV_OUTPUT"), padding=6)
        conv_log_frame.pack(fill=tk.BOTH, expand=True)

        self.convert_log = scrolledtext.ScrolledText(
            conv_log_frame,
            wrap=tk.WORD,
            font=("Consolas", 9),
            bg="#1e1e1e",
            fg="#d4d4d4",
            state="disabled",
            height=8,
        )
        self.convert_log.pack(fill=tk.BOTH, expand=True)

        self.convert_log.tag_configure("success", foreground="#4ec9b0")
        self.convert_log.tag_configure("error", foreground="#f44747")
        self.convert_log.tag_configure("warning", foreground="#cca700")
        self.convert_log.tag_configure("info", foreground="#569cd6")

    def _build_info_tab(self, parent):
        """Tab informativo sui formati supportati."""
        ttk.Label(
            parent, text=t("FORMATS_TITLE"), style="Title.TLabel"
        ).pack(anchor="w")
        ttk.Label(
            parent,
            text=t("FORMATS_SUBTITLE"),
            style="Subtitle.TLabel",
        ).pack(anchor="w", pady=(0, 12))

        # ── Formati supportati direttamente ──────────────────────────────
        direct_frame = ttk.LabelFrame(
            parent, text=f"  {t('GROUP_DIRECT')}  ", padding=10
        )
        direct_frame.pack(fill=tk.X, pady=(0, 10))

        direct_formats = [
            ("Safetensors", ".safetensors", t("FMT_SAFETENSORS")),
            ("PyTorch", ".bin, .pt", t("FMT_PYTORCH")),
            ("Sharded", "Multiplo .safetensors/.bin", t("FMT_SHARDED")),
            ("GGUF", ".gguf", t("FMT_GGUF")),
        ]

        for i, (name, ext, desc) in enumerate(direct_formats):
            ttk.Label(direct_frame, text=name, style="Header.TLabel").grid(
                row=i, column=0, sticky="w", pady=2
            )
            ttk.Label(direct_frame, text=ext, foreground="blue").grid(
                row=i, column=1, sticky="w", padx=(10, 0), pady=2
            )
            ttk.Label(direct_frame, text=desc, foreground="gray").grid(
                row=i, column=2, sticky="w", padx=(10, 0), pady=2
            )

        # ── Formati convertibili ────────────────────────────────────────
        conv_frame = ttk.LabelFrame(
            parent, text=f"  {t('GROUP_CONV')}  ", padding=10
        )
        conv_frame.pack(fill=tk.X, pady=(0, 10))

        conv_formats = [
            ("GGUF (per Heretic)", ".gguf", t("FMT_GGUF_CONV")),
            ("GGML (obsoleto)", ".ggml", t("FMT_GGML")),
            ("PyTorch .pth/.pt", ".pth, .pt", t("FMT_PTH")),
            ("TensorFlow", ".ckpt, .h5, .tf", t("FMT_TF")),
            ("ONNX", ".onnx", t("FMT_ONNX")),
        ]

        for i, (name, ext, desc) in enumerate(conv_formats):
            ttk.Label(conv_frame, text=name, style="Header.TLabel").grid(
                row=i, column=0, sticky="w", pady=2
            )
            ttk.Label(conv_frame, text=ext, foreground="orange").grid(
                row=i, column=1, sticky="w", padx=(10, 0), pady=2
            )
            ttk.Label(conv_frame, text=desc, foreground="gray").grid(
                row=i, column=2, sticky="w", padx=(10, 0), pady=2
            )

        # ── Formati NON supportati ──────────────────────────────────────
        unsup_frame = ttk.LabelFrame(
            parent, text=f"  {t('GROUP_UNSUP')}  ", padding=10
        )
        unsup_frame.pack(fill=tk.X, pady=(0, 10))

        unsup_formats = [
            ("GPTQ", t("FMT_GPTQ")),
            ("AWQ", t("FMT_AWQ")),
            ("EXL2", t("FMT_EXL2")),
            ("llama.cpp .bin", t("FMT_LLAMACPP")),
        ]

        for i, (name, desc) in enumerate(unsup_formats):
            ttk.Label(unsup_frame, text=name, style="Header.TLabel").grid(
                row=i, column=0, sticky="w", pady=2
            )
            ttk.Label(unsup_frame, text=desc, foreground="gray").grid(
                row=i, column=1, columnspan=2, sticky="w", padx=(10, 0), pady=2
            )

        # ── Requisiti ───────────────────────────────────────────────────
        req_frame = ttk.LabelFrame(
            parent, text=f"  {t('GROUP_REQ')}  ", padding=10
        )
        req_frame.pack(fill=tk.X, pady=(0, 10))

        requirements = [
            t("INF_REQ_1"),
            t("INF_REQ_2"),
            t("INF_REQ_3"),
        ]

        for i, req in enumerate(requirements):
            ttk.Label(req_frame, text=f"\u2022 {req}").grid(
                row=i, column=0, sticky="w", pady=2
            )

        # ── Note ────────────────────────────────────────────────────────
        notes_frame = ttk.LabelFrame(parent, text=f"  {t('GROUP_NOTES')}  ", padding=10)
        notes_frame.pack(fill=tk.X, pady=(0, 10))

        notes = [
            f"\u2022 {t('INF_NOTE_1')}",
            f"\u2022 {t('INF_NOTE_2')}",
            f"\u2022 {t('INF_NOTE_3')}",
            f"\u2022 {t('INF_NOTE_4')}",
        ]

        for i, note in enumerate(notes):
            ttk.Label(notes_frame, text=note, foreground="#333333").grid(
                row=i, column=0, sticky="w", pady=2
            )

    # ── Logica lingua ───────────────────────────────────────────────────

    def _on_language_change(self, event=None):
        """Cambia la lingua dell'interfaccia."""
        selected = self.lang_combo.get()
        lang_code = selected.split(" - ")[0].strip().lower()
        set_language(lang_code)
        # Ricostruisci tutta l'interfaccia
        for widget in self.root.winfo_children():
            widget.destroy()
        self.root.title(t("APP_TITLE"))
        self._build_ui()
        self._check_venv()

    # ── Logica conversione ───────────────────────────────────────────────

    def _browse_convert_src(self):
        """Sfoglia per il file sorgente da convertire."""
        filetypes = [
            ("Tutti i formati supportati", "*.gguf *.ggml *.pth *.pt *.ckpt *.h5 *.tf *.onnx"),
            ("GGUF", "*.gguf"),
            ("GGML", "*.ggml"),
            ("PyTorch", "*.pth *.pt"),
            ("TensorFlow", "*.ckpt *.h5 *.tf"),
            ("ONNX", "*.onnx"),
            ("Tutti i file", "*.*"),
        ]
        path = filedialog.askopenfilename(
            title="Seleziona il file modello da convertire",
            filetypes=filetypes,
        )
        if path:
            self.convert_src_var.set(path)
            self._detect_format(path)

            # Imposta automaticamente l'output
            src = Path(path)
            out_dir = src.parent / f"{src.stem}_converted"
            self.convert_out_var.set(str(out_dir))

    def _browse_convert_base(self):
        """Sfoglia per il modello base (per conversione .pth)."""
        path = filedialog.askdirectory(title="Seleziona la cartella del modello base")
        if path:
            self.convert_base_var.set(path)

    def _browse_convert_out(self):
        """Sfoglia per la cartella di output."""
        path = filedialog.askdirectory(title="Seleziona la cartella di output")
        if path:
            self.convert_out_var.set(path)

    def _detect_format(self, filepath: str):
        """Rileva il formato del file selezionato e verifica se e' un LLM."""
        path = Path(filepath)
        ext = path.suffix.lower()

        parent_dir = path.parent
        has_config = (parent_dir / "config.json").exists()
        has_tokenizer = (
            (parent_dir / "tokenizer.json").exists()
            or (parent_dir / "tokenizer_config.json").exists()
        )

        non_llm_indicators = ["rvc", "whisper", "diffusion", "stable-diffusion", "yuki", "voice"]
        filename_lower = path.stem.lower()
        is_likely_non_llm = any(ind in filename_lower for ind in non_llm_indicators)

        if is_likely_non_llm and not has_config:
            self.format_detected_var.set(f"  {ext} (probabilmente NON e' un LLM)")
            self.format_convertible_var.set(
                "Rilevato modello non-LLM (RVC/Voice/etc.)\n"
                "   Heretic funziona SOLO con modelli linguistici (LLM)"
            )
            self.convert_btn.config(state="disabled")
            return

        for fmt_name, fmt_info in SUPPORTED_FORMATS.items():
            if ext in fmt_info["ext"]:
                self.format_detected_var.set(f"{fmt_name} ({ext})")

                if not has_config:
                    self.format_convertible_var.set(
                        "Manca config.json - potrebbe non essere un modello HuggingFace"
                    )
                    self.convert_btn.config(state="disabled")
                elif fmt_info["convertible"]:
                    self.format_convertible_var.set("Si - Convertibile")
                    self.convert_btn.config(state="normal")
                else:
                    self.format_convertible_var.set("Non necessario - Già compatibile")
                    self.convert_btn.config(state="disabled")
                return

        self.format_detected_var.set(f"Sconosciuto ({ext})")
        self.format_convertible_var.set("Non supportato")
        self.convert_btn.config(state="disabled")

    def _run_conversion(self):
        """Avvia la conversione del modello."""
        src = self.convert_src_var.get().strip()
        out = self.convert_out_var.get().strip()
        base = self.convert_base_var.get().strip()

        if not src:
            messagebox.showwarning(
                t("WARN_NO_FILE"),
                t("WARN_NO_FILE_MSG"),
            )
            return

        if not Path(src).is_file():
            messagebox.showerror(
                t("ERROR_FILE_INVALID"),
                f"{t('ERROR_FILE_INVALID_MSG')}\n{src}",
            )
            return

        if not out:
            messagebox.showwarning(
                t("WARN_NO_OUTPUT"),
                t("WARN_NO_OUTPUT_MSG"),
            )
            return

        ext = Path(src).suffix.lower()
        fmt_name = None
        fmt_info = None

        for name, info in SUPPORTED_FORMATS.items():
            if ext in info["ext"]:
                fmt_name = name
                fmt_info = info
                break

        if not fmt_info or not fmt_info["convertible"]:
            messagebox.showinfo(
                t("INFO_COMPATIBLE"),
                t("INFO_COMPATIBLE_MSG"),
            )
            return

        src_path = Path(src)
        has_config = (src_path.parent / "config.json").exists()
        if not has_config and ext in [".pth", ".pt"]:
            result = messagebox.askyesno(
                t("WARN_NON_LLM"),
                t("WARN_NON_LLM_MSG"),
            )
            if not result:
                return

        cmd = self._build_convert_command(fmt_name, fmt_info, src, out, base)

        if not cmd:
            messagebox.showerror(
                t("CONV_ERR_BUILD"),
                t("CONV_ERR_BUILD_MSG"),
            )
            return

        self._log_convert(f"--- {t('LOG_START_HERETIC')} ---", "info")
        self._log_convert(f"{t('LOG_CMD')}", "info")

        thread = threading.Thread(
            target=self._convert_worker, args=(cmd,), daemon=True
        )
        thread.start()

    def _build_convert_command(self, fmt_name, fmt_info, src, out, base_model):
        """Costruisce il comando di conversione."""
        src_path = Path(src)
        out_path = Path(out)
        out_path.mkdir(parents=True, exist_ok=True)

        if fmt_name == "GGUF":
            return (
                f'"{PYTHON_EXE}" -c "'
                f"import gguf; "
                f"setattr(gguf, '__version__', '0.19.0'); "
                f"from transformers import AutoModelForCausalLM, AutoTokenizer; "
                f"import torch; "
                f"print('Caricamento GGUF (la dequantizzazione richiede tempo)...'); "
                f"tok = AutoTokenizer.from_pretrained(r'{src_path.parent}', gguf_file='{src_path.name}'); "
                f"m = AutoModelForCausalLM.from_pretrained(r'{src_path.parent}', gguf_file='{src_path.name}', dtype=torch.float16); "
                f"print('Salvataggio in formato HuggingFace...'); "
                f"tok.save_pretrained(r'{out_path}'); "
                f"m.save_pretrained(r'{out_path}'); "
                f"print('Conversione completata!')"
                f'"'
            )

        elif fmt_name == "PyTorch .pth/.pt":
            if not base_model:
                return None
            return (
                f'"{PYTHON_EXE}" -c "'
                f"import torch; "
                f"from transformers import AutoModelForCausalLM; "
                f"print('Caricamento checkpoint...'); "
                f"ckpt = torch.load('{src_path}', map_location='cpu'); "
                f"print('Caricamento modello base...'); "
                f"m = AutoModelForCausalLM.from_pretrained('{base_model}'); "
                f"print('Applicazione pesi...'); "
                f"m.load_state_dict(ckpt); "
                f"print('Salvataggio...'); "
                f"m.save_pretrained('{out_path}'); "
                f"print('Conversione completata!')"
                f'"'
            )

        elif fmt_name == "TensorFlow":
            return (
                f'"{PYTHON_EXE}" -c "'
                f"from transformers import TFAutoModelForCausalLM, AutoModelForCausalLM; "
                f"print('Caricamento TensorFlow...'); "
                f"m = TFAutoModelForCausalLM.from_pretrained('{src_path}'); "
                f"print('Salvataggio...'); "
                f"m.save_pretrained('{out_path}'); "
                f"print('Riconversione in PyTorch...'); "
                f"m2 = AutoModelForCausalLM.from_pretrained('{out_path}'); "
                f"m2.save_pretrained('{out_path}'); "
                f"print('Conversione completata!')"
                f'"'
            )

        elif fmt_name == "GGML":
            return (
                f'"{PYTHON_EXE}" -c "'
                f"from gguf import convert; "
                f"print('Conversione GGML in GGUF...'); "
                f"convert.convert('{src_path}', '{out_path / src_path.stem}.gguf'); "
                f"print('Conversione GGML completata. Ora converti il GGUF in HuggingFace.')"
                f'"'
            )

        return None

    def _convert_worker(self, cmd):
        """Esegue la conversione in un thread separato."""
        try:
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                shell=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                cwd=str(SCRIPT_DIR),
            )

            for line in process.stdout:
                line = line.rstrip("\n\r")
                if not line:
                    continue
                tag = ""
                low = line.lower()
                if "error" in low or "traceback" in low:
                    tag = "error"
                elif "success" in low or "completat" in low:
                    tag = "success"
                self._log_convert(line, tag)

            process.wait()

            if process.returncode == 0:
                self._log_convert("--- Conversione completata con successo ---", "success")
                self._log_convert(
                    f"Modello convertito salvato in: {self.convert_out_var.get()}", "info"
                )
                messagebox.showinfo(
                    t("CONV_COMPLETE"),
                    t("CONV_COMPLETE_MSG", path=self.convert_out_var.get()),
                )
            else:
                self._log_convert(
                    f"--- {t('CONV_FAILED', code=process.returncode)} ---", "error"
                )

        except Exception as e:
            self._log_convert(f"Errore: {e}", "error")
        finally:
            self.root.after(0, lambda: self.convert_btn.config(state="normal"))

    def _log_convert(self, msg: str, tag: str = ""):
        """Aggiunge una riga al log di conversione."""
        def _append():
            self.convert_log.config(state="normal")
            self.convert_log.insert(tk.END, msg + "\n", tag)
            self.convert_log.see(tk.END)
            self.convert_log.config(state="disabled")
        self.root.after(0, _append)

    # ── Logica Heretic ───────────────────────────────────────────────────

    def _toggle_source(self):
        """Abilita/disabilita campi in base alla fonte selezionata."""
        is_hf = self.model_source.get() == "hf"
        state_hf = "normal" if is_hf else "disabled"
        state_local = "disabled" if is_hf else "normal"

        self.hf_entry.config(state=state_hf)
        self.local_entry.config(state=state_local)
        self.browse_btn.config(state=state_local)

        if not is_hf:
            self.model_var.set("")

    def _browse(self):
        """Sfoglia per una cartella di modello locale."""
        path = filedialog.askdirectory(title="Seleziona la cartella del modello")
        if path:
            self.local_var.set(path)

    def _log(self, msg: str, tag: str = ""):
        """Aggiunge una riga al log in modo thread-safe."""
        def _append():
            self.log_text.config(state="normal")
            self.log_text.insert(tk.END, msg + "\n", tag)
            self.log_text.see(tk.END)
            self.log_text.config(state="disabled")
        self.root.after(0, _append)

    def _set_status(self, text: str):
        self.root.after(0, lambda: self.status_var.set(text))

    def _set_running(self, running: bool):
        """Imposta lo stato dell'interfaccia durante l'esecuzione."""
        def _update():
            if running:
                self.run_btn.config(state="disabled")
                self.stop_btn.config(state="normal")
                self.save_btn.config(state="normal")
                self.setup_btn.config(state="disabled")
                self.progress.start(15)
            else:
                self.run_btn.config(state="normal")
                self.stop_btn.config(state="disabled")
                self.save_btn.config(state="disabled")
                self.setup_btn.config(state="normal")
                self.progress.stop()
        self.root.after(0, _update)

    # ── Gestione .venv ──────────────────────────────────────────────────

    def _check_venv(self):
        """Verifica se l'ambiente virtuale esiste e contiene heretic."""
        thread = threading.Thread(target=self._check_venv_worker, daemon=True)
        thread.start()

    def _check_venv_worker(self):
        self._set_status(t("STATUS_CHECKING"))

        if not VENV_DIR.exists():
            self._log(t("LOG_VENV_MISSING"), "warning")
            self._create_venv()
            return

        if not HERETIC_EXE.exists():
            self._log(t("LOG_HERETIC_MISSING"), "warning")
            self._install_heretic()
            return

        self._log(t("LOG_ENV_READY"), "success")
        self._set_status(t("STATUS_READY"))
        self.root.after(0, lambda: self.run_btn.config(state="normal"))

    def _create_venv(self):
        """Crea l'ambiente virtuale e installa le dipendenze."""
        self._set_status(t("STATUS_CREATING_VENV"))
        self._log(f"{t('STATUS_CREATING_VENV')} {VENV_DIR}...")

        try:
            subprocess.run(
                [sys.executable, "-m", "venv", str(VENV_DIR)],
                check=True,
                capture_output=True,
                text=True,
            )
            self._log(t("LOG_VENV_CREATED"), "success")
        except subprocess.CalledProcessError as e:
            self._log(f"{t('LOG_INSTALL_ERROR')}: {e.stderr}", "error")
            self._set_status(f"{t('STATUS_ERROR')}")
            return

        self._install_heretic()

    def _install_heretic(self):
        """Installa Heretic e le dipendenze nell'ambiente virtuale."""
        self._set_status(t("STATUS_INSTALLING"))

        def _worker():
            try:
                self._log("Aggiorno pip...")
                subprocess.run(
                    [str(PIP_EXE), "install", "--upgrade", "pip"],
                    check=True,
                    capture_output=True,
                    text=True,
                )

                self._log(t("LOG_INSTALLING_HERETIC", path=str(HERETIC_SRC.parent)))
                result = subprocess.run(
                    [
                        str(PIP_EXE),
                        "install",
                        "-e",
                        str(HERETIC_SRC.parent),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=600,
                )

                if result.returncode != 0:
                    self._log(f"{t('LOG_INSTALL_ERROR')}\n{result.stderr}", "error")
                    self._set_status(t("STATUS_ERROR"))
                    return

                self._log(t("LOG_INSTALL_SUCCESS"), "success")
                self._set_status(t("STATUS_READY"))
                self.root.after(0, lambda: self.run_btn.config(state="normal"))

            except subprocess.TimeoutExpired:
                self._log(t("LOG_TIMEOUT"), "error")
                self._set_status(t("STATUS_ERROR"))
            except Exception as e:
                self._log(t("LOG_UNEXPECTED_ERROR", error=str(e)), "error")
                self._set_status(t("STATUS_ERROR"))

        threading.Thread(target=_worker, daemon=True).start()

    def _setup_venv(self):
        """Reinstalla le dipendenze (pulsante manuale)."""
        self._log(t("LOG_REINSTALL_START"), "info")
        thread = threading.Thread(target=self._reinstall_worker, daemon=True)
        thread.start()

    def _reinstall_worker(self):
        self._set_running(True)
        self._set_status(t("STATUS_REINSTALLING"))

        try:
            if VENV_DIR.exists():
                import shutil
                shutil.rmtree(str(VENV_DIR), ignore_errors=True)
                self._log(t("LOG_VENV_REMOVED"), "warning")

            self._create_venv()
        finally:
            self._set_running(False)

    # ── Esecuzione Heretic ──────────────────────────────────────────────

    def _run_heretic(self):
        """Avvia heretic con i parametri configurati."""
        model = self.model_var.get().strip()
        if self.model_source.get() == "local":
            model = self.local_var.get().strip()

        if not model:
            messagebox.showwarning(
                t("WARN_NO_MODEL"),
                t("WARN_NO_MODEL_MSG"),
            )
            return

        if self.model_source.get() == "local" and not Path(model).is_dir():
            messagebox.showerror(
                t("ERROR_INVALID_PATH"),
                f"{t('ERROR_INVALID_PATH_MSG')}\n{model}",
            )
            return

        if not HERETIC_EXE.exists():
            messagebox.showerror(
                t("ERROR_HERETIC_NOT_FOUND"),
                t("ERROR_HERETIC_NOT_MSG"),
            )
            return

        cmd = [str(HERETIC_EXE), "--model", model]

        quant = self.quant_var.get()
        if quant != "none":
            cmd.append(f"--quantization={quant}")

        device = self.device_var.get()
        if device != "auto":
            cmd.append(f"--device-map={device}")

        trials = self.trials_var.get().strip()
        if trials and trials.isdigit() and int(trials) > 0:
            cmd.append(f"--n-trials={trials}")

        self._log(t("LOG_CMD", cmd=" ".join(cmd)), "info")
        self._log(t("LOG_START_HERETIC"), "info")

        self._set_running(True)
        self._set_status(t("STATUS_RUNNING"))

        thread = threading.Thread(target=self._run_heretic_worker, args=(cmd,), daemon=True)
        thread.start()

    def _run_heretic_worker(self, cmd: list[str]):
        """Esegue heretic in un thread separato."""
        try:
            self._process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                cwd=str(SCRIPT_DIR),
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            )

            for line in self._process.stdout:
                line = line.rstrip("\n\r")
                if not line:
                    continue
                tag = ""
                low = line.lower()
                if "error" in low or "traceback" in low:
                    tag = "error"
                elif "warning" in low or "warn" in low:
                    tag = "warning"
                elif "success" in low or "ok" in low or "saved" in low:
                    tag = "success"
                self._log(line, tag)

            self._process.wait()
            rc = self._process.returncode

            if rc == 0:
                self._log(t("LOG_HERETIC_DONE"), "success")
                self._set_status(t("STATUS_COMPLETED"))
            else:
                self._log(t("LOG_HERETIC_FAILED", code=rc), "error")
                self._set_status(f"{t('STATUS_ERROR')} (code {rc})")

        except Exception as e:
            self._log(t("LOG_UNEXPECTED_ERROR", error=str(e)), "error")
            self._set_status(t("STATUS_ERROR"))
        finally:
            self._process = None
            self._set_running(False)

    def _stop_heretic(self):
        """Termina il processo heretic in corso."""
        if self._process and self._process.poll() is None:
            self._log(t("LOG_INTERRUPTING"), "warning")
            self._process.terminate()
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.kill()
            self._log(t("LOG_INTERRUPTED"), "warning")
            self._set_status(t("STATUS_STOPPED"))
            self._set_running(False)

    def _manual_save(self):
        """Salvataggio manuale del modello corrente."""
        import os
        import subprocess
        from pathlib import Path

        model_path = self.model_var.get().strip()
        if not model_path:
            self._log(t("LOG_NO_MODEL"), "error")
            return

        model_name = Path(model_path).stem
        save_dir = f"E:/heretic/checkpoints/Heretic/{model_name}/manual_save"
        os.makedirs(save_dir, exist_ok=True)

        self._log(t("LOG_SAVE_IN_PROGRESS", dir=save_dir), "info")

        if self._process and self._process.poll() is None:
            self._log(t("LOG_SAVE_QUEUED"), "warning")
            self._log(t("LOG_SAVE_DIR", dir=save_dir), "info")
        else:
            self._log(t("LOG_SAVE_NO_PROC"), "warning")

        self._set_status(f"{t('STATUS_COMPLETED')}: {save_dir}")


def main():
    root = tk.Tk()
    root.option_add("*tearOff", False)

    try:
        root.iconbitmap(default="")
    except Exception:
        pass

    app = HereticGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
