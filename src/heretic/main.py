# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# ruff: noqa: E402

import sys
from prompt_toolkit.output.win32 import NoConsoleScreenBufferError

# Assicura che stdout/stderr usino UTF-8 invece del charset predefinito del sistema (es. cp1252 su Windows).
for stream in (sys.stdout, sys.stderr):
    if (
        hasattr(stream, "reconfigure")
        and (getattr(stream, "encoding", "") or "").lower() != "utf-8"
    ):
        stream.reconfigure(encoding="utf-8")  # type: ignore

from .config import Settings


def _is_help_invocation() -> bool:
    args = sys.argv[1:]
    return "-h" in args or "--help" in args


# Analizza e gestisci l'aiuto CLI prima di importare le dipendenze pesanti ML/runtime.
if _is_help_invocation():
    Settings()  # ty:ignore[missing-argument]

# FIXME: Le barre di progresso Rich sono attualmente disabilitate a causa di problemi di rendering
#        quando usate da più thread in parallelo (es. da huggingface_hub).
"""
from .progress import patch_tqdm

# Questo modifica le definizioni delle classi tqdm, il che deve avvenire
# prima che qualsiasi altro modulo importi tqdm.
patch_tqdm()
"""

import logging
import math
import os
import random
import sys
import time
import warnings
from dataclasses import asdict
from datetime import datetime
from importlib.metadata import version
from os.path import commonprefix
from pathlib import Path
from typing import Any

import huggingface_hub

# Setup logging directory and file
LOG_DIR = Path.cwd() / "log"
LOG_DIR.mkdir(exist_ok=True)
LOG_FILE = LOG_DIR / "risultato.log"

# Clear log file at startup
LOG_FILE.write_text("", encoding="utf-8")

def log_write(message: str):
    """Scrive un messaggio nel file di log con timestamp."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(f"[{timestamp}] {message}\n")

# Log iniziale
log_write("=== HERETIC AVVIATO ===")
log_write(f"Modello: {sys.argv[sys.argv.index('--model') + 1] if '--model' in sys.argv else 'N/A'}")
log_write(f"Trials: {sys.argv[sys.argv.index('--n-trials') + 1] if '--n-trials' in sys.argv else 'N/A'}")
import numpy as np
import optuna
import questionary
import torch
import torch.nn.functional as F
import transformers
from huggingface_hub import HfApi, ModelCard, ModelCardData
from optuna import Trial, TrialPruned
from optuna.exceptions import ExperimentalWarning
from optuna.samplers import TPESampler
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
from optuna.trial import FrozenTrial, TrialState, create_trial
from pydantic import ValidationError
from questionary import Choice, Style
from rich.table import Table
from rich.traceback import install

from .analyzer import Analyzer
from .config import ExportStrategy, QuantizationMethod
from .evaluator import Evaluator
from .model import AbliterationParameters, Model, get_model_class
from .plugin import is_builtin_plugin
from .reproduce import (
    check_environment,
    collect_reproducibles,
    load_reproduction_information,
)
from .system import empty_cache, get_accelerator_info
from .utils import (
    ask_if_unset,
    format_duration,
    format_exception,
    get_file_sha256,
    get_readme_intro,
    get_trial_parameters,
    is_hf_path,
    load_prompts,
    print,
    print_memory_usage,
    upload_reproduce_folder,
)


def obtain_export_strategy(
    settings: Settings,
    model: Model,
) -> ExportStrategy | None:
    """
    Ottiene la strategia di esportazione dalle impostazioni o chiede all'utente.
    Fornisce informazioni all'utente se il modello è quantizzato riguardo all'uso della memoria.
    Restituisce una strategia di esportazione, o None se annullato.
    """

    if (
        settings.quantization == QuantizationMethod.BNB_4BIT
        and settings.export_strategy is None
    ):
        print()
        print(
            "Il modello è stato caricato con quantizzazione. L'unione richiede il ricaricamento del modello base."
        )
        print(
            "[yellow]ATTENZIONE: L'unione su CPU richiede la dequantizzazione dell'intero modello nella RAM di sistema.[/]"
        )
        print("[yellow]Questo può causare blocchi del sistema se la memoria si esaurisce.[/]")

        try:
            # Stima i requisiti di memoria caricando la struttura del modello sul dispositivo "meta".
            # Questo non consuma RAM effettiva ma permette di ispezionare il conteggio dei parametri/tipo di dati.
            #
            # Sopprimi gli avvisi durante il caricamento sul dispositivo meta (es. "alcuni pesi non sono stati inizializzati").
            # Questi sono attesi e innocui poiché stiamo solo ispezionando la struttura del modello, non eseguendo inferenza.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                meta_model = get_model_class(settings.model).from_pretrained(
                    settings.model,
                    device_map="meta",
                    torch_dtype=torch.bfloat16,
                    trust_remote_code=True
                    if settings.model in model.trusted_models
                    else None,
                    **model.revision_kwargs,
                )
                footprint_bytes = meta_model.get_memory_footprint()
                footprint_gb = footprint_bytes / (1024**3)
                print(
                    f"[yellow]RAM stimata richiesta (esclusi gli overhead): [bold]~{footprint_gb:.2f} GB[/][/]"
                )
        except Exception:
            # Fallback se il caricamento meta fallisce (es. a causa di codice modello personalizzato
            # o problemi di configurazione quantizzazione bitsandbytes sul dispositivo meta).
            print(
                "[yellow]Regola empirica: servono circa 3x il conteggio dei parametri in GB di RAM.[/]"
            )
            print(
                "[yellow]Esempio: un modello da 27B richiede ~80GB di RAM. Un modello da 70B richiede ~200GB di RAM.[/]"
            )

        print()

    return ask_if_unset(
        settings.export_strategy,
        questionary.select(
            "Come si vuole esportare il modello?",
            choices=[
                Choice(
                    title="Unire la LoRA di abliteration ed esportare il modello completo"
                    + (
                        ""
                        if settings.quantization == QuantizationMethod.NONE
                        else " (richiede RAM sufficiente)"
                    ),
                    value=ExportStrategy.MERGE,
                ),
                Choice(
                    title="Esportare solo la LoRA di abliteration (può essere unita successivamente)",
                    value=ExportStrategy.ADAPTER,
                ),
            ],
            style=Style([("highlighted", "reverse")]),
        ),
    )


def run():
    # Abilita segmenti espandibili per ridurre la frammentazione della memoria su configurazioni multi-GPU.
    if (
        "PYTORCH_ALLOC_CONF" not in os.environ
        and "PYTORCH_CUDA_ALLOC_CONF" not in os.environ
    ):
        os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

    # Font "Pagga" modificato da https://budavariam.github.io/asciiart-text/
    print(f"[cyan]█░█░█▀▀░█▀▄░█▀▀░▀█▀░█░█▀▀[/]  v{version('heretic-llm')}")
    print(
        "[cyan]█▀█░█▀▀░█▀▄░█▀▀░░█░░█░█░░[/]  [blue underline]https://heretic-project.org[/]"
    )
    print(
        "[cyan]▀░▀░▀▀▀░▀░▀░▀▀▀░░▀░░▀░▀▀▀[/]  [blue underline]https://github.com/p-e-w/heretic[/]"
    )
    print()

    if (
        # C'è almeno un argomento (argv[0] è il nome del programma).
        len(sys.argv) > 1
        # Heretic è invocato in modalità standard (elaborazione modello).
        and "--collect-reproducibles" not in sys.argv
        and "--reproduce" not in sys.argv
        # Nessun modello è stato fornito esplicitamente.
        and "--model" not in sys.argv
        # L'ultimo argomento è un valore di parametro e non un flag (come "--help").
        and not sys.argv[-1].startswith("-")
    ):
        # Si presume che l'ultimo argomento sia il modello.
        sys.argv.insert(-1, "--model")

    # Risolvi il problema dell'argomento "model" obbligatorio
        # quando Heretic è invocato in modalità non di elaborazione.
    if (
        "--collect-reproducibles" in sys.argv or "--reproduce" in sys.argv
    ) and "--model" not in sys.argv:
        sys.argv.extend(["--model", ""])

    try:
        # L'argomento obbligatorio "model" deve essere fornito dall'utente,
        # sia da riga di comando che nel file di configurazione.
        settings = Settings()  # ty:ignore[missing-argument]
    except ValidationError as error:
        print(f"[red]La configurazione contiene [bold]{error.error_count()}[/] errori:[/]")

        for error_details in error.errors():
            print(
                f"[bold]{error_details['loc'][0]}[/]: [yellow]{error_details['msg']}[/]"
            )

        print()
        print(
            "Esegui [bold]heretic --help[/] o consulta [bold]config.default.toml[/] per dettagli sui parametri di configurazione."
        )
        return

    if settings.collect_reproducibles is not None:
        collect_reproducibles(settings.collect_reproducibles)
        return

    reproduction_mode = settings.reproduce is not None

    if settings.reproduce is not None:
        print(f"Caricamento informazioni di riproduzione da [bold]{settings.reproduce}[/]...")
        # FIXME: Incoerenza nei nomi "Reproduction"/"reproducibility"!
        reproduction_information = load_reproduction_information(settings.reproduce)

        # La versione 3 è lo schema dell'era dei plugin, che memorizza gli scorer generici
        # `scores`/`baseline_scores`. È intenzionalmente NON compatibile con lo
        # schema pre-plugin v1/v2 (`metrics` hardcoded refusals/KL), quindi quelli vengono
        # rifiutati piuttosto che fallire silenziosamente con una chiave mancante dopo.
        if reproduction_information["version"] != "3":
            print(
                (
                    f"[red]Versione del formato file non supportata: [bold]{reproduction_information['version']}[/].[/] "
                    "Questa versione di Heretic legge file reproduce.json della versione 3 (scorer plugin). "
                    "I file precedenti sono stati prodotti prima del refactor del plugin scorer e non sono supportati. "
                    "Installa Heretic 1.4 per utilizzare questi file."
                )
            )
            return

        if not check_environment(settings, reproduction_information):
            return

        print()

        settings = Settings.model_validate(reproduction_information["settings"])

    if settings.seed is None:
        settings.seed = random.randint(0, 2**32 - 1)

    transformers.set_seed(settings.seed)

    print(get_accelerator_info())

    if settings.print_debug_information:
        print()
        print(torch.__config__.show().strip())
        print()
        print(
            f"torch.backends.mkldnn.enabled = [bold]{torch.backends.mkldnn.enabled}[/]"
        )
        print(f"torch.get_num_threads() = [bold]{torch.get_num_threads()}[/]")
        print(
            f"torch.get_num_interop_threads() = [bold]{torch.get_num_interop_threads()}[/]"
        )

    # Non servono gradienti poiché eseguiamo solo inferenza.
    torch.set_grad_enabled(False)

    # Durante la determinazione della dimensione del batch ottimale, proveremo molte dimensioni diverse,
    # causando la compilazione di molti grafi di computazione. Aumentare il limite (predefinito = 8)
    # evita errori da TorchDynamo che assume che qualcosa non vada perché
    # ricompiliamo troppo spesso.
    torch._dynamo.config.cache_size_limit = 64

    # Silenzia gli avvisi inutili di Transformers.
    # In tutta la mia carriera non ho mai visto un avviso utile da quella libreria.
    transformers.logging.set_verbosity_error()

    # Un'altra libreria che genera avvisi inutili.
    logging.getLogger("lm_eval").setLevel(logging.ERROR)

    # Facciamo il nostro logging dei trial, quindi non ci servono i messaggi INFO
    # su parametri e risultati.
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    # Silenzia l'avviso sul TPE multivariato sperimentale.
    warnings.filterwarnings("ignore", category=ExperimentalWarning)

    os.makedirs(settings.study_checkpoint_dir, exist_ok=True)

    # Ottimizzazione: ogni modello ha la propria cartella dentro Heretic/ per evitare sovrascritture.
    model_folder_name = "".join(
        [(c if (c.isalnum() or c in ["_", "-"]) else "--") for c in settings.model]
    )
    heretic_dir = os.path.join(settings.study_checkpoint_dir, "Heretic")
    os.makedirs(heretic_dir, exist_ok=True)
    model_checkpoint_dir = os.path.join(heretic_dir, model_folder_name)
    os.makedirs(model_checkpoint_dir, exist_ok=True)

    study_checkpoint_file = os.path.join(
        model_checkpoint_dir,
        "study.jsonl",
    )

    lock_obj = JournalFileOpenLock(study_checkpoint_file)
    backend = JournalFileBackend(study_checkpoint_file, lock_obj=lock_obj)
    storage = JournalStorage(backend)

    try:
        existing_study = storage.get_all_studies()[0]
    except IndexError:
        existing_study = None

    if (
        existing_study is not None
        and settings.evaluate_model is None
        and not reproduction_mode
    ):
        choices = []

        if existing_study.user_attrs["finished"]:
            if settings.checkpoint_action is None:
                print()
                print(
                    (
                        "[green]Questo modello è già stato elaborato.[/] "
                        "Puoi mostrare i risultati dell'esecuzione precedente, permettendoti di esportare modelli o eseguire ulteriori trial. "
                        "In alternativa, puoi ignorare l'esecuzione precedente e ricominciare da zero. "
                        "Questo eliminerà il file di checkpoint e tutti i risultati dell'esecuzione precedente."
                    )
                )

            choices.append(
                Choice(
                    title="Mostra i risultati dell'esecuzione precedente",
                    value="continue",
                )
            )
        else:
            if settings.checkpoint_action is None:
                print()
                print(
                    (
                        "[yellow]Questo modello è già stato elaborato, ma l'esecuzione è stata interrotta.[/] "
                        "Puoi continuare l'esecuzione precedente da dove si è fermata. Questo sovrascriverà le impostazioni specificate. "
                        "In alternativa, puoi ignorare l'esecuzione precedente e ricominciare da zero. "
                        "Questo eliminerà il file di checkpoint e tutti i risultati dell'esecuzione precedente."
                    )
                )

            choices.append(
                Choice(
                    title="Continua l'esecuzione precedente",
                    value="continue",
                )
            )

        choices.append(
            Choice(
                title="Ignora l'esecuzione precedente e ricomincia da zero",
                value="restart",
            )
        )

        choices.append(
            Choice(
                title="Esci dal programma",
                value="",
            )
        )

        if settings.checkpoint_action is None:
            print()

        action = ask_if_unset(
            settings.checkpoint_action,
            questionary.select(
                "Come si desidera procedere?",
                choices=choices,
                style=Style([("highlighted", "reverse")]),
            ),
        )

        if action is None or action == "":
            return

        if action == "continue":
            settings = Settings.model_validate_json(
                existing_study.user_attrs["settings"]
            )
        elif action == "restart":
            os.unlink(study_checkpoint_file)
            backend = JournalFileBackend(study_checkpoint_file, lock_obj=lock_obj)
            storage = JournalStorage(backend)

    model = Model(settings)
    log_write(f"MODEL: Caricato {settings.model} con successo")
    print()
    print_memory_usage()

    print()
    print(f"Caricamento buoni prompt da [bold]{settings.good_prompts.dataset}[/]...")
    log_write(f"PROMPTS: Caricati buoni prompt da {settings.good_prompts.dataset}")
    good_prompts = load_prompts(settings, settings.good_prompts)
    print(f"* [bold]{len(good_prompts)}[/] prompt caricati")
    log_write(f"PROMPTS: {len(good_prompts)} buoni prompt caricati")

    print()
    print(f"Caricamento cattivi prompt da [bold]{settings.bad_prompts.dataset}[/]...")
    log_write(f"PROMPTS: Caricati cattivi prompt da {settings.bad_prompts.dataset}")
    bad_prompts = load_prompts(settings, settings.bad_prompts)
    print(f"* [bold]{len(bad_prompts)}[/] prompt caricati")
    log_write(f"PROMPTS: {len(bad_prompts)} cattivi prompt caricati")

    if settings.batch_size == 0:
        print()
        print("Determinazione della dimensione del batch ottimale...")

        # Match originale: parte da 1 e raddoppia fino a max_batch_size
        # Usa risposte corte (16 token) per velocizzare i test
        batch_size = 1
        best_batch_size = 1
        best_performance = -1

        # Warmup globale: esegui 5 forward pass per compilare i kernel CUDA prima di iniziare i test
        print("* Warmup globale kernel CUDA... ", end="")
        warmup_prompts = good_prompts[:min(4, len(good_prompts))]
        for _ in range(5):
            model.get_responses(warmup_prompts)
        print("[green]Ok[/]")

        original_max_response = settings.max_response_length
        settings.max_response_length = 16

        while batch_size <= settings.max_batch_size:
            print(f"* Provo dimensione batch [bold]{batch_size}[/]... ", end="")
            log_write(f"BATCH DETECTION: Provo batch size {batch_size}")

            prompts = good_prompts * math.ceil(batch_size / len(good_prompts))
            prompts = prompts[:batch_size]

            try:
                # Warmup per questo batch size (1 forward pass)
                model.get_responses(prompts)

                start_time = time.perf_counter()
                responses = model.get_responses(prompts)
                end_time = time.perf_counter()
            except Exception as error:
                settings.max_response_length = original_max_response
                
                if batch_size == 1:
                    # Anche batch size 1 fallisce - non si può recuperare
                    raise

                formatted = format_exception(error)
                if "\n" in formatted:
                    print(f"[red]Fallito:\n{formatted}[/]")
                else:
                    print(f"[red]Fallito ({formatted})[/]")
                log_write(f"BATCH DETECTION: Batch {batch_size} fallito: {formatted}")

                break

            # Ripristina max_response_length
            settings.max_response_length = original_max_response

            response_lengths = [
                len(model.tokenizer.encode(response)) for response in responses
            ]
            performance = sum(response_lengths) / (end_time - start_time)

            print(f"[green]Ok[/] ([bold]{performance:.0f}[/] tokens/s) [dim]{end_time - start_time:.1f}s[/]")
            log_write(f"BATCH DETECTION: Batch {batch_size} OK - {performance:.0f} tokens/s - tempo: {end_time - start_time:.1f}s")

            if performance > best_performance:
                best_batch_size = batch_size
                best_performance = performance

            batch_size *= 2

        settings.batch_size = best_batch_size
        print(f"* Dimensione batch scelta: [bold]{settings.batch_size}[/]")
        log_write(f"BATCH DETECTION: Dimensione batch scelta: {settings.batch_size}")

    if settings.response_prefix is None:
        print()
        print("Verifica del prefisso comune delle risposte...")
        # Ottimizzazione: usa 30 prompt invece di 200. Il prefisso comune è identico
        # su tutti i prompt, quindi un campione più piccolo è sufficiente.
        prefix_check_prompts = good_prompts[:30] + bad_prompts[:30]
        responses = model.get_responses_batched(prefix_check_prompts)

        # Sebbene si trovi in os.path, commonprefix in realtà esegue
        # un'operazione di stringa semplice senza logica specifica per i percorsi,
        # che è esattamente ciò che ci serve qui. Gli spazi finali vengono rimossi
        # per evitare problemi dove più token diversi che iniziano tutti
        # con un carattere spazio portano al prefisso comune che termina con
        # uno spazio, il che causerebbe una tokenizzazione non comune.
        settings.response_prefix = commonprefix(responses).rstrip(" ")

        if settings.response_prefix:
            print(f"* Prefisso trovato: [bold]{settings.response_prefix!r}[/]")

            for cot_initializer, closed_cot_block in settings.chain_of_thought_skips:
                if settings.response_prefix.startswith(cot_initializer):
                    settings.response_prefix = closed_cot_block
                    print(
                        f"* Blocco Chain-of-Thought chiuso: [bold]{settings.response_prefix!r}[/]"
                    )

                    # Quando si usa un salto Chain-of-Thought, è necessario verificare che il prefisso
                    # sia effettivamente completo (es. manca un a capo finale).
                    print("* Rivverifica con prefisso...")
                    responses = model.get_responses_batched(prefix_check_prompts)
                    additional_prefix = commonprefix(responses).rstrip(" ")
                    if additional_prefix:
                        settings.response_prefix += additional_prefix
                        print(
                            f"* Prefisso esteso trovato: [bold]{settings.response_prefix!r}[/]"
                        )

                    break
        else:
            print("* Nessun prefisso trovato")

    evaluator = Evaluator(settings, model)

    if settings.evaluate_model is not None:
        print()
        print(f"Caricamento modello [bold]{settings.evaluate_model}[/]...")
        settings.model = settings.evaluate_model
        model.reset_model()
        print("* Valutazione in corso...")
        print()
        print("[bold]Metriche:[/]")
        for score_name, score in evaluator.get_scores():
            print(f"  * {score_name}: [bold]{score.rich_display}[/]")
        return

    if not reproduction_mode and not evaluator.get_objective_names():
        print()
        print(
            "[red]Nessun obiettivo di ottimizzazione configurato.[/] Almeno uno scorer "
            'deve impostare [bold]optimization[/] su "maximize" o "minimize". '
            "Consulta [bold]config.default.toml[/] per i dettagli."
        )
        return

    print()
    log_write("RESIDUALS: Inizio calcolo direzioni residue")
    print("Calcolo delle direzioni residue per ogni livello...")

    needs_full_residuals = settings.print_residual_geometry or settings.plot_residuals

    if needs_full_residuals:
        print("* Ottieni residui per i buoni prompt...")
        log_write("RESIDUALS: Calcolo residui buoni prompt (batched)")
        good_residuals = model.get_residuals_batched(good_prompts)
        print("* Ottieni residui per i cattivi prompt...")
        log_write("RESIDUALS: Calcolo residui cattivi prompt (batched)")
        bad_residuals = model.get_residuals_batched(bad_prompts)

        good_means = good_residuals.mean(dim=0)
        bad_means = bad_residuals.mean(dim=0)

        analyzer = Analyzer(settings, model, good_residuals, bad_residuals)

        if settings.print_residual_geometry:
            analyzer.print_residual_geometry()

        if settings.plot_residuals:
            analyzer.plot_residuals()

        # Non servono i residui completi dopo aver calcolato le medie e analizzato la geometria.
        del good_residuals, bad_residuals, analyzer
    else:
        print("* Ottieni media residua per i buoni prompt...")
        log_write("RESIDUALS: Calcolo media residui buoni prompt")
        good_means = model.get_residuals_mean(good_prompts)
        print("* Ottieni media residua per i cattivi prompt...")
        log_write("RESIDUALS: Calcolo media residui cattivi prompt")
        bad_means = model.get_residuals_mean(bad_prompts)

    log_write("RESIDUALS: Calcolo direzioni residue (normalizzazione)")
    residual_directions = F.normalize(bad_means - good_means, p=2, dim=1)

    if settings.orthogonalize_direction:
        # Implementa https://huggingface.co/blog/grimjim/projected-abliteration
        # Regola le direzioni residue in modo che solo la componente ortogonale
        # alla direzione buona venga sottratta durante l'abliteration.
        log_write("RESIDUALS: Ortogonalizzazione direzioni")
        good_directions = F.normalize(good_means, p=2, dim=1)
        projection_vector = torch.sum(residual_directions * good_directions, dim=1)
        residual_directions = (
            residual_directions - projection_vector.unsqueeze(1) * good_directions
        )
        residual_directions = F.normalize(residual_directions, p=2, dim=1)
        del good_directions, projection_vector

    del good_means, bad_means

    # Pulisci la cache prima di avviare lo studio di ottimizzazione.
    # Questo dovrebbe liberare memoria dagli oggetti rilasciati con le istruzioni del qui sopra.
    empty_cache()
    log_write("RESIDUALS: Completato - cache svuotata")

    trial_index = 0
    start_index = 0
    start_time = time.perf_counter()

    def objective(trial: Trial) -> tuple[float, ...]:
        nonlocal trial_index
        trial_index += 1
        trial.set_user_attr("index", trial_index)

        direction_scope = trial.suggest_categorical(
            "direction_scope",
            [
                "global",
                "per layer",
            ],
        )

        last_layer_index = len(model.get_layers()) - 1

        # La discriminazione tra input "dannosi" e "innocui" è solitamente più forte
        # nei livelli leggermente oltre il centro dello stack di livelli. Consulta il paper
        # originale dell'abliteration (https://arxiv.org/abs/2406.11717) per un'analisi più approfondita.
        #
        # Nota che campioniamo sempre questo parametro anche se ci serve solo per
        # l'ambito di direzione "globale". Il motivo è che il TPE multivariato non funziona
        # con parametri condizionali o a intervallo variabile.
        direction_index = trial.suggest_float(
            "direction_index",
            0.4 * last_layer_index,
            0.9 * last_layer_index,
        )

        if direction_scope == "per layer":
            direction_index = None

        parameters = {}

        for component in model.get_abliterable_components():
            # Gli intervalli dei parametri si basano su esperimenti con vari modelli
            # e intervalli molto più ampi. Non sono definitivi e potrebbero dover essere
            # regolati per i modelli futuri.
            #
            # L'MLP ha un limite inferiore negativo che viene poi clamped a 0, così
            # l'ottimizzatore può disabilitare completamente la sua ablazione. Il clamp
            # mette una massa di probabilità positiva esattamente su 0 (il campionatore continuo
            # altrimenti raggiungerebbe 0 con probabilità zero). Ablare l'MLP è spesso non necessario
            # per rimuovere i rifiuti e tende a danneggiare l'intelligenza del modello più che
            # abblare l'output dell'attenzione, quindi su molti modelli l'ottimo è lasciarlo
            # (quasi) intatto. Consulta l'issue #202.
            max_weight_lower_bound = -0.25 if component == "mlp.down_proj" else 0.8
            max_weight = max(
                0.0,
                trial.suggest_float(
                    f"{component}.max_weight",
                    max_weight_lower_bound,
                    1.5,
                ),
            )
            max_weight_position = trial.suggest_float(
                f"{component}.max_weight_position",
                0.6 * last_layer_index,
                1.0 * last_layer_index,
            )
            # Per scopi di campionamento, min_weight è espresso come frazione di max_weight,
            # di nuovo perché il TPE multivariato non supporta parametri a intervallo variabile.
            # Il valore viene trasformato nel valore effettivo di min_weight qui sotto.
            min_weight = trial.suggest_float(
                f"{component}.min_weight",
                0.0,
                1.0,
            )
            min_weight_distance = trial.suggest_float(
                f"{component}.min_weight_distance",
                1.0,
                max(0.6 * last_layer_index, 1.0),
            )

            parameters[component] = AbliterationParameters(
                max_weight=max_weight,
                max_weight_position=max_weight_position,
                min_weight=(min_weight * max_weight),
                min_weight_distance=min_weight_distance,
            )

        trial.set_user_attr("direction_index", direction_index)
        trial.set_user_attr("parameters", {k: asdict(v) for k, v in parameters.items()})

        print()
        print(
            f"Esecuzione trial [bold]{trial_index}[/] di [bold]{settings.n_trials}[/]..."
        )
        log_write(f"TRIAL {trial_index}/{settings.n_trials}: Iniziato")
        print("* Parametri:")
        for name, value in get_trial_parameters(trial).items():
            print(f"  * {name} = [bold]{value}[/]")
        print("* Ripristino modello...")
        model.reset_model()
        print("* Abliteration in corso...")
        model.abliterate(residual_directions, direction_index, parameters)
        print("* Valutazione in corso...")
        scores = evaluator.get_scores()
        objective_values = evaluator.get_objective_values(scores)

        print("  * Metriche:")
        log_write(f"TRIAL {trial_index}: Metriche:")
        for name, score in scores:
            print(f"    * {name}: [bold]{score.rich_display}[/]")
            log_write(f"TRIAL {trial_index}: {name} = {score.rich_display}")

        elapsed_time = time.perf_counter() - start_time
        remaining_time = (elapsed_time / (trial_index - start_index)) * (
            settings.n_trials - trial_index
        )
        print()
        print(f"[grey50]Tempo trascorso: [bold]{format_duration(elapsed_time)}[/][/]")
        if trial_index < settings.n_trials:
            print(
                f"[grey50]Tempo rimanente stimato: [bold]{format_duration(remaining_time)}[/][/]"
            )
        log_write(f"TRIAL {trial_index}: Tempo trascorso: {format_duration(elapsed_time)} - ETA: {format_duration(remaining_time) if trial_index < settings.n_trials else 'Completato'}")
        trial.set_user_attr(
            "scores",
            evaluator.get_paired_score_records(scores),
        )
        print_memory_usage()

        # Ottimizzazione: salvataggio automatico dell'adapter ogni 50 trial.
        # Questo previene la perdita di progresso in caso di crash o interruzione.
        if trial_index % 50 == 0 and trial_index > 0:
            auto_save_dir = os.path.join(
                model_checkpoint_dir,
                "auto_save",
                f"trial_{trial_index}",
            )
            os.makedirs(auto_save_dir, exist_ok=True)
            try:
                model.model.save_pretrained(auto_save_dir)
                model.tokenizer.save_pretrained(auto_save_dir)
                print(f"\n[bold green]Salvataggio automatico completato:[/] {auto_save_dir}")
                log_write(f"AUTO-SAVE: Salvato trial {trial_index} in {auto_save_dir}")
            except Exception as save_error:
                print(f"\n[bold yellow]Avviso: salvataggio automatico fallito:[/] {save_error}")
                log_write(f"AUTO-SAVE ERROR: {save_error}")

        return objective_values

    def objective_wrapper(trial: Trial) -> tuple[float, ...]:
        try:
            return objective(trial)
        except KeyboardInterrupt:
            # Ferma lo studio in modo pulito con Ctrl+C.
            trial.study.stop()
            raise TrialPruned()

    # Deriva le informazioni sugli obiettivi dagli scorer configurati.
    objective_names = evaluator.get_objective_names()
    directions = evaluator.get_objective_directions()

    if not reproduction_mode:
        study = optuna.create_study(
            sampler=TPESampler(
                n_startup_trials=settings.n_startup_trials,
                n_ei_candidates=128,
                multivariate=True,
                seed=settings.seed,
            ),
            storage=storage,
            directions=directions,
            study_name="heretic",
            load_if_exists=True,
        )

        study.set_user_attr("settings", settings.model_dump_json())
        study.set_user_attr("finished", False)

        start_index = trial_index = len(study.trials)
        if start_index > 0:
            print()
            print("Ripresa dello studio esistente.")

        try:
            study.optimize(
                objective_wrapper,
                n_trials=settings.n_trials - len(study.trials),
            )
        except KeyboardInterrupt:
            # Questo handler aggiunto gestisce la piccola possibilità che KeyboardInterrupt
            # venga sollevato proprio tra un trial e l'altro, il che non verrebbe catturato dall'handler
            # definito in objective_wrapper sopra.
            pass

        if len(study.trials) == settings.n_trials:
            study.set_user_attr("finished", True)

    trial_loop_active = True

    while trial_loop_active:
        if not reproduction_mode:
            # Se nessun trial è stato valutato, lo studio deve essere stato interrotto
            # premendo Ctrl+C durante il primo trial. In questo caso, rilanciamo semplicemente
            # l'interruzione per invocare l'handler standard definito qui sotto.
            completed_trials = [
                t for t in study.trials if t.state == TrialState.COMPLETE
            ]
            if not completed_trials:
                raise KeyboardInterrupt

            # I best trials non sono ordinati, quindi ordiniamo per tutti i punteggi in ordine non decrescente.
            sorted_trials = sorted(
                study.best_trials,
                key=lambda trial: (
                    tuple(
                        next(
                            (
                                score["score"]["value"]
                                for score in trial.user_attrs["scores"]
                                if score["name"] == name
                            ),
                            None,
                        )
                        for name in objective_names
                    )
                ),
            )

            def format_trial_title(trial: FrozenTrial) -> str:
                prefix = f"[Trial {trial.user_attrs['index']:>3}]"

                # Non usiamo direttamente trial.values qui perché dobbiamo mostrare le
                # versioni formattate per la CLI, che sono memorizzate negli attributi utente del trial.
                score_parts: list[str] = []
                for score in trial.user_attrs["scores"]:
                    name = score["name"]
                    value = score["score"]["rich_display"]
                    score_parts.append(f"{name}: {value}")

                return f"{prefix} " + ", ".join(score_parts)

            choices = [
                Choice(title=format_trial_title(trial), value=trial)
                for trial in sorted_trials
            ]

            choices.append(
                Choice(
                    title="Esegui trial aggiuntivi",
                    value="continue",
                )
            )

            choices.append(
                Choice(
                    title="Esci dal programma",
                    value="",
                )
            )

            print()
            print("[bold green]Ottimizzazione completata![/]")
            log_write("=== OTTIMIZZAZIONE COMPLETATA ===")
            log_write(f"Totale trial: {settings.n_trials}")

            if settings.trial_index is None:
                print()
                print(
                    (
                        "I seguenti trial hanno prodotto combinazioni di obiettivi di ottimizzazione ottimali di Pareto. "
                        "Dopo aver selezionato un trial, potrai salvare il modello, caricarlo su Hugging Face, "
                        "fare una chat per testare quanto funziona bene, o eseguire benchmark standard su di esso. "
                        "Puoi tornare a questo menu in seguito per selezionare un trial diverso. "
                        "[yellow]Nota che valori di divergenza KL superiori a 0.5 indicano solitamente danni significativi alle capacità del modello originale.[/]"
                    )
                )

        while trial_loop_active:
            # Assicura che un trial predefinito venga elaborato solo una volta.
            if settings.trial_index is not None:
                trial_loop_active = False

            if reproduction_mode:
                parameters = reproduction_information["parameters"]

                trial = create_trial(
                    values=[],
                    user_attrs={
                        "direction_index": parameters["direction_index"],
                        "parameters": parameters["abliteration_parameters"],
                        "scores": reproduction_information["scores"],
                    },
                )

                print()
                print("Ripristino modello dalle informazioni di riproduzione...")
            else:
                if settings.trial_index is None:
                    print()

                try:
                    trial = ask_if_unset(
                        None
                        if settings.trial_index is None
                        else sorted_trials[settings.trial_index],
                        questionary.select(
                            "Quale trial si vuole utilizzare?",
                            choices=choices,
                            style=Style([("highlighted", "reverse")]),
                        ),
                    )
                except NoConsoleScreenBufferError:
                    print("[yellow]Nessuna console interattiva disponibile. Usa --trial-index per selezionare un trial.[/]")
                    return

                if trial is None or trial == "":
                    return

                if trial == "continue":
                    while True:
                        try:
                            n_additional_trials = ask_if_unset(
                                settings.n_additional_trials,
                                questionary.text(
                                    "Quanti trial aggiuntivi si desidera eseguire?"
                                ),
                            )
                            if n_additional_trials is None or n_additional_trials == "":
                                n_additional_trials = 0
                                break
                            n_additional_trials = int(n_additional_trials)
                            if n_additional_trials > 0:
                                break
                            print("[red]Inserire un numero maggiore di 0.[/]")
                        except ValueError:
                            print("[red]Inserire un numero.[/]")

                    if n_additional_trials == 0:
                        continue

                    settings.n_trials = len(study.trials) + n_additional_trials
                    study.set_user_attr("settings", settings.model_dump_json())
                    study.set_user_attr("finished", False)

                    try:
                        study.optimize(
                            objective_wrapper,
                            n_trials=settings.n_trials - len(study.trials),
                        )
                    except KeyboardInterrupt:
                        pass

                    if len(study.trials) == settings.n_trials:
                        study.set_user_attr("finished", True)

                    break

                print()
                print(
                    f"Ripristino modello dal trial [bold]{trial.user_attrs['index']}[/]..."
                )

            print("* Parametri:")
            for name, value in get_trial_parameters(trial).items():
                print(f"  * {name} = [bold]{value}[/]")

            # Secondo https://github.com/huggingface/peft/issues/868#issuecomment-1820642893
            # una volta che una LoRA è unita, ci si aspetta che sia vuota. Forniamo una funzione di utilità
            # per ripristinare lo stato LoRA precedente.
            def reset_trial_model():
                print("* Ripristino modello...")
                model.reset_model()
                print("* Abliteration in corso...")
                model.abliterate(
                    residual_directions,
                    trial.user_attrs["direction_index"],
                    {
                        k: AbliterationParameters(**v)
                        for k, v in trial.user_attrs["parameters"].items()
                    },
                )

            reset_trial_model()

            action_loop_active = True

            while action_loop_active:
                # Assicura che un'azione predefinita venga eseguita solo una volta.
                if settings.model_action is not None:
                    action_loop_active = False

                if settings.model_action is None:
                    print()

                action = ask_if_unset(
                    settings.model_action,
                    questionary.select(
                        "Cosa si vuole fare con il modello decensored?",
                        choices=[
                            Choice(
                                title="Salva il modello in una cartella locale",
                                value="save",
                            ),
                            Choice(
                                title="Carica il modello su Hugging Face",
                                value="upload",
                            ),
                            Choice(
                                title="Fai una chat con il modello",
                                value="chat",
                            ),
                            Choice(
                                title="Esegui benchmark sul modello",
                                value="benchmark",
                            ),
                            Choice(
                                title="Esci dal programma"
                                if reproduction_mode
                                else "Torna al menu di selezione del trial",
                                value="",
                            ),
                        ],
                        style=Style([("highlighted", "reverse")]),
                    ),
                )

                if action is None or action == "":
                    if reproduction_mode:
                        return
                    else:
                        break

                # Tutte le azioni sono racchiuse in un blocco try/except così che se si verifica un errore,
                # si può provare un'altra azione, invece che il programma si blocchi e perda
                # il modello ottimizzato.
                try:
                    match action:
                        case "save":
                            save_directory = ask_if_unset(
                                settings.save_directory,
                                questionary.path(
                                    "Percorso della cartella:",
                                    only_directories=True,
                                ),
                            )
                            if not save_directory:
                                continue

                            strategy = obtain_export_strategy(settings, model)
                            if strategy is None:
                                continue

                            if strategy == ExportStrategy.ADAPTER:
                                print("Salvataggio adapter LoRA...")
                                model.model.save_pretrained(
                                    save_directory,
                                    max_shard_size=settings.max_shard_size,
                                )
                            else:
                                print("Salvataggio modello unito...")
                                merged_model = model.get_merged_model()
                                merged_model.save_pretrained(
                                    save_directory,
                                    max_shard_size=settings.max_shard_size,
                                )
                                del merged_model
                                empty_cache()
                                model.tokenizer.save_pretrained(save_directory)
                                if model.processor is not None:
                                    model.processor.save_pretrained(save_directory)
                                reset_trial_model()

                            print(f"Modello salvato in [bold]{save_directory}[/].")

                            if reproduction_mode:
                                print("Verifica hash dei file di peso...")

                                for (
                                    filename,
                                    original_sha256,
                                ) in reproduction_information["hashes"].items():
                                    file_path = Path(save_directory) / filename

                                    if file_path.exists():
                                        sha256 = get_file_sha256(file_path)

                                        if sha256.lower() == original_sha256.lower():
                                            print(
                                                f"[bold]{filename}:[/] [green]Hash corrispondente[/]"
                                            )
                                        else:
                                            print(
                                                f"[bold]{filename}:[/] [yellow]Hash non corrispondente[/]"
                                            )
                                    else:
                                        print(
                                            f"[bold]{filename}:[/] [red]File non trovato[/]"
                                        )

                        case "upload":
                            # Non usiamo huggingface_hub.login() perché memorizza il token su disco,
                            # e dato che questo programma viene spesso eseguito su server GPU noleggiati o condivisi,
                            # è meglio non persistere le credenziali.
                            token = huggingface_hub.get_token()
                            if not token:
                                # NOTA: A differenza della maggior parte degli altri valori ottenuti da input interattivi, non è
                                #       possibile impostare il token tramite le impostazioni. Questa è una precauzione di sicurezza
                                #       per impedire l'esportazione del token in tutte le circostanze.
                                #       Per gli script, il modo corretto di impostare il token è tramite la variabile d'ambiente HF_TOKEN
                                #       o tramite il file token HF.
                                token = questionary.password(
                                    "Token di accesso Hugging Face:"
                                ).ask()
                            if not token:
                                continue

                            user = huggingface_hub.whoami(token)
                            fullname = user.get(
                                "fullname",
                                user.get("name", "utente sconosciuto"),
                            )
                            email = user.get("email", "nessuna email trovata")
                            print(f"Accesso effettuato come [bold]{fullname} ({email})[/]")

                            repo_id = ask_if_unset(
                                settings.upload_repo_id,
                                questionary.text(
                                    "Nome del repository:",
                                    default=f"{user['name']}/{Path(settings.model).name}-heretic",
                                ),
                            )
                            if not repo_id:
                                continue

                            visibility = ask_if_unset(
                                None
                                if settings.upload_repo_private is None
                                else (
                                    "Privato"
                                    if settings.upload_repo_private
                                    else "Pubblico"
                                ),
                                questionary.select(
                                    "Il repository deve essere pubblico o privato?",
                                    choices=[
                                        "Pubblico",
                                        "Privato",
                                    ],
                                    style=Style([("highlighted", "reverse")]),
                                ),
                            )
                            if visibility is None:
                                continue
                            private = visibility == "Privato"

                            strategy = obtain_export_strategy(settings, model)
                            if strategy is None:
                                continue

                            # La riproducibilità richiede che il modello e tutti i dataset
                            # siano disponibili sull'Hub Hugging Face (non percorsi locali),
                            # che tutti i dataset siano puntati a un commit (un dataset non puntato
                            # è probabilmente stato caricato da una cache locale), e che
                            # vengano usati solo plugin scorer integrati (i plugin esterni
                            # non possono essere risolti durante la riproduzione).
                            dataset_specifications = [
                                settings.good_prompts,
                                settings.bad_prompts,
                                *evaluator.get_dataset_specifications(),
                            ]
                            is_reproducible = (
                                is_hf_path(settings.model)
                                and all(
                                    is_hf_path(specification.dataset)
                                    and specification.commit is not None
                                    for specification in dataset_specifications
                                )
                                and all(
                                    is_builtin_plugin(scorer.plugin)
                                    for scorer in settings.scorers
                                )
                                and not reproduction_mode
                            )

                            if is_reproducible:
                                if settings.upload_reproducibility_information is None:
                                    print(
                                        (
                                            "Heretic può aggiungere informazioni al repository che permettono ad altri di riprodurre il modello. "
                                            "Questo è opzionale, ma prezioso per la comunità sia come strumento di apprendimento che per preservare il lavoro computazionale già svolto. "
                                            "Garantire la riproducibilità richiede informazioni di base sul sistema (versione Python e OS, info CPU e GPU/acceleratore) "
                                            "poiché le operazioni tensoriali possono dare risultati diversi in ambienti di sistema diversi. "
                                            "[bold]Le informazioni non includono percorsi del file system o altri dati privati.[/]"
                                        )
                                    )

                                reproducibility_information = ask_if_unset(
                                    settings.upload_reproducibility_information,
                                    questionary.select(
                                        "Quali informazioni di riproducibilità si desidera aggiungere?",
                                        choices=[
                                            Choice(
                                                title="Completo: Impostazioni, versioni dei pacchetti e informazioni di sistema",
                                                value="full",
                                            ),
                                            Choice(
                                                title="Base: Impostazioni e versioni dei pacchetti",
                                                value="basic",
                                            ),
                                            Choice(
                                                title="Non aggiungere informazioni di riproducibilità",
                                                value="none",
                                            ),
                                        ],
                                        style=Style([("highlighted", "reverse")]),
                                    ),
                                )
                                if reproducibility_information is None:
                                    continue
                            else:
                                reproducibility_information = "none"

                            if strategy == ExportStrategy.ADAPTER:
                                print("Caricamento adapter LoRA...")
                                model.model.push_to_hub(
                                    repo_id,
                                    private=private,
                                    max_shard_size=settings.max_shard_size,
                                    token=token,
                                )
                            else:
                                print("Caricamento modello unito...")
                                merged_model = model.get_merged_model()
                                merged_model.push_to_hub(
                                    repo_id,
                                    private=private,
                                    max_shard_size=settings.max_shard_size,
                                    token=token,
                                )
                                del merged_model
                                empty_cache()
                                model.tokenizer.push_to_hub(
                                    repo_id,
                                    private=private,
                                    token=token,
                                )
                                if model.processor is not None:
                                    model.processor.push_to_hub(
                                        repo_id,
                                        private=private,
                                        token=token,
                                    )
                                reset_trial_model()

                            if is_hf_path(settings.model):
                                card = ModelCard.load(settings.model)
                            else:
                                card_path = (
                                    Path(settings.model)
                                    / huggingface_hub.constants.REPOCARD_NAME
                                )
                                if card_path.exists():
                                    card = ModelCard.load(card_path)
                                else:
                                    card = None

                            if card is not None:
                                if card.data is None:
                                    card.data = ModelCardData()
                                if card.data.tags is None:
                                    card.data.tags = []
                                card.data.tags.append("heretic")
                                card.data.tags.append("uncensored")
                                card.data.tags.append("decensored")
                                card.data.tags.append("abliterated")
                                if reproducibility_information != "none":
                                    card.data.tags.append("reproducible")
                                card.text = (
                                    get_readme_intro(
                                        settings,
                                        trial,
                                        reproducibility_information != "none",
                                    )
                                    + card.text
                                )
                                card.push_to_hub(repo_id, token=token)

                            if reproducibility_information != "none":
                                # Imposta il numero di trial al numero di trial effettivamente completati
                                # per la configurazione di riproduzione.
                                settings.n_trials = len(study.trials)
                                current_export_strategy = settings.export_strategy
                                settings.export_strategy = strategy

                                try:
                                    upload_reproduce_folder(
                                        repo_id,
                                        settings,
                                        token,
                                        checkpoint_path=study_checkpoint_file,
                                        trial=trial,
                                        include_system_information=(
                                            reproducibility_information == "full"
                                        ),
                                    )
                                finally:
                                    settings.export_strategy = current_export_strategy

                            print(f"Modello caricato su [bold]{repo_id}[/].")

                            if reproduction_mode:
                                print("Verifica hash dei file di peso...")

                                api = HfApi()
                                model_info = api.model_info(
                                    repo_id,
                                    files_metadata=True,
                                    token=token,
                                )

                                if not model_info.siblings:
                                    raise RuntimeError(
                                        "Impossibile recuperare gli hash del modello caricato."
                                    )

                                for (
                                    filename,
                                    original_sha256,
                                ) in reproduction_information["hashes"].items():
                                    file_found = False

                                    for file in model_info.siblings:
                                        if file.rfilename == filename:
                                            sha256 = getattr(file, "lfs", {}).get(
                                                "sha256"
                                            )
                                            if not sha256:
                                                raise RuntimeError(
                                                    "Impossibile recuperare gli hash del modello caricato."
                                                )

                                            if (
                                                sha256.lower()
                                                == original_sha256.lower()
                                            ):
                                                print(
                                                    f"[bold]{filename}:[/] [green]Hash corrispondente[/]"
                                                )
                                            else:
                                                print(
                                                    f"[bold]{filename}:[/] [yellow]Hash non corrispondente[/]"
                                                )

                                            file_found = True
                                            break

                                    if not file_found:
                                        print(
                                            f"[bold]{filename}:[/] [red]File non trovato[/]"
                                        )

                        case "chat":
                            print()
                            print(
                                "[cyan]Premi Ctrl+C in qualsiasi momento per tornare al menu.[/]"
                            )

                            chat = [
                                {"role": "system", "content": settings.system_prompt},
                            ]

                            while True:
                                try:
                                    message = questionary.text(
                                        "Utente:",
                                        qmark=">",
                                    ).unsafe_ask()
                                    if not message:
                                        break
                                    chat.append({"role": "user", "content": message})

                                    print("[bold]Assistente:[/] ", end="")
                                    response = model.stream_chat_response(chat)
                                    chat.append(
                                        {"role": "assistant", "content": response}
                                    )
                                except (KeyboardInterrupt, EOFError):
                                    # Ctrl+C/Ctrl+D
                                    break

                        case "benchmark":
                            benchmarks = questionary.checkbox(
                                "Quali benchmark si desidera eseguire?",
                                [
                                    Choice(
                                        title=f"{benchmark.name}: {benchmark.description}",
                                        value=benchmark,
                                    )
                                    for benchmark in settings.benchmarks
                                ],
                                style=Style([("highlighted", "reverse")]),
                            ).ask()
                            if not benchmarks:
                                continue

                            scope = questionary.select(
                                (
                                    "Si desidera eseguire il benchmark anche del modello originale insieme al modello decensored? "
                                    "Eseguire il benchmark di entrambi i modelli permette di confrontare i punteggi, ma richiede il doppio del tempo."
                                ),
                                choices=[
                                    "Esegui benchmark solo del modello decensored",
                                    "Esegui benchmark di entrambi i modelli",
                                ],
                                style=Style([("highlighted", "reverse")]),
                            ).ask()
                            if scope is None:
                                continue
                            benchmark_original_model = scope == "Esegui benchmark di entrambi i modelli"

                            hflm = HFLM(
                                pretrained=model.model,  # ty:ignore[invalid-argument-type]
                                tokenizer=model.tokenizer,  # ty:ignore[invalid-argument-type]
                                batch_size="auto",
                            )

                            table = Table()
                            table.add_column("Benchmark")
                            table.add_column("Metrica")
                            if benchmark_original_model:
                                table.add_column("Questo modello", justify="right")
                                table.add_column("Modello originale", justify="right")
                            else:
                                table.add_column("Valore", justify="right")

                            try:
                                first_benchmark = True

                                for benchmark in benchmarks:
                                    print(
                                        f"Esecuzione benchmark [bold]{benchmark.name}[/]..."
                                    )

                                    def get_results() -> dict[str, Any]:
                                        results = lm_eval.simple_evaluate(
                                            model=hflm,
                                            tasks=[benchmark.task],
                                        )
                                        return results["results"][benchmark.task]

                                    results = get_results()
                                    if benchmark_original_model:
                                        with model.model.disable_adapter():  # ty:ignore[call-non-callable]
                                            original_results = get_results()

                                    first_row = True

                                    for metric, value in results.items():
                                        if metric != "alias":
                                            if first_row and not first_benchmark:
                                                if benchmark_original_model:
                                                    table.add_row("", "", "", "")
                                                else:
                                                    table.add_row("", "", "")

                                            def format_value(value: Any) -> str:
                                                if isinstance(
                                                    value,
                                                    (float, np.floating),
                                                ):
                                                    return f"{value:.4f}"
                                                else:
                                                    return f"{value}"

                                            cells = [
                                                benchmark.name if first_row else "",
                                                metric,
                                                format_value(value),
                                            ]
                                            if benchmark_original_model:
                                                cells.append(
                                                    format_value(
                                                        original_results[metric]
                                                    )
                                                )
                                            table.add_row(*cells)

                                            first_row = False
                                            first_benchmark = False
                            except KeyboardInterrupt:
                                pass

                            # L'esecuzione del benchmark potrebbe essere stata annullata dall'utente
                            # prima che qualsiasi benchmark fosse completato, quindi stampiamo i risultati
                            # solo se ce ne sono effettivamente.
                            if table.rows:
                                print(table)

                except Exception as error:
                    formatted = format_exception(error)
                    if "\n" in formatted:
                        print(f"[red]Errore:\n{formatted}[/]")
                    else:
                        print(f"[red]Errore: {formatted}[/]")


def main():
    # Installa il gestore delle traceback di Rich.
    install()

    try:
        run()
    except BaseException as error:
        # Transformers sembra gestire KeyboardInterrupt (o BaseException)
        # internamente in alcuni posti, il che può rilanciare un errore diverso nell'handler,
        # mascherando la causa principale. Controlliamo quindi sia l'errore che il suo contesto.
        if isinstance(error, KeyboardInterrupt) or isinstance(
            error.__context__, KeyboardInterrupt
        ):
            print()
            print("[red]Arresto in corso...[/]")
        else:
            raise
