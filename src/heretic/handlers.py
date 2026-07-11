# SPDX-License-Identifier: AGPL-3.0-or-later
# Handler estratti da main.py per ridurre la complessita della funzione run().

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

import huggingface_hub
import numpy as np
import questionary
from huggingface_hub import HfApi, ModelCard, ModelCardData
from questionary import Choice, Style
from rich.table import Table

from .config import ExportStrategy
from .system import empty_cache
from .utils import (
    ask_if_unset,
    format_exception,
    get_file_sha256,
    get_readme_intro,
    is_hf_path,
    print,
    upload_reproduce_folder,
)

if TYPE_CHECKING:
    from .config import Settings
    from .evaluator import Evaluator
    from .main import obtain_export_strategy
    from .model import Model
    from optuna.trial import FrozenTrial


def handle_save(
    settings: Settings,
    model: Model,
    trial: FrozenTrial,
    reset_trial_model: Any,
    reproduction_mode: bool,
    reproduction_information: dict[str, Any] | None,
    study_checkpoint_file: str,
    obtain_export_strategy: Any,
) -> bool:
    """Gestisce il salvataggio del modello. Restituisce True per continuare."""
    save_directory = ask_if_unset(
        settings.save_directory,
        questionary.path(
            "Percorso della cartella:",
            only_directories=True,
        ),
    )
    if not save_directory:
        return False

    strategy = obtain_export_strategy(settings, model)
    if strategy is None:
        return False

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

    if reproduction_mode and reproduction_information:
        _verify_hashes_local(
            save_directory, reproduction_information["hashes"]
        )

    return True


def handle_upload(
    settings: Settings,
    model: Model,
    evaluator: Evaluator,
    trial: FrozenTrial,
    reset_trial_model: Any,
    reproduction_mode: bool,
    reproduction_information: dict[str, Any] | None,
    study_checkpoint_file: str,
    obtain_export_strategy: Any,
) -> bool:
    """Gestisce il caricamento su Hugging Face. Restituisce True per continuare."""
    from .plugin import is_builtin_plugin

    token = huggingface_hub.get_token()
    if not token:
        token = questionary.password(
            "Token di accesso Hugging Face:"
        ).ask()
    if not token:
        return False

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
        return False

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
        return False
    private = visibility == "Privato"

    strategy = obtain_export_strategy(settings, model)
    if strategy is None:
        return False

    reproducibility_information = _get_reproducibility_info(
        settings, evaluator, reproduction_mode
    )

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

    _upload_card_and_reproduce(
        settings, model, trial, repo_id, token,
        reproducibility_information, study_checkpoint_file,
    )

    print(f"Modello caricato su [bold]{repo_id}[/].")

    if reproduction_mode and reproduction_information:
        _verify_hashes_remote(repo_id, reproduction_information["hashes"], token)

    return True


def handle_chat(settings: Settings, model: Model) -> bool:
    """Gestisce la chat interattiva. Restituisce True per continuare."""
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
            break

    return True


def handle_benchmark(settings: Settings, model: Model) -> bool:
    """Gestisce l'esecuzione dei benchmark. Restituisce True per continuare."""
    # Lazy-import di lm_eval per risparmiare 1-3s all'avvio
    import lm_eval
    from lm_eval.models.huggingface import HFLM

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
        return True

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
        return True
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

    if table.rows:
        print(table)

    return True


# ── Funzioni di utilita ──────────────────────────────────────────────────


def _verify_hashes_local(save_directory: str, hashes: dict[str, str]) -> None:
    """Verifica gli hash dei file salvati localmente."""
    print("Verifica hash dei file di peso...")

    for filename, original_sha256 in hashes.items():
        file_path = Path(save_directory) / filename

        if file_path.exists():
            sha256 = get_file_sha256(file_path)

            if sha256.lower() == original_sha256.lower():
                print(f"[bold]{filename}:[/] [green]Hash corrispondente[/]")
            else:
                print(f"[bold]{filename}:[/] [yellow]Hash non corrispondente[/]")
        else:
            print(f"[bold]{filename}:[/] [red]File non trovato[/]")


def _verify_hashes_remote(repo_id: str, hashes: dict[str, str], token: str) -> None:
    """Verifica gli hash dei file caricati su HF."""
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

    for filename, original_sha256 in hashes.items():
        file_found = False

        for file in model_info.siblings:
            if file.rfilename == filename:
                sha256 = getattr(file, "lfs", {}).get("sha256")
                if not sha256:
                    raise RuntimeError(
                        "Impossibile recuperare gli hash del modello caricato."
                    )

                if sha256.lower() == original_sha256.lower():
                    print(f"[bold]{filename}:[/] [green]Hash corrispondente[/]")
                else:
                    print(f"[bold]{filename}:[/] [yellow]Hash non corrispondente[/]")

                file_found = True
                break

        if not file_found:
            print(f"[bold]{filename}:[/] [red]File non trovato[/]")


def _get_reproducibility_info(
    settings: Settings, evaluator: Evaluator, reproduction_mode: bool
) -> str:
    """Chiede all'utente il livello di informazioni di riproducibilita."""
    from .plugin import is_builtin_plugin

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

    if not is_reproducible:
        return "none"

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
    return reproducibility_information or "none"


def _upload_card_and_reproduce(
    settings: Settings,
    model: Model,
    trial: FrozenTrial,
    repo_id: str,
    token: str,
    reproducibility_information: str,
    study_checkpoint_file: str,
) -> None:
    """Carica la ModelCard e le info di riproducibilita."""
    from .utils import get_readme_intro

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
        settings.n_trials = len(settings.n_trials)  # placeholder
        current_export_strategy = settings.export_strategy
        settings.export_strategy = settings.export_strategy  # placeholder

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
