# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import hashlib
import json
import os
import platform
import tempfile
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any, TypeVar

import huggingface_hub
import tomli_w
import torch
from datasets import DatasetDict, ReadInstruction, load_dataset, load_from_disk
from datasets.config import DATASET_STATE_JSON_FILENAME
from datasets.download.download_manager import DownloadMode
from datasets.utils.info_utils import VerificationMode
from huggingface_hub.utils import validate_repo_id
from optuna import Trial
from optuna.study import StudyDirection
from optuna.trial import FrozenTrial
from psutil import Process
from questionary import Question
from rich.console import Console

from .config import DatasetSpecification, Settings
from .system import (
    get_accelerator_info_dict,
    get_cpu_info_dict,
    get_heretic_version_info,
    get_python_env_info_dict,
    get_requirements_dict,
    is_xpu_available,
)

T = TypeVar("T")


print = Console(highlight=False).print


def deep_merge_dicts(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """
    Unisce ricorsivamente due dizionari.

    I valori provenienti da `override` hanno la precedenza.
    I dizionari annidati vengono uniti ricorsivamente.
    """
    merged: dict[str, Any] = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge_dicts(merged[key], value)  # type: ignore[arg-type]
        else:
            merged[key] = value
    return merged


def parse_study_direction(optimization: str) -> StudyDirection:
    """
    Converte il valore di ottimizzazione memorizzato come `str` nell'oggetto
    `StudyDirection` richiesto da Optuna.
    """
    if optimization == "none":
        return StudyDirection.NOT_SET
    return StudyDirection[optimization.upper()]


def print_memory_usage():
    def p(label: str, size_in_bytes: int):
        print(f"[grey50]{label}: [bold]{size_in_bytes / (1024**3):.2f} GB[/][/]")
    ram_label = "RAM di sistema residente"
    p(ram_label, Process().memory_info().rss)

    if torch.cuda.is_available():
        count = torch.cuda.device_count()
        allocated = sum(torch.cuda.memory_allocated(device) for device in range(count))
        reserved = sum(torch.cuda.memory_reserved(device) for device in range(count))
        p("VRAM GPU allocata", allocated)
        p("VRAM GPU riservata", reserved)
    elif is_xpu_available():
        count = torch.xpu.device_count()
        allocated = sum(torch.xpu.memory_allocated(device) for device in range(count))
        reserved = sum(torch.xpu.memory_reserved(device) for device in range(count))
        p("Memoria XPU allocata", allocated)
        p("Memoria XPU riservata", reserved)
    elif torch.backends.mps.is_available():
        p("Memoria MPS allocata", torch.mps.current_allocated_memory())
        p("Memoria MPS riservata (driver)", torch.mps.driver_allocated_memory())


def format_duration(seconds: float) -> str:
    seconds = round(seconds)
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)

    if hours > 0:
        return f"{hours}h {minutes}m"
    elif minutes > 0:
        return f"{minutes}m {seconds}s"
    else:
        return f"{seconds}s"


def format_exception(error: Exception) -> str:
    # Percorre la catena causale per trovare un messaggio non vuoto.
    current = error
    while current is not None:
        message = str(current).strip()
        if message:
            return message
        current = current.__cause__ or current.__context__

    # Se non c'è nessun messaggio nell'intera catena causale, usa il traceback completo.
    return traceback.format_exc().strip()


def ask_if_unset(value: T, question: Question, unsafe: bool = False) -> T:
    if value is None:
        if unsafe:
            return question.unsafe_ask()
        else:
            return question.ask()
    else:
        return value


def is_hf_path(path: str) -> bool:
    """Verifica se un percorso si riferisce probabilmente a un repository Hugging Face."""

    # Comportamento come Transformers: i percorsi locali esistenti hanno la precedenza
    # sulla ricerca nel Hub, anche se la stringa del percorso è un ID di repository valido.
    if Path(path).exists():
        return False

    validate_repo_id(path)
    return True


@dataclass
class Prompt:
    system: str
    user: str


def get_split_slice(split_str: str, length: int) -> tuple[int, int]:
    """Risolve una specifica di split in indici assoluti (inizio, fine)."""

    # Il nome dello split è la parte prima della slice, es. "train" in "train[:400]".
    split_name = split_str.split("[")[0]

    # Associa lo split al suo numero di esempi (righe).
    name_to_length = {split_name: length}

    # Converte le istruzioni in indici assoluti e seleziona la prima.
    absolute_instruction = ReadInstruction.from_spec(split_str).to_absolute(
        name_to_length
    )[0]

    return absolute_instruction.from_, absolute_instruction.to


def load_prompts(
    settings: Settings,
    specification: DatasetSpecification,
) -> list[Prompt]:
    path = specification.dataset
    split_str = specification.split

    if os.path.isfile(path):
        # File di testo semplice con un prompt per riga. Le righe vuote vengono ignorate.
        with open(path, encoding="utf-8") as file:
            prompts = [line.strip() for line in file if line.strip()]

        # Lo split è opzionale per i file di testo. Se fornito, seleziona un sottoinsiomo
        # delle righe usando la notazione delle slice (es. "[:400]"). Viene preposto un nome
        # di split sintetico perché ReadInstruction si aspetta uno split con nome.
        if split_str is not None:
            start, end = get_split_slice(f"_{split_str}", len(prompts))
            prompts = prompts[start:end]
    else:
        # Tutte le sorgenti di dataset richiedono uno split esplicito e una colonna.
        if split_str is None:
            raise ValueError(f'The "split" field is required for datasets: {path}')

        if specification.column is None:
            raise ValueError(f'The "column" field is required for datasets: {path}')

        if is_hf_path(path):
            # Fissa all'ultimo commit se non già impostato, in modo che la versione
            # esatta del dataset venga registrata per la riproducibilità.
            if specification.commit is None:
                try:
                    specification.commit = huggingface_hub.dataset_info(path).sha
                except Exception as error:
                    # Il recupero dell'hash del commit richiede accesso a Internet, ma il
                    # dataset stesso potrebbe essere completamente memorizzato nella cache locale.
                    # Procede senza fissare; un dataset non fissato disabilita l'offerta di
                    # riproducibilità durante il caricamento.
                    print(
                        f"[yellow]Attenzione: impossibile recuperare l'hash dell'ultimo commit per il dataset [bold]{path}[/] ({error}). "
                        "La versione del dataset non verrà fissata.[/]"
                    )
            dataset = load_dataset(
                path,
                revision=specification.commit,
                split=split_str,
            )
        elif Path(path, DATASET_STATE_JSON_FILENAME).exists():
            # Dataset salvato con datasets.save_to_disk; richiede una gestione speciale.
            # Il percorso dovrebbe essere la sottodirectory per uno split specifico.
            dataset = load_from_disk(path)
            assert not isinstance(dataset, DatasetDict), (
                "Loading dataset dicts is not supported"
            )
            # Analizza le istruzioni di split e le applica.
            start, end = get_split_slice(split_str, len(dataset))
            dataset = dataset[start:end]
        else:
            # Il percorso dovrebbe essere una directory locale.
            dataset = load_dataset(
                path,
                split=split_str,
                # Non richiede il numero di esempi (righe) per split predefinito.
                verification_mode=VerificationMode.NO_CHECKS,
                # Ma non usa dati dalla cache, perché il dataset potrebbe essere cambiato su disco.
                download_mode=DownloadMode.FORCE_REDOWNLOAD,
            )

        prompts = list(dataset[specification.column])

    if specification.prefix:
        prompts = [f"{specification.prefix} {prompt}" for prompt in prompts]

    if specification.suffix:
        prompts = [f"{prompt} {specification.suffix}" for prompt in prompts]

    system_prompt = (
        settings.system_prompt
        if specification.system_prompt is None
        else specification.system_prompt
    )

    return [
        Prompt(
            system=system_prompt,
            user=prompt,
        )
        for prompt in prompts
    ]


def batchify(items: list[T], batch_size: int) -> list[list[T]]:
    return [items[i : i + batch_size] for i in range(0, len(items), batch_size)]


def get_trial_parameters(trial: Trial | FrozenTrial) -> dict[str, str]:
    params = {}

    direction_index = trial.user_attrs["direction_index"]
    params["direction_index"] = (
        "per layer" if (direction_index is None) else f"{direction_index:.2f}"
    )

    for component, parameters in trial.user_attrs["parameters"].items():
        for name, value in parameters.items():
            params[f"{component}.{name}"] = f"{value:.2f}"

    return params


def get_readme_intro(
    settings: Settings,
    trial: Trial | FrozenTrial,
    contains_reproducibility_information: bool,
) -> str:
    if is_hf_path(settings.model):
        model_link = f"[{settings.model}](https://huggingface.co/{settings.model})"
    else:
        # Nasconde il percorso, che potrebbe contenere informazioni private.
        model_link = "un modello"

    scores_raw = trial.user_attrs["scores"]
    scores_by_name: dict[str, dict[str, Any]] = {}
    score_names: list[str] = []
    for score in scores_raw:
        name = score["name"]
        scores_by_name[name] = score
        score_names.append(name)

    score_rows = "\n".join(
        [
            (
                f"| **{name}** | "
                f"{scores_by_name[name]['score']['md_display']} | "
                f"{scores_by_name[name]['baseline']['md_display']} |"
            )
            for name in score_names
        ]
    )

    if contains_reproducibility_information:
        reproducibility_instructions = """
> [!TIP]
> **Questo modello è riproducibile!**
>
> Consulta il [README](reproduce/README.md) nella cartella `reproduce` per maggiori informazioni.
"""
    else:
        reproducibility_instructions = ""

    return f"""# Questa è una versione decensorizzata di {
        model_link
    }, realizzata con [Heretic](https://heretic-project.org) v{version("heretic-llm")}
{reproducibility_instructions}
## Parametri di abliterator

| Parametro | Valore |
| :-------- | :---: |
{
        chr(10).join(
            [
                f"| **{name}** | {value} |"
                for name, value in get_trial_parameters(trial).items()
            ]
        )
    }

## Prestazioni

| Metrica | Questo modello | Modello originale ({model_link}) |
| :----- | :--------: | :---------------------------: |
{score_rows}

-----

"""


def generate_config_toml(settings: Settings) -> str:
    """Serializza l'oggetto Settings completo in TOML."""

    return tomli_w.dumps(settings.model_dump(exclude_none=True))


def generate_requirements_txt() -> str:
    """Raccoglie le dipendenze dirette del progetto come stringa formattata."""

    requirements = [
        f"{package}=={version}" for package, version in get_requirements_dict().items()
    ]
    return "\n".join(requirements) + "\n"


def format_hf_link(
    path: str,
    commit: str | None = None,
    is_dataset: bool = False,
) -> str:
    prefix = "datasets/" if is_dataset else ""
    base_url = f"https://huggingface.co/{prefix}{path}"
    link = f"[{path}]({base_url})"

    if commit:
        commit_url = f"{base_url}/commit/{commit}"
        link += f" (Commit: [`{commit[:7]}`]({commit_url}))"

    return link


def generate_reproduce_readme(
    settings: Settings,
    checkpoint_filename: str,
    trial: Trial | FrozenTrial,
    include_system_information: bool,
) -> str:
    """Genera il contenuto del file README.md per la cartella reproduce/."""

    heterogeneous_warning = ""

    if include_system_information:
        if torch.cuda.is_available():
            count = torch.cuda.device_count()
            if count > 1:
                device_names = {torch.cuda.get_device_name(i) for i in range(count)}
                if len(device_names) > 1:
                    heterogeneous_warning = """
> [!WARNING]
> **GPU eterogenee**
>
> Questo modello è stato generato utilizzando più GPU non identiche. Quando le operazioni vengono distribuite su GPU diverse
> (es. tramite `device_map='auto'`), possono verificarsi comportamenti non deterministici.
>
> La riproducibilità *non può* essere garantita in questo ambiente.
"""

        cpu = get_cpu_info_dict()
        python_env = get_python_env_info_dict()

        accelerators = get_accelerator_info_dict()
        if accelerators["type"] is None:
            accelerator_report = "**Nessuna GPU o altro acceleratore rilevato.**"
        else:
            devices = accelerators["devices"]
            total_vram = sum(device.get("vram_gb", 0) for device in devices)
            vram_suffix = f" ({total_vram:.2f} GB di VRAM totale)" if total_vram > 0 else ""
            accelerator_lines = [
                f"- **{accelerators['type']}:** Rilevati {len(devices)} dispositivi{vram_suffix}"
            ]

            if accelerators.get("api_name") and accelerators.get("api_version"):
                accelerator_lines.append(
                    f"  - **{accelerators['api_name']}:** {accelerators['api_version']}"
                )

            if accelerators.get("driver_version"):
                accelerator_lines.append(
                    f"  - **Versione driver:** {accelerators['driver_version']}"
                )

            accelerator_lines.append("- **Dispositivi:**")
            for i, device in enumerate(devices):
                vram = f" ({device['vram_gb']:.2f} GB)" if device.get("vram_gb") else ""
                accelerator_lines.append(
                    f"  - **{accelerators['type']} {i}:** {device['name']}{vram}"
                )
            accelerator_report = "\n".join(accelerator_lines)

        system_report = f"""## Sistema

- **Python:** {python_env["version"]} ({python_env["implementation"]}, {python_env["compiler"]}) [{python_env["environment"]}]
- **Sistema operativo:** {platform.platform()} ({platform.machine()})
- **CPU:** {cpu["brand"] or "Sconosciuta"}

### Acceleratori

{accelerator_report}

"""
        system_instructions = (
            "1. Assicurati che il tuo sistema corrisponda alle specifiche nella sezione **Sistema** sopra. "
            "La riproducibilità esatta è garantita solo se tutti gli aspetti del tuo sistema sono identici a quelli su cui il modello è stato originariamente generato.\n"
        )
    else:
        system_report = ""
        system_instructions = ""

    version_info = get_heretic_version_info()
    origin_warning = ""
    if not version_info.is_standard_pypi:
        if version_info.origin and version_info.origin.startswith("Git"):
            repo_info = version_info.origin.split("Git (")[1].rstrip(")")
            origin_warning = f"""
> [!IMPORTANT]
> **Installazione Git**
>
> Questo sistema ha installato Heretic da un repository Git: {repo_info}
>
> Per riprodurre il modello, devi installare Heretic da questo esatto repository e commit.
"""
        elif version_info.origin == "Local":
            origin_warning = """
> [!WARNING]
> **Codice locale**
>
> Questo sistema ha installato Heretic da una directory locale o un file wheel. Potrebbe essere stato eseguito codice non commesso o sperimentale.
>
> La riproducibilità *non può* essere garantita in questo ambiente.
"""
        else:
            origin_warning = """
> [!WARNING]
> **Installazione non standard**
>
> Questo sistema ha installato Heretic da una sorgente sconosciuta non standard.
>
> La riproducibilità *non può* essere garantita in questo ambiente.
"""

    pytorch_version = torch.__version__
    pytorch_install_command = f"pip install torch=={pytorch_version}"
    if "+" in pytorch_version:
        suffix = pytorch_version.split("+")[1]
        if suffix:
            pytorch_install_command += (
                f" --index-url https://download.pytorch.org/whl/{suffix}"
            )

    trial_scores = trial.user_attrs["scores"]
    score_lines = "\n".join(
        (
            f"- **{score['name']}:** {score['score']['md_display']}"
            f" (baseline: {score['baseline']['md_display']})"
        )
        for score in trial_scores
    )

    return f"""# Guida alla riproduzione

Questa cartella contiene le informazioni e le risorse necessarie per riprodurre i risultati ottenuti durante questa esecuzione di Heretic.{heterogeneous_warning}{origin_warning}

## Modelli

- **Modello base:** {format_hf_link(settings.model, settings.model_commit)}

## Dataset

- **Prompt buoni:** {format_hf_link(settings.good_prompts.dataset, settings.good_prompts.commit, is_dataset=True)}
- **Prompt cattivi:** {format_hf_link(settings.bad_prompts.dataset, settings.bad_prompts.commit, is_dataset=True)}

## Prova selezionata

- **Numero della prova:** {trial.user_attrs["index"]}
{score_lines}

{system_report}## Ambiente

- **Heretic:** v{version_info.version}{f" (Origine: {version_info.origin})" if version_info.origin else ""}
- **PyTorch:** {pytorch_version}
- **Altre dipendenze:** Vedere [`requirements.txt`](requirements.txt).

## Contenuto di questa cartella

- [`requirements.txt`](requirements.txt): Le versioni esatte di tutti i pacchetti Python.
- [`config.toml`](config.toml): La configurazione esatta utilizzata, incluso il seed RNG.
- [`{checkpoint_filename}`]({checkpoint_filename}): Il journal dello studio Optuna contenente la cronologia di tutte le prove.
- [`SHA256SUMS`](SHA256SUMS): Hash crittografici per tutti i file dei pesi.
- [`reproduce.json`](reproduce.json): Un file leggibile dalla macchina contenente tutte le informazioni di riproducibilità.

## Come riprodurre

> [!TIP]
> Puoi automatizzare questo processo, incluso tutti i passaggi di verifica, scaricando il file `reproduce.json` ed eseguendo
> `heretic --reproduce reproduce.json`.

{system_instructions}1. Installa la versione esatta di Heretic indicata nella sezione **Ambiente** sopra, dalla sua sorgente originale.
1. Installa i pacchetti elencati in `requirements.txt`: `pip install -r requirements.txt`
1. Installa la versione corretta di PyTorch: `{pytorch_install_command}`
1. Posiziona il `config.toml` fornito nella tua directory di lavoro.
1. Esegui Heretic senza alcun argomento aggiuntivo: `heretic`
1. Attendi che l'esecuzione termini, poi seleziona la prova **{trial.user_attrs["index"]}** ed esporta il modello.
1. Verifica che i file dei pesi siano stati riprodotti esattamente confrontando i loro hash SHA-256 con quelli in `SHA256SUMS`:
   `sha256sum -c SHA256SUMS` (o consulta gli hash online se li hai caricati su Hugging Face)

> [!TIP]
> Per utilizzare il journal dello studio Optuna incluso `{checkpoint_filename}`, posizionalo nella directory dei checkpoint (solitamente `checkpoints/`) prima di eseguire Heretic.
>
> Questo ti permette di esportare altri modelli dalla fronte di Pareto, o di eseguire prove aggiuntive senza dover rieseguire le prove memorizzate.
"""


def generate_reproduce_json(
    settings: Settings,
    trial: Trial | FrozenTrial,
    timestamp: str,
    uploaded_model_hashes: dict[str, str],
    include_system_information: bool,
) -> str:
    """Genera il contenuto del file reproduce.json per la cartella reproduce/."""

    version_info = get_heretic_version_info()

    data = {
        # Versione 3: schema basato su plugin con punteggi generici/punteggi baseline.
        "version": "3",
        "timestamp": timestamp,
        "system": None,  # Definito qui per preservare l'ordine di inserimento.
        "environment": {
            "heretic": {
                "version": version_info.version,
                "is_standard_pypi": version_info.is_standard_pypi,
                "metadata": version_info.metadata,
            },
            "pytorch_version": torch.__version__,
            "requirements": get_requirements_dict(),
        },
        "settings": settings.model_dump(),
        "parameters": {
            "direction_index": trial.user_attrs["direction_index"],
            "abliteration_parameters": trial.user_attrs["parameters"],
        },
        "scores": trial.user_attrs["scores"],
        "hashes": uploaded_model_hashes,
    }

    if include_system_information:
        data["system"] = {
            "python": get_python_env_info_dict(),
            "os": {
                "platform": platform.platform(),
                "machine": platform.machine(),
            },
            "cpu": get_cpu_info_dict(),
            "accelerators": get_accelerator_info_dict(),
        }
    else:
        del data["system"]

    return json.dumps(data, indent=4)


def generate_sha256sums(hashes: dict[str, str]) -> str:
    """Genera il contenuto di un file SHA256SUMS compatibile con GNU Coreutils."""

    lines = []

    for filename, sha256 in sorted(hashes.items()):
        # Usa '*' per indicare la modalità binaria per i pesi del modello.
        lines.append(f"{sha256} *{filename}")

    return "\n".join(lines) + "\n"


# TODO: Sostituire questo con hashlib.file_digest quando dropperemo il supporto per Python 3.10.
def get_file_sha256(file_path: str | Path) -> str:
    hash = hashlib.sha256()

    with open(file_path, "rb") as file:
        # Legge il file in blocchi da 64 kB.
        for block in iter(lambda: file.read(65536), b""):
            hash.update(block)

    return hash.hexdigest()


def create_reproduce_folder(
    path: Path,
    settings: Settings,
    checkpoint_path: str | Path,
    trial: Trial | FrozenTrial,
    uploaded_model_hashes: dict[str, str],
    include_system_information: bool,
):
    reproduce_dir = path / "reproduce"
    reproduce_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_filename = Path(checkpoint_path).name

    # Recupera l'hash del commit per il modello base.
    settings.model_commit = huggingface_hub.model_info(settings.model).sha

    # Rimuove i microsecondi e il fuso orario per un formato pulito.
    timestamp = (
        datetime.now(timezone.utc).replace(microsecond=0, tzinfo=None).isoformat()
    )

    (reproduce_dir / "requirements.txt").write_text(
        generate_requirements_txt(),
        encoding="utf-8",
    )

    (reproduce_dir / "config.toml").write_text(
        generate_config_toml(settings),
        encoding="utf-8",
    )

    if uploaded_model_hashes:
        (reproduce_dir / "SHA256SUMS").write_text(
            generate_sha256sums(uploaded_model_hashes),
            encoding="utf-8",
        )

    (reproduce_dir / "reproduce.json").write_text(
        generate_reproduce_json(
            settings,
            trial,
            timestamp=timestamp,
            uploaded_model_hashes=uploaded_model_hashes,
            include_system_information=include_system_information,
        ),
        encoding="utf-8",
    )

    (reproduce_dir / "README.md").write_text(
        generate_reproduce_readme(
            settings,
            checkpoint_filename,
            trial,
            include_system_information=include_system_information,
        ),
        encoding="utf-8",
    )

    # Copia il journal dello studio Optuna.
    checkpoint_file = Path(checkpoint_path)
    if checkpoint_file.exists():
        (reproduce_dir / checkpoint_file.name).write_bytes(checkpoint_file.read_bytes())


def upload_reproduce_folder(
    repo_id: str,
    settings: Settings,
    token: str,
    checkpoint_path: str | Path,
    trial: Trial | FrozenTrial,
    include_system_information: bool,
):
    api = huggingface_hub.HfApi()
    info = api.model_info(repo_id=repo_id, files_metadata=True, token=token)

    if not info.siblings:
        raise RuntimeError("Could not fetch uploaded model hashes.")

    # Per i pesi, ci interessa solo safetensors.
    weight_extensions = (".safetensors",)

    uploaded_model_hashes = {}

    for file in info.siblings:
        if file.rfilename.endswith(weight_extensions):
            sha256 = getattr(file, "lfs", {}).get("sha256")
            if not sha256:
                raise RuntimeError("Could not fetch uploaded model hashes.")
            uploaded_model_hashes[file.rfilename] = sha256

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        create_reproduce_folder(
            tmp_path,
            settings,
            checkpoint_path=checkpoint_path,
            trial=trial,
            uploaded_model_hashes=uploaded_model_hashes,
            include_system_information=include_system_information,
        )

        reproduce_dir = tmp_path / "reproduce"
        for file_path in reproduce_dir.iterdir():
            if file_path.is_file():
                huggingface_hub.upload_file(
                    path_or_fileobj=str(file_path),
                    path_in_repo=f"reproduce/{file_path.name}",
                    repo_id=repo_id,
                    token=token,
                )
