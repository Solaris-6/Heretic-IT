# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import json
import platform
import random
import shutil
from contextlib import closing
from dataclasses import asdict
from enum import IntEnum
from pathlib import Path
from typing import Any, cast
from urllib.request import urlopen

import cpuinfo
import questionary
import torch
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.utils import (
    GatedRepoError,
    disable_progress_bars,
    enable_progress_bars,
)
from questionary import Choice, Style
from rich.table import Table

from .config import Settings
from .system import (
    get_accelerator_info_dict,
    get_heretic_version_info,
    get_requirements_dict,
)
from .utils import ask_if_unset, print


def collect_reproducibles(path: str):
    """Raccoglie i file reproduce.json da Hugging Face e li memorizza nella directory specificata."""
    print(
        f"Raccolta dei file [bold]reproduce.json[/] da Hugging Face e salvataggio in [bold]{path}[/]..."
    )
    print()

    api = HfApi()

    models = api.list_models(
        filter=["heretic", "reproducible"],
        sort="created_at",
        expand=["gated", "tags"],
    )

    found = 0
    downloaded = 0

    # Stiamo scaricando solo file piccoli, quindi le barre di progresso sono solo rumore.
    disable_progress_bars()

    try:
        for model in models:
            # Ignora i repository contenenti quantizzazioni.
            if model.tags is not None and "gguf" in model.tags:
                continue

            if model.gated:
                try:
                    api.auth_check(model.id, repo_type="model")
                except GatedRepoError:
                    continue

            print(f"[bold]{model.id}[/]...", end="")

            user, repository = model.id.split("/")

            paths_info = api.get_paths_info(
                model.id,
                "reproduce/reproduce.json",
                expand=True,
            )
            # Il file reproduce.json potrebbe non esistere nel repository
            # nonostante la presenza dei tag pertinenti.
            if not paths_info:
                print(" [yellow]reproduce.json non trovato[/]")
                continue

            found += 1

            commit_hash = paths_info[0].last_commit.oid

            file_path = (
                Path(path)
                / "huggingface.co"
                / user
                / f"{repository}-{commit_hash[:7]}.json"
            )
            if file_path.exists():
                print(" già memorizzato")
                continue

            cache_path = hf_hub_download(
                model.id,
                "reproduce/reproduce.json",
            )

            file_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(cache_path, file_path)
            print(" [green]scaricato[/]")

            downloaded += 1
    finally:
        enable_progress_bars()

    print()
    print(f"Trovati: [bold]{found}[/] file")
    print(f"Scaricati: [bold]{downloaded}[/] file")
    print(f"Gia memorizzati: [bold]{found - downloaded}[/] file")


def load_reproduction_information(path: str) -> dict[str, Any]:
    """Carica le informazioni di riproduzione da un file JSON locale o remoto."""
    if path.lower().startswith(("http://", "https://")):
        # Il percorso e un URL web.

        # Ottieni l'URL di download diretto.
        path = path.replace("/blob/", "/raw/")  # Hugging Face, GitHub
        path = path.replace("/src/branch/", "/raw/branch/")  # Codeberg

        with closing(urlopen(path)) as response:
            json_str = response.read().decode("utf-8")
    else:
        # Il percorso e (presumibilmente) un percorso del file system locale.
        json_str = Path(path).read_text(encoding="utf-8")

    return json.loads(json_str)


class MismatchSeverity(IntEnum):
    """Livelli di gravita per le discrepanze di versione."""
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4

    def __rich__(self) -> str:
        match self:
            case MismatchSeverity.LOW:
                return "[green]bassa[/]"
            case MismatchSeverity.MEDIUM:
                return "[yellow]media[/]"
            case MismatchSeverity.HIGH:
                return "[red]alta[/]"
            case MismatchSeverity.CRITICAL:
                return "[bold red]critica[/]"
            case _:
                raise ValueError(f"unknown MismatchSeverity value: {self}")


def get_package_mismatch_severity(package_name: str) -> MismatchSeverity:
    """Determina la gravita di una discrepanza per un dato pacchetto."""
    if package_name in [
        "heretic-llm",
    ]:
        return MismatchSeverity.CRITICAL
    elif package_name in [
        "torch",
        "transformers",
    ]:
        return MismatchSeverity.HIGH
    elif package_name in [
        "accelerate",
        "bitsandbytes",
        "kernels",
        "optuna",
        "peft",
        "tokenizers",
        "triton",
    ]:
        return MismatchSeverity.MEDIUM
    else:
        return MismatchSeverity.LOW


def format_version_information(version_information: dict[str, Any]) -> str:
    """Formatta le informazioni di versione in una stringa leggibile."""
    version = version_information["version"]
    metadata = version_information["metadata"]

    if "type" in metadata:
        match metadata["type"]:
            case "pypi":
                return version
            case "git":
                return f"{version}-git+{metadata['url']}@{metadata['commit_hash']}"
            case "local":
                # Aggiunge un numero casuale per garantire che due installazioni locali
                # siano sempre considerate versioni diverse.
                return f"{version}-local-{random.randint(2**16, 2**17)}"
            case _:
                raise ValueError(
                    f"unknown metadata.type value in version information: {metadata['type']}"
                )
    else:
        return f"{version}-unknown-{random.randint(2**16, 2**17)}"


def check_environment(
    settings: Settings,
    reproduction_information: dict[str, Any],
) -> bool | None:
    """Verifica l'ambiente locale rispetto a quello utilizzato per la riproduzione."""
    mismatch_severity: MismatchSeverity | None = None

    system_mismatches = []
    package_mismatches = []

    def verify(
        mismatch_list: list[tuple[str, Any, Any, MismatchSeverity]],
        name: str,
        this: Any,
        original: Any,
        severity: MismatchSeverity,
    ):
        """Verifica se due valori corrispondono e registra la discrepanza se necessario."""
        nonlocal mismatch_severity
        if this != original:
            mismatch_list.append((name, this, original, severity))
            if mismatch_severity is None:
                mismatch_severity = severity
            else:
                mismatch_severity = max(severity, mismatch_severity)

    if "system" in reproduction_information:
        system = reproduction_information["system"]

        verify(
            system_mismatches,
            "Versione Python",
            platform.python_version(),
            system["python"]["version"],
            MismatchSeverity.LOW,
        )

        verify(
            system_mismatches,
            "Sistema operativo",
            platform.platform(),
            system["os"]["platform"],
            MismatchSeverity.LOW,
        )

        verify(
            system_mismatches,
            "CPU",
            cpuinfo.get_cpu_info().get("brand_raw"),
            system["cpu"]["brand"],
            MismatchSeverity.LOW,
        )

        accelerators = get_accelerator_info_dict()

        verify(
            system_mismatches,
            "Tipo di acceleratore",
            accelerators["type"],
            system["accelerators"]["type"],
            MismatchSeverity.HIGH,
        )

        if (
            accelerators["type"]
            and accelerators["type"] == system["accelerators"]["type"]
        ):
            verify(
                system_mismatches,
                accelerators["api_name"],
                accelerators["api_version"],
                system["accelerators"]["api_version"],
                MismatchSeverity.MEDIUM,
            )
            verify(
                system_mismatches,
                "Versione driver",
                accelerators["driver_version"],
                system["accelerators"]["driver_version"],
                MismatchSeverity.MEDIUM,
            )
            verify(
                system_mismatches,
                "Dispositivi",
                "\n".join([device["name"] for device in accelerators["devices"]]),
                "\n".join(
                    [device["name"] for device in system["accelerators"]["devices"]]
                ),
                MismatchSeverity.MEDIUM,
            )

    else:
        print(
            (
                "[yellow]Il file JSON fornito non contiene informazioni sul sistema. "
                "Alcuni parametri di sistema possono influenzare la riproducibilita, "
                "ma a causa della mancanza di informazioni di sistema, "
                "Heretic non puo verificare che tali parametri corrispondano all'ambiente originale. "
                "La riproduzione potrebbe o potrebbe non produrre un modello identico byte per byte.[/]"
            )
        )

    requirements = get_requirements_dict()
    requirements["heretic-llm"] = format_version_information(
        asdict(get_heretic_version_info())
    )
    requirements["torch"] = torch.__version__

    original_requirements = reproduction_information["environment"]["requirements"]
    original_requirements["heretic-llm"] = format_version_information(
        reproduction_information["environment"]["heretic"]
    )
    original_requirements["torch"] = reproduction_information["environment"][
        "pytorch_version"
    ]

    package_names = sorted(requirements.keys() | original_requirements.keys())

    for package_name in package_names:
        verify(
            package_mismatches,
            package_name,
            requirements.get(package_name),
            original_requirements.get(package_name),
            get_package_mismatch_severity(package_name),
        )

    if system_mismatches or package_mismatches:
        print()
        print(
            (
                "[yellow]Il tuo ambiente locale non corrisponde perfettamente all'ambiente "
                "utilizzato per produrre il modello originale. I seguenti componenti differiscono:[/]"
            )
        )

    if system_mismatches:
        table = Table()
        table.add_column("Componente")
        table.add_column("Questo sistema", overflow="fold")
        table.add_column("Sistema originale", overflow="fold")
        table.add_column("Gravita", width=8)

        for component, this, original, severity in system_mismatches:
            table.add_row(f"[bold]{component}[/]", this, original, severity)

        print()
        print("[bold]Discrepanze di Sistema[/]")
        print(table)

    if package_mismatches:
        table = Table()
        table.add_column("Pacchetto")
        table.add_column("Questo sistema", overflow="fold")
        table.add_column("Sistema originale", overflow="fold")
        table.add_column("Gravita", width=8)

        for package, this, original, severity in package_mismatches:
            table.add_row(f"[bold]{package}[/]", this, original, severity)

        print()
        print("[bold]Discrepanze di Pacchetti[/]")
        print(table)

    if system_mismatches or package_mismatches:
        print()
        print(
            (
                f"C'e una possibilita {cast(MismatchSeverity, mismatch_severity).__rich__()} "
                "che la riproduzione non produrra un modello identico byte per byte. "
                "Tuttavia, il modello risultante si comportera molto probabilmente in modo simile "
                "al modello originale."
            )
        )

        if settings.ignore_mismatches is None:
            print()

        return ask_if_unset(
            settings.ignore_mismatches,
            questionary.select(
                "Come vorresti procedere?",
                choices=[
                    Choice(
                        title="Tentare comunque di riprodurre il modello",
                        value=True,
                    ),
                    Choice(
                        title="Uscire dal programma",
                        value=False,
                    ),
                ],
                style=Style([("highlighted", "reverse")]),
            ),
        )
    else:
        # Non ci sono discrepanze, quindi non c'e nulla da confermare.
        return True
