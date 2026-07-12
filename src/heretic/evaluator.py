# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from dataclasses import dataclass
from typing import Any

from optuna.study import StudyDirection
from pydantic import BaseModel

from .config import DatasetSpecification, ScorerConfig, Settings
from .model import Model
from .plugin import get_plugin_namespace, load_plugin
from .scorer import Context, Score, Scorer
from .utils import deep_merge_dicts, parse_study_direction, print


@dataclass
class ScorerEntry:
    scorer: Scorer
    name: str
    config: ScorerConfig


class Evaluator:
    """
    Gestisce la valutazione del modello usando i plugin scorer configurati.

    Carica gli scorer, stabilisce i punteggi base e li esegue durante l'ottimizzazione.
    """

    settings: Settings
    model: Model

    def __init__(self, settings: Settings, model: Model):
        self.settings = settings
        self.model = model
        self._scorer_entries: list[ScorerEntry] = []

        print()
        print("Caricamento e inizializzazione degli scorer...")
        self._load_and_init_scorers()

        # Stabilisce i punteggi base (pre-abbliterazione).
        self.baseline_scores = self.get_baseline_scores()
        self._print_baseline()

    def _load_and_init_scorers(self) -> None:
        """
        Carica e istanzia tutti i plugin scorer configurati,
        poi esegue i loro hook di inizializzazione.
        """
        scorer_configs = self.settings.scorers
        if not scorer_configs:
            raise ValueError("No scorers configured. Set 'scorers' in config.toml")

        scorer_keys: set[str] = set()

        # Risolve le classi plugin dai nomi e le valida.
        for config in scorer_configs:
            scorer_cls = load_plugin(name=config.plugin, base_class=Scorer)
            scorer_cls.validate_contract()

            print(
                f"* Caricato: [bold]{scorer_cls.__name__} {'- ' + config.instance_name if config.instance_name else ''}[/bold]"
            )

            # Istanza gli scorer.
            instance_name = config.instance_name or None

            if instance_name is not None:
                if not instance_name.strip():
                    raise ValueError(
                        f"Invalid instance_name {instance_name} for scorer {scorer_cls.__name__}: "
                        "cannot be empty or whitespace"
                    )
                if "." in instance_name or " " in instance_name:
                    raise ValueError(
                        f"Invalid instance_name {instance_name} for scorer {scorer_cls.__name__}: "
                        "'.' and whitespace are not allowed"
                    )

            raw_settings = self._get_scorer_settings_raw(
                scorer_cls=scorer_cls, instance_name=instance_name
            )
            scorer_settings: BaseModel | None = scorer_cls.validate_settings(
                raw_settings
            )

            scorer = scorer_cls(
                heretic_settings=self.settings,
                settings=scorer_settings,
            )

            # Chiave di etichettatura esterna: garantisce la coesistenza di più istanze.
            # Usa underscore per corrispondere al formato namespace TOML (`scorer.<Class>_<instance>`).
            scorer_key = (
                scorer_cls.__name__
                if not instance_name
                else f"{scorer_cls.__name__}_{instance_name}"
            )
            if scorer_key in scorer_keys:
                raise ValueError(
                    f"Duplicate scorer instance name: {scorer_key}. "
                    "Give each instance a unique `instance_name`."
                )
            scorer_keys.add(scorer_key)

            scorer_instance_name = (
                f"{scorer.score_name} - {instance_name}"
                if instance_name
                else scorer.score_name
            )
            self._scorer_entries.append(
                ScorerEntry(scorer=scorer, config=config, name=scorer_instance_name)
            )

        # Esegui gli hook di inizializzazione degli scorer.
        ctx = Context(settings=self.settings, model=self.model)

        for entry in self._scorer_entries:
            entry.scorer.init(ctx)

    def _print_baseline(self) -> None:
        """Stampa il riepilogo dei punteggi base."""
        for name, score in self.baseline_scores:
            print(f"* Base {name}: [bold]{score.rich_display}[/]")

    def get_dataset_specifications(self) -> list[DatasetSpecification]:
        """
        Raccoglie le specifiche del dataset dichiarate nelle impostazioni di tutti
        gli scorer caricati.
        """
        specifications = []
        for entry in self._scorer_entries:
            if entry.scorer.settings is None:
                continue
            for value in dict(entry.scorer.settings).values():
                if isinstance(value, DatasetSpecification):
                    specifications.append(value)
        return specifications

    def _get_scorer_settings_raw(
        self, *, scorer_cls: type[Scorer], instance_name: str | None
    ) -> dict[str, Any]:
        """
        Costruisce il dizionario delle impostazioni raw per una classe scorer e un'istanza opzionale.

        Regole di configurazione:
        - Le impostazioni base si trovano in `[scorer.ClassName]` (si applicano a tutte le istanze).
        - Le sovrascritte delle istanze si trovano in `[scorer.ClassName_<instance_name>]` (preferito).
        - Vengono uniti e validati solo le chiavi esistenti nello schema Settings dello scorer.
        """
        settings_model = scorer_cls.get_settings_model()
        if settings_model is None:
            # Nessuno schema di impostazioni: niente da unire/validare.
            return {}

        class_name = scorer_cls.__name__

        namespaces = [f"scorer.{class_name}"]
        if instance_name:
            namespaces.append(f"scorer.{class_name}_{instance_name}")

        merged_settings: dict[str, Any] = {}
        allowed_keys = set(settings_model.model_fields.keys())

        for namespace in namespaces:
            raw_table = get_plugin_namespace(self.settings.model_extra, namespace)
            filtered = {k: v for k, v in raw_table.items() if k in allowed_keys}
            merged_settings = deep_merge_dicts(merged_settings, filtered)

        return merged_settings

    def get_scores(self) -> list[tuple[str, Score]]:
        """
        Esegue tutti gli scorer e restituisce i loro punteggi e nomi.

        Returns:
            Lista di `Score` da ogni scorer e il suo nome.
        """
        ctx = Context(settings=self.settings, model=self.model)
        return [
            (entry.name, entry.scorer.get_score(ctx)) for entry in self._scorer_entries
        ]

    def get_baseline_scores(self) -> list[tuple[str, Score]]:
        """
        Esegue tutti gli scorer e restituisce i loro punteggi base e nomi.

        Returns:
            Lista di `Score` da ogni scorer e il suo nome.
        """
        ctx = Context(settings=self.settings, model=self.model)
        return [
            (entry.name, entry.scorer.get_baseline_score(ctx))
            for entry in self._scorer_entries
        ]

    def get_paired_score_records(
        self, scores: list[tuple[str, Score]]
    ) -> list[dict[str, Any]]:
        """
        Accoppia ogni punteggio della prova con il suo corrispondente base in un singolo record serializzabile.

        `scores` (da `get_scores()`) e `self.baseline_scores` sono entrambi ordinati
        in base a `_scorer_entries`, quindi sono allineati posizionalmente.
        """
        records: list[dict[str, Any]] = []
        for (name, score), (baseline_name, baseline) in zip(
            scores, self.baseline_scores, strict=True
        ):
            assert name == baseline_name, (
                f"Score/baseline order mismatch: {name!r} != {baseline_name!r}"
            )
            records.append(
                {
                    "name": name,
                    "score": dict(score.__dict__),
                    "baseline": dict(baseline.__dict__),
                }
            )
        return records

    def _objective_entries(self) -> list[ScorerEntry]:
        """
        Le voci scorer che partecipano all'ottimizzazione, in ordine canonico.
        Fonte unica di verità per quali scorer sono obiettivi e in quale
        ordine. Ogni lista derivata dagli obiettivi (nomi, direzioni, valori) è costruita
        da qui per mantenere l'allineamento posizionale: Optuna abbina i valori
        obiettivo restituiti ad ogni prova alle `directions` dello studio per indice, quindi una
        discrepanza di lunghezza o ordine qui corromperebbe silenziosamente l'ottimizzazione.
        """
        return [
            entry
            for entry in self._scorer_entries
            if parse_study_direction(entry.config.optimization)
            != StudyDirection.NOT_SET
        ]

    def get_objective_names(self) -> list[str]:
        """Restituisce i nomi degli obiettivi per i punteggi usati nell'ottimizzazione."""
        return [entry.name for entry in self._objective_entries()]

    def get_objective_values(
        self, scores: list[tuple[str, Score]]
    ) -> tuple[float, ...]:
        """
        Estrae i valori degli obiettivi come tupla per Optuna.

        Ordinati da `_objective_entries()` in modo che il risultato sia allineato per indice con
        `get_objective_names()` e `get_objective_directions()`.
        """
        score_by_name = {name: score for name, score in scores}
        return tuple(
            score_by_name[entry.name].value for entry in self._objective_entries()
        )

    def get_objective_directions(self) -> list[StudyDirection]:
        """Ottiene le direzioni di ottimizzazione per gli obiettivi."""
        return [
            parse_study_direction(entry.config.optimization)
            for entry in self._objective_entries()
        ]
