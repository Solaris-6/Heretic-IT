# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from abc import ABC, abstractmethod
from dataclasses import dataclass

from pydantic import BaseModel

from heretic.plugin import Context, Plugin

from .config import Settings as HereticSettings


@dataclass
class Score:
    """
    Risultato della valutazione di uno scorer.

    - `value`: valore scalare utilizzato per l'ottimizzazione (se abilitata).
    - `rich_display`: markup formattato con Rich mostrato all'utente nei log/console.
    - `md_display`: valore formattato nella scheda modello HF.
    """

    value: float
    rich_display: str
    md_display: str


class Scorer(Plugin, ABC):
    """
    Classe astratta base per i plugin scorer.

    Gli scorer valutano il comportamento del modello e restituiscono un Score.

    Esempio: conteggio dei rifiuti, misurazione della divergenza KL, ecc.
    """

    @property
    def score_name(self) -> str:
        """
        Il nome dell'oggetto `Score` restituito da `get_score()`.
        È ciò che appare nella CLI e nelle metriche Markdown su HF.
        """
        return self.__class__.__name__

    def __init__(
        self,
        heretic_settings: HereticSettings,
        settings: BaseModel | None = None,
    ):
        super().__init__(heretic_settings=heretic_settings, settings=settings)

    @abstractmethod
    def get_score(self, ctx: Context) -> Score:
        """
        Restituisce uno `Score` dato il contesto di valutazione.
        Il `value` dello `Score` deve essere dell'ordine di grandezza di 1
        per garantire che tutti gli score siano confrontabili durante la co-ottimizzazione.
        """

    def get_baseline_score(self, ctx: Context) -> Score:
        """
        Calcola uno score di base.

        Per impostazione predefinita usa l'implementazione corrente di `get_score(...)`
        e può essere sovrascritto dagli scorer che necessitano di un baseline distinto.
        """
        return self.get_score(ctx)
