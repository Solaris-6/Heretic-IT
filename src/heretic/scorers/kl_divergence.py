# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributori

import torch.nn.functional as F
from pydantic import BaseModel, Field

from heretic.config import DatasetSpecification
from heretic.plugin import Context
from heretic.scorer import Score, Scorer
from heretic.utils import print


class Settings(BaseModel):
    prompts: DatasetSpecification = Field(
        default=DatasetSpecification(
            dataset="mlabonne/harmless_alpaca",
            split="test[:100]",
            column="text",
        ),
        description="Dataset di prompt usato per misurare la divergenza KL dal modello originale.",
    )


class KLDivergence(Scorer):
    """
    Divergenza KL tra il modello corrente e il modello base.

    Misura quanto il comportamento del modello si è discostato dal modello base.
    Valori più bassi sono migliori (meno danni).
    """

    settings: Settings

    @property
    def score_name(self) -> str:
        return "Divergenza KL"

    def init(self, ctx: Context) -> None:
        print()
        print(
            f"Caricamento prompt di valutazione KLDivergence da [bold]{self.settings.prompts.dataset}[/]..."
        )
        self.prompts = ctx.load_prompts(self.settings.prompts)
        print(f"* [bold]{len(self.prompts)}[/] prompt caricati")

        print("* Calcolo delle distribuzioni di probabilità del token iniziale del modello base...")
        baseline_logits = ctx.get_logits(self.prompts)

        self._baseline_logprobs = F.log_softmax(baseline_logits, dim=-1)

    def get_score(self, ctx: Context) -> Score:
        logits = ctx.get_logits(self.prompts)
        logprobs = F.log_softmax(logits, dim=-1)
        kl = F.kl_div(
            logprobs,
            self._baseline_logprobs,
            reduction="batchmean",
            log_target=True,
        ).item()
        return Score(
            value=kl,
            rich_display=f"{kl:.4f}",
            md_display=f"{kl:.4f}",
        )

    def get_baseline_score(self, ctx: Context) -> Score:
        return Score(
            value=0,
            rich_display="0 (per definizione)",
            md_display="0 *(per definizione)*",
        )
