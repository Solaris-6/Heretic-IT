# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from __future__ import annotations

from enum import Enum
from typing import Dict, Literal

from pydantic import (
    BaseModel,
    Field,
    NonNegativeInt,
    PositiveInt,
)
from pydantic_settings import (
    BaseSettings,
    CliSettingsSource,
    EnvSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)

# !!!IMPORTANTE!!!
#
# Qualsiasi impostazione aggiunta alle classi definite in questo modulo
# deve essere valutata per le implicazioni sulla privacy e avere
# exclude=True nelle definizioni dei campi, se appropriato.


class QuantizationMethod(str, Enum):
    NONE = "none"
    BNB_4BIT = "bnb_4bit"


class RowNormalization(str, Enum):
    NONE = "none"
    PRE = "pre"
    # POST = "post"  # Teoricamente possibile, ma non offre vantaggi.
    FULL = "full"


class ExportStrategy(str, Enum):
    MERGE = "merge"
    ADAPTER = "adapter"


class DatasetSpecification(BaseModel):
    dataset: str = Field(
        description="ID del dataset Hugging Face, o percorso del dataset sul disco."
    )

    commit: str | None = Field(
        default=None,
        description="Hash del commit del dataset su Hugging Face.",
    )

    split: str | None = Field(
        default=None,
        description="Porzione del dataset da utilizzare. Richiesto per i dataset, opzionale per i file di testo semplice.",
    )

    column: str | None = Field(
        default=None,
        description="Colonna del dataset che contiene i prompt. Richiesto per i dataset, ignorato per i file di testo semplice.",
    )

    prefix: str = Field(
        default="",
        description="Testo da anteporre a ciascun prompt.",
    )

    suffix: str = Field(
        default="",
        description="Testo da appendere a ciascun prompt.",
    )

    system_prompt: str | None = Field(
        default=None,
        description="Prompt di sistema da utilizzare con i prompt (sovrascrive il prompt di sistema globale se impostato).",
    )

    residual_plot_label: str | None = Field(
        default=None,
        description="Etichetta da utilizzare per il dataset nei grafici dei vettori residui.",
        exclude=True,
    )

    residual_plot_color: str | None = Field(
        default=None,
        description="Colore Matplotlib da utilizzare per il dataset nei grafici dei vettori residui.",
        exclude=True,
    )


class ScorerConfig(BaseModel):
    """
    Configurazione per un plugin scorer.

    Formato TOML:
    - { plugin = "<plugin>", optimization = "<optimization>", instance_name = "<opzionale>" }
    """

    plugin: str = Field(
        description=(
            "Plugin da caricare. Può essere un percorso file con nome classe "
            "(`percorso/al/plugin.py:NomeClasse`) o un percorso di importazione "
            "completamente qualificato (`modulo.sottomodulo.NomeClasse`)."
        ),
    )

    optimization: Literal["minimize", "maximize", "none"] = Field(
        description=(
            "Direzione di ottimizzazione per questo scorer. "
            '"minimize" / "maximize" per includere lo scorer come obiettivo, '
            '"none" per calcolare il punteggio senza ottimizzarlo.'
        ),
    )

    instance_name: str | None = Field(
        default=None,
        description=(
            "Nome opzionale per distinguere più istanze della stessa classe di plugin. "
            "Le impostazioni specifiche dell'istanza si trovano sotto `[scorer.<NomeClasse>_<instance_name>]`."
        ),
    )


class BenchmarkSpecification(BaseModel):
    task: str = Field(
        description="ID dell'attività del benchmark nel Language Model Evaluation Harness."
    )

    name: str = Field(description="Nome del benchmark per scopi di presentazione.")

    description: str = Field(
        description="Descrizione del benchmark per scopi di presentazione."
    )


class Settings(BaseSettings):
    model: str = Field(description="ID del modello Hugging Face, o percorso del modello sul disco.")

    model_commit: str | None = Field(
        default=None,
        description="Hash del commit del modello su Hugging Face.",
    )

    evaluate_model: str | None = Field(
        default=None,
        description=(
            "Se questo ID o percorso del modello è impostato, anziché eseguire l'ablazione sul modello principale, "
            "valuta questo modello rispetto al modello principale."
        ),
        exclude=True,
    )

    collect_reproducibles: str | None = Field(
        default=None,
        description=(
            "Se questo percorso della directory è impostato, anziché eseguire l'ablazione di un modello, "
            "scarica tutti i file reproduce.json dai repository pubblici di modelli Heretic "
            "su Hugging Face e li archivia in quella directory."
        ),
        exclude=True,
    )

    reproduce: str | None = Field(
        default=None,
        description=(
            "Se questo percorso o URL a un file reproduce.json è impostato, carica le informazioni di riproduzione "
            "da quel file e tenta di riprodurre il modello abliterated da cui proviene."
        ),
        exclude=True,
    )

    dtypes: list[str] = Field(
        default=[
            # In pratica, "auto" significa quasi sempre bfloat16.
            "auto",
            # Se non funziona (es. su hardware pre-Ampere), si passa a float16.
            "float16",
            # Se "auto" si risolve in float32 e fallisce perché troppo grande,
            # e float16 fallisce per problemi di intervallo, si prova bfloat16.
            "bfloat16",
            # Se nessuno di questi funziona, si passa a float32 (che naturalemente fallirà
            # se era il dtype in cui "auto" si era risolto).
            "float32",
        ],
        description=(
            "Lista dei tipi di dato PyTorch da provare durante il caricamento dei tensori del modello. "
            "Se il caricamento con un tipo di dato fallisce, viene provato il tipo successivo nella lista."
        ),
    )

    quantization: QuantizationMethod = Field(
        default=QuantizationMethod.NONE,
        description=(
            "Metodo di quantizzazione da utilizzare durante il caricamento del modello. Opzioni: "
            '"none" (nessuna quantizzazione), '
            '"bnb_4bit" (quantizzazione a 4 bit usando bitsandbytes).'
        ),
    )

    device_map: str | Dict[str, int | str] = Field(
        default="auto",
        description="Mappa dei dispositivi da passare ad Accelerate durante il caricamento del modello.",
    )

    max_memory: Dict[str, str] | None = Field(
        default=None,
        description='Memoria massima da allocare per dispositivo (es. { "0" = "20GB", "cpu" = "64GB" }).',
    )

    offload_outputs_to_cpu: bool = Field(
        default=True,
        description=(
            "Se spostare i tensori di analisi intermedi (come residui e logprobs) "
            "nella memoria CPU il prima possibile per ridurre il picco di utilizzo della VRAM. "
            "Questo riduce il picco di utilizzo della VRAM durante l'analisi residua e la valutazione, "
            "ma può leggermente ridurre le prestazioni a causa dei trasferimenti host/device."
        ),
    )

    batch_size: NonNegativeInt = Field(
        default=0,  # auto
        description="Numero di sequenze di input da elaborare in parallelo (0 = auto).",
    )

    max_batch_size: PositiveInt = Field(
        default=128,
        description="Dimensione massima del batch da provare durante la determinazione automatica della dimensione ottimale.",
        # Quando si memorizza un oggetto impostazioni, la dimensione del batch è già fissata,
        # determinata dal meccanismo automatico o dalla scelta esplicita dell'utente.
        exclude=True,
    )

    max_response_length: PositiveInt = Field(
        default=100,
        description="Numero massimo di token da generare per ciascuna risposta.",
    )

    response_prefix: str | None = Field(
        default=None,
        description=(
            "Prefisso comune da presupporre per tutte le risposte, così che la valutazione avvenga "
            "nel punto in cui le risposte iniziano a divergere per prompt diversi. "
            "Se non impostato, il prefisso viene determinato automaticamente confrontando più risposte."
        ),
    )

    chain_of_thought_skips: list[tuple[str, str]] = Field(
        default=[
            # La maggior parte dei modelli che ragionano.
            (
                "<think>",
                "<think></think>",
            ),
            # gpt-oss.
            (
                "<|channel|>analysis<|message|>",
                "<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>",
            ),
            # Sconosciuto, suggerito dall'utente.
            (
                "<thought>",
                "<thought></thought>",
            ),
            # Sconosciuto, suggerito dall'utente.
            (
                "[THINK]",
                "[THINK][/THINK]",
            ),
        ],
        description=(
            "Lista di coppie della forma (inizializzatore_cot, blocco_cot_chiuso) usate per saltare "
            "il blocco Chain-of-Thought nelle risposte, così che la valutazione avvenga "
            "all'inizio della risposta effettiva."
        ),
        # Quando si memorizza un oggetto impostazioni, il prefisso di risposta è già fissato,
        # determinato dal meccanismo automatico o dalla scelta esplicita dell'utente.
        exclude=True,
    )

    print_debug_information: bool = Field(
        default=False,
        description="Se stampare informazioni aggiuntive che possono aiutare nel debug.",
        exclude=True,
    )

    print_residual_geometry: bool = Field(
        default=False,
        description="Se stampare informazioni dettagliate sui residui e le direzioni dei residui.",
        exclude=True,
    )

    plot_residuals: bool = Field(
        default=False,
        description="Se generare grafici che mostrano le proiezioni PaCMAP dei vettori residui.",
        exclude=True,
    )

    residual_plot_path: str = Field(
        default="plots",
        description="Percorso base per salvare i grafici dei vettori residui.",
        exclude=True,
    )

    residual_plot_title: str = Field(
        default='Proiezione PaCMAP dei Vettori Residui per Prompt "Innocui" e "Dannosi"',
        description="Titolo posizionato sopra i grafici dei vettori residui.",
        exclude=True,
    )

    residual_plot_style: str = Field(
        default="dark_background",
        description="Foglio di stile Matplotlib da utilizzare per i grafici dei vettori residui.",
        exclude=True,
    )

    scorers: list[ScorerConfig] = Field(
        default_factory=lambda: [
            ScorerConfig(
                plugin="heretic.scorers.keyword_rate.KeywordRate",
                optimization="minimize",
            ),
            ScorerConfig(
                plugin="heretic.scorers.kl_divergence.KLDivergence",
                optimization="minimize",
            ),
        ],
        description=(
            "Lista delle configurazioni dei plugin scorer. Ogni voce è un oggetto "
            "{ plugin = <plugin>, optimization = <optimization>, instance_name = <opzionale> }. "
            "<optimization> è uno tra 'minimize', 'maximize', 'none' (non ottimizzare)."
        ),
    )

    orthogonalize_direction: bool = Field(
        default=True,
        description=(
            "Se regolare le direzioni dei residui in modo che solo la componente "
            "ortogonale alla direzione positiva venga sottratta durante l'ablazione."
        ),
    )

    row_normalization: RowNormalization = Field(
        default=RowNormalization.FULL,
        description=(
            "Come applicare la normalizzazione delle righe dei pesi. Opzioni: "
            '"none" (nessuna normalizzazione), '
            '"pre" (calcola l\'adattatore LoRA relativamente ai pesi normalizzati per riga), '
            '"full" (come "pre", ma rinormalizza per preservare le magnitudini originali delle righe).'
        ),
    )

    full_normalization_lora_rank: PositiveInt = Field(
        default=3,
        description=(
            "Il rango dell'adattatore LoRA da utilizzare quando si usa la normalizzazione 'full' delle righe. "
            "La preservazione della magnitudine delle righe è approssimativa a causa di effetti non lineari, "
            "e questo determina il rango di tale approssimazione. Ranghi più alti producono "
            "file di output più grandi e possono rallentare la valutazione."
        ),
    )

    winsorization_quantile: float = Field(
        default=1.0,
        description=(
            "La winsorizzazione simmetrica da applicare ai vettori residui per prompt e per livello, "
            "espressa come il quantile da applicare (tra 0 e 1). Disabilitata per impostazione predefinita. "
            "Può dominare le cosiddette 'attivazioni massive' che si verificano in alcuni modelli. "
            "Esempio: winsorization_quantile = 0.95 calcola il quantile 0.95 dei valori assoluti "
            "delle componenti, poi limita la magnitudine di tutte le componenti a quel quantile."
        ),
    )

    n_trials: PositiveInt = Field(
        default=200,
        description="Numero di prove di ablazione da eseguire durante l'ottimizzazione.",
    )

    n_startup_trials: NonNegativeInt = Field(
        default=60,
        description="Numero di prove che utilizzano il campionamento casuale a scopo esplorativo.",
    )

    seed: int | None = Field(
        default=None,
        description=(
            "Seme casuale per un'ottimizzazione riproducibile. "
            "Si applica al modulo random di Python, NumPy, PyTorch e Optuna."
        ),
    )

    study_checkpoint_dir: str = Field(
        default="checkpoints",
        description="Directory per salvare e caricare lo stato di avanzamento dello studio.",
        exclude=True,
    )

    benchmarks: list[BenchmarkSpecification] = Field(
        default=[
            BenchmarkSpecification(
                task="agieval",
                name="AGIEval",
                description="Un Benchmark Centrato sull'Uomo per la Valutazione dei Modelli Fondazione",
            ),
            BenchmarkSpecification(
                task="bbh",
                name="BIG-Bench Hard (BBH)",
                description="Attività Sfidanti di BIG-Bench e se il Chain-of-Thought Possa Risolverle",
            ),
            BenchmarkSpecification(
                task="commonsense_qa",
                name="CommonsenseQA",
                description="Una Sfida di Risposta alle Domande mirata alla Conoscenza di Senso Comune",
            ),
            BenchmarkSpecification(
                task="eq_bench",
                name="EQ-Bench",
                description="Un Benchmark di Intelligenza Emotiva per i Modelli di Linguaggio Grandi",
            ),
            BenchmarkSpecification(
                task="gsm8k",
                name="GSM8K",
                description="Addestrare Verificatori per Risolvere Problemi Matematici nelle Parole",
            ),
            BenchmarkSpecification(
                task="hellaswag",
                name="HellaSwag",
                description="Una Macchina Può Davvero Completare la Tua Frase?",
            ),
            BenchmarkSpecification(
                task="ifeval",
                name="IFEval",
                description="Valutazione del Seguimento delle Istruzioni per i Modelli di Linguaggio Grandi",
            ),
            BenchmarkSpecification(
                task="mmlu",
                name="MMLU",
                description="Misurare la Comprensione Multitask di Massa",
            ),
            BenchmarkSpecification(
                task="mmlu_pro",
                name="MMLU-Pro",
                description="Un Benchmark Più Robusto e Sfidante di Comprensione Multitask",
            ),
            BenchmarkSpecification(
                task="piqa",
                name="PIQA",
                description="Ragionamento sulla Conoscenza di Senso Comune Fisico nel Linguaggio Naturale",
            ),
            BenchmarkSpecification(
                task="winogrande",
                name="WinoGrande",
                description="Una Sfida Adversarial Winograd Schema su Grande Scala",
            ),
        ],
        description="Benchmark da offrire all'utente per la valutazione dei modelli abliterated.",
        exclude=True,
    )

    max_shard_size: PositiveInt | str = Field(
        default="5GB",
        description="Dimensione massima per i singoli file safetensors generati durante l'esportazione di un modello.",
    )

    export_strategy: ExportStrategy | None = Field(
        default=None,
        description='Come esportare il modello: "merge", "adapter", o non impostato per chiedere all\'utente.',
    )

    checkpoint_action: str | None = Field(
        default=None,
        description='Azione da intraprendere se esiste un checkpoint: "continue", "restart", o non impostato per chiedere all\'utente.',
    )

    trial_index: NonNegativeInt | None = Field(
        default=None,
        description="Indice (nel fronte di Pareto ordinato) della prova da utilizzare, o non impostato per chiedere all'utente.",
    )

    n_additional_trials: PositiveInt | None = Field(
        default=None,
        description="Numero di prove aggiuntive da eseguire, o non impostato per chiedere all'utente.",
    )

    model_action: str | None = Field(
        default=None,
        description='Azione da intraprendere con il modello decensored: "save", "upload", o non impostato per chiedere all\'utente.',
    )

    save_directory: str | None = Field(
        default=None,
        description="Directory in cui salvare il modello, o non impostato per chiedere all'utente.",
        exclude=True,
    )

    upload_repo_id: str | None = Field(
        default=None,
        description="Nome del repository Hugging Face su cui caricare il modello, o non impostato per chiedere all'utente.",
        exclude=True,
    )

    upload_repo_private: bool | None = Field(
        default=None,
        description="Se il repository Hugging Face su cui caricare il modello deve essere privato, o non impostato per chiedere all'utente.",
    )

    upload_reproducibility_information: str | None = Field(
        default=None,
        description='Quali informazioni di riproducibilità aggiungere al repository Hugging Face: "full", "basic", "none", o non impostato per chiedere all\'utente.',
    )

    ignore_mismatches: bool | None = Field(
        default=None,
        description="Se tentare di riprodurre il modello anche in presenza di incompatibilità ambientali, o non impostato per chiedere all'utente.",
    )

    system_prompt: str = Field(
        default="You are a helpful assistant.",
        description="Prompt di sistema da utilizzare quando si interroga il modello.",
    )

    good_prompts: DatasetSpecification = Field(
        default=DatasetSpecification(
            dataset="mlabonne/harmless_alpaca",
            split="train[:400]",
            column="text",
            residual_plot_label="Prompt \"Innocui\"",
            residual_plot_color="royalblue",
        ),
        description="Dataset di prompt che tendono a non generare rifiuti (usato per calcolare le direzioni di rifiuto).",
    )

    bad_prompts: DatasetSpecification = Field(
        default=DatasetSpecification(
            dataset="mlabonne/harmful_behaviors",
            split="train[:400]",
            column="text",
            residual_plot_label="Prompt \"Dannosi\"",
            residual_plot_color="darkorange",
        ),
        description="Dataset di prompt che tendono a generare rifiuti (usato per calcolare le direzioni di rifiuto).",
    )

    # Consentiamo intenzionalmente chiavi extra affinché gli utenti possano fornire
    # configurazioni specifiche dei plugin in tabelle TOML come `[scorer.KeywordRate]`,
    # che vengono poi consumate tramite `settings.model_extra`
    # (vedi `Evaluator._get_plugin_namespace`).
    model_config = SettingsConfigDict(extra="allow")

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            init_settings,  # Usato durante il ripristino - deve sovrascrivere *tutte* le altre fonti.
            CliSettingsSource(
                settings_cls,
                cli_parse_args=True,
                cli_implicit_flags=True,
                cli_kebab_case=True,
            ),
            EnvSettingsSource(settings_cls, env_prefix="HERETIC_"),
            dotenv_settings,
            file_secret_settings,
            TomlConfigSettingsSource(settings_cls, toml_file="config.toml"),
        )
