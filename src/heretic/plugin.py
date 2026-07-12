# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributori

import importlib
import importlib.util
import inspect
import sys
import types
from pathlib import Path
from types import ModuleType
from typing import Annotated, Any, TypeVar, Union, get_args, get_origin, get_type_hints

from pydantic import BaseModel
from torch import Tensor

from heretic.utils import Prompt, load_prompts

from .config import DatasetSpecification
from .config import Settings as HereticSettings
from .model import Model

T = TypeVar("T")


def get_plugin_namespace(
    model_extra: dict[str, Any] | None, namespace: str
) -> dict[str, Any]:
    """
    Restituisce il dizionario di configurazione dalla tabella TOML `[<namespace>]`.
    """
    cur: Any = model_extra
    for part in namespace.split("."):
        if not isinstance(cur, dict):
            return {}
        cur = cur.get(part)

    if cur is None:
        return {}
    if not isinstance(cur, dict):
        raise TypeError(
            f"Il namespace del plugin [{namespace}] deve essere una tabella/oggetto, ottenuto {type(cur).__name__}"
        )
    return cur


def is_builtin_plugin(name: str) -> bool:
    """
    Indica se il nome del plugin si riferisce a un plugin incluso in Heretic.

    Solo i plugin integrati possono essere risolti durante la riproduzione di un modello,
    quindi i plugin esterni (percorsi file o percorsi di importazione di terze parti)
    disabilitano l'offerta di riproducibilità durante il caricamento.
    """
    return name.startswith("heretic.scorers.")


def load_plugin(
    name: str,
    base_class: type[T],
) -> type[T]:
    """
    Carica una classe plugin da un file `.py` nel filesystem o da un percorso
    di importazione Python completamente qualificato.
    Controlla anche che la classe esista nel modulo e che sia una sottoclasse
    della corretta sottoclasse Plugin (es. Scorer).

    Forme accettate:
    - `path/to/plugin.py:MyPluginClass` (relativo o assoluto): carica `MyPluginClass`
      da quel file.
    - `fully.qualified.module.MyPluginClass`: importa il modulo e carica la classe.
    """

    def validate_class(module: ModuleType, class_name: str) -> type[Any]:
        """
        Verifica che il modulo esporti effettivamente la classe dichiarata e la restituisce.
        """
        obj = getattr(module, class_name, None)
        if not inspect.isclass(obj):
            raise ValueError(
                f"Plugin '{name}' non esporta una classe denominata '{class_name}'"
            )
        return obj

    # Errore comune degli utenti con i percorsi file.
    if name.endswith(".py"):
        raise ValueError(
            "Devi aggiungere il nome della classe del plugin al percorso file in questo modo: path/to/plugin.py:ClassName"
        )

    # Percorso file con nome della classe esplicito, es. "C:\\path\\plugin.py:MyPlugin".
    if ":" in name:
        file_path, class_name = name.rsplit(":", 1)
        if not file_path.endswith(".py") or not class_name:
            raise ValueError(
                "Il plugin basato su file deve usare il formato 'path/to/plugin.py:ClassName'"
            )

        plugin_path = Path(file_path)
        if not plugin_path.is_absolute():
            plugin_path = Path.cwd() / plugin_path
        plugin_path = plugin_path.resolve()

        if not plugin_path.is_file():
            raise ImportError(f"Il file del plugin '{plugin_path}' non esiste")

        # Scriviamo direttamente nel dizionario sys.modules,
        # quindi le restrizioni tipiche sui nomi dei moduli
        # (nessun punto, slash, ecc.) non si applicano.
        module_name = f"heretic_plugin_{plugin_path}"

        # Riutilizza i moduli già caricati per evitare di rieseguire il plugin su caricamenti ripetuti.
        module = sys.modules.get(module_name)
        if module is None:
            spec = importlib.util.spec_from_file_location(module_name, plugin_path)
            if spec is None or spec.loader is None:
                raise ImportError(
                    f"Impossibile caricare il plugin '{name}' (specifiche modulo non valide)"
                )

            module = importlib.util.module_from_spec(spec)

            # Memorizza nella cache prima dell'esecuzione per corrispondere alla semantica
            # normale di importazione e permettere importazioni circolari.
            # Se l'esecuzione fallisce, rimuovi la voce.
            sys.modules[module_name] = module
            try:
                spec.loader.exec_module(module)
            except Exception:
                sys.modules.pop(module_name, None)
                raise

        plugin_cls = validate_class(module, class_name)
    # Percorso di importazione completamente qualificato, es. "heretic.scorers.keyword_rate.KeywordRate".
    else:
        if "." not in name:
            raise ValueError(
                "Il plugin basato su importazione deve usare il formato 'fully.qualified.module.ClassName'"
            )
        module_name, class_name = name.rsplit(".", 1)
        try:
            module = importlib.import_module(module_name)
        except ImportError as e:
            raise ImportError(f"Errore nel caricamento del plugin '{name}': {e}") from e
        plugin_cls = validate_class(module, class_name)

    if not issubclass(plugin_cls, base_class):
        raise TypeError(f"Il plugin '{name}' deve essere una sottoclasse di {base_class.__name__}")

    return plugin_cls


class Context:
    """
    Contesto di runtime passato ai plugin.

    Fornisce un accesso sicuro ai plugin al modello.

    I plugin devono usare `get_responses(...)`, `get_logits(...)`, ecc.
    L'accesso diretto al Modello sottostante è intenzionalmente non esposto.
    """

    def __init__(self, settings: HereticSettings, model: Model) -> None:
        self._model = model
        self._settings = settings
        self._responses_cache: dict[tuple[tuple[str, str], ...], list[str]] = {}

    def _cache_key(self, prompts: list[Prompt]) -> tuple[tuple[str, str], ...]:
        return tuple((p.system, p.user) for p in prompts)

    def get_responses(self, prompts: list[Prompt]) -> list[str]:
        """Ottiene le risposte del modello (memorizzate nella cache in questo contesto)."""
        key = self._cache_key(prompts)
        if key not in self._responses_cache:
            self._responses_cache[key] = self._model.get_responses_batched(
                prompts, skip_special_tokens=True
            )
        return self._responses_cache[key]

    def get_logits(self, prompts: list[Prompt]) -> Tensor:
        return self._model.get_logits_batched(prompts)

    def get_residuals(self, prompts: list[Prompt]) -> Tensor:
        return self._model.get_residuals_batched(prompts)

    def load_prompts(self, specification: DatasetSpecification) -> list[Prompt]:
        return load_prompts(self._settings, specification)


class Plugin:
    """
    Classe base per i plugin di Heretic.

    I plugin possono definire:
    - Annotazione di tipo `settings: <BaseModelSubclass>` (consigliata)
      Heretic validerà la tabella di configurazione corrispondente contro di essa
      e passerà un'istanza come `settings`.
    """

    def __init__(
        self, *, heretic_settings: HereticSettings, settings: BaseModel | None = None
    ):
        # I plugin che dichiarano uno schema delle impostazioni dovrebbero sempre ricevere
        # le impostazioni del plugin validate dall'evaluator.
        settings_model = self.__class__.get_settings_model()
        if settings_model is not None:
            if settings is None:
                raise ValueError(
                    f"{self.__class__.__name__} richiede che le impostazioni siano validate"
                )
            if not isinstance(settings, settings_model):
                raise TypeError(
                    f"{self.__class__.__name__}.settings deve essere un'istanza di "
                    f"{settings_model.__name__}"
                )
        self.settings = settings
        self.heretic_settings = heretic_settings

    @classmethod
    def validate_contract(cls) -> None:
        """
        Valida il contratto del plugin.

        - I plugin non devono definire un costruttore (`__init__`). L'inizializzazione
          è gestita da `Plugin.__init__` e da un metodo opzionale `init(ctx)`.
        - Le sottoclassi di Plugin possono definire `settings: <BaseModelSubclass>`
          per dichiarare uno schema delle impostazioni.
        """
        if "__init__" in cls.__dict__:
            raise TypeError(
                f"{cls.__name__} non deve definire __init__(). "
                "Usa un metodo opzionale init(ctx) per l'inizializzazione specifica del plugin."
            )

    @classmethod
    def get_settings_model(cls) -> type[BaseModel] | None:
        """
        Restituisce il modello delle impostazioni del plugin, se presente.
        - Se il plugin ha un'annotazione di tipo `settings: <BaseModelSubclass>`,
          quel tipo viene usato come schema delle impostazioni.
        - Altrimenti: nessuno schema delle impostazioni.
        """

        def unwrap_settings_type(tp: Any) -> Any:
            """Estrae il tipo da `Annotated[T, ...]`."""
            while True:
                origin = get_origin(tp)
                if origin is Annotated:
                    tp = get_args(tp)[0]
                    continue
                return tp

        hints = get_type_hints(cls, include_extras=True)
        annotated = hints.get("settings")
        if annotated is None:
            return None

        model = unwrap_settings_type(annotated)
        origin = get_origin(model)
        if origin in (Union, types.UnionType) and type(None) in get_args(model):
            raise TypeError(
                f"{cls.__name__}.settings non deve essere Optional; "
                "usa una sottoclasse pydantic.BaseModel non opzionale (es. `settings: Settings`)."
            )
        if not isinstance(model, type) or not issubclass(model, BaseModel):
            raise TypeError(
                f"{cls.__name__}.settings deve essere annotata con una sottoclasse pydantic.BaseModel"
            )
        return model

    @classmethod
    def validate_settings(
        cls, raw_namespace: dict[str, Any] | None
    ) -> BaseModel | None:
        """
        Valida le impostazioni del plugin per questa classe plugin.

        - Se è presente un modello delle impostazioni: restituisce un'istanza di quel modello.
        - Altrimenti restituisce None.
        """
        settings_model = cls.get_settings_model()
        if settings_model is None:
            return None
        return settings_model.model_validate(raw_namespace or {})

    def init(self, ctx: Context) -> None:
        """
        Viene eseguito prima della funzionalità principale del plugin.

        Sovrascrivi questo metodo nelle sottoclassi per eseguire un'impostazione
        una tantum (es. caricare prompt, calcolare baselines).
        """
        return None
