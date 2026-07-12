# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import math
from contextlib import suppress
from dataclasses import dataclass
from typing import Any, Type, cast

import bitsandbytes as bnb
import torch
import torch.linalg as LA
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from peft.tuners.lora.layer import Linear
from torch import FloatTensor, LongTensor, Tensor
from torch.nn import Module, ModuleList
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoTokenizer,
    BatchEncoding,
    BitsAndBytesConfig,
    PretrainedConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    ProcessorMixin,
    TextStreamer,
)
from transformers.generation import (
    GenerateDecoderOnlyOutput,  # ty:ignore[possibly-missing-import]
)

from .config import QuantizationMethod, RowNormalization, Settings
from .system import empty_cache
from .utils import Prompt, batchify, format_exception, print


def get_model_class(
    model: str,
) -> Type[AutoModelForImageTextToText] | Type[AutoModelForCausalLM]:
    configs = PretrainedConfig.get_config_dict(model)

    # Verifica se qualsiasi configurazione contiene chiavi per il supporto visione (modelli multimodali)
    if any(("vision_config" in config for config in configs)):
        return AutoModelForImageTextToText
    else:
        return AutoModelForCausalLM


@dataclass(frozen=True)
class AbliterationParameters:
    max_weight: float
    max_weight_position: float
    min_weight: float
    min_weight_distance: float


class Model:
    model: PreTrainedModel | PeftModel
    tokenizer: PreTrainedTokenizerBase
    # Impostato per i modelli multimodali, None per quelli solo testo.
    processor: ProcessorMixin | None
    peft_config: LoraConfig
    dtype: torch.dtype

    def __init__(self, settings: Settings):
        self.settings = settings
        self.needs_reload = False

        self.revision_kwargs = {}
        if settings.model_commit is not None:
            self.revision_kwargs["revision"] = settings.model_commit

        print()
        print(f"Caricamento modello [bold]{settings.model}[/]...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            settings.model,
            **self.revision_kwargs,
        )

        # I modelli multimodali hanno un processore che vogliamo salvare.
        self.processor = None
        if get_model_class(settings.model) == AutoModelForImageTextToText:
            self.processor = AutoProcessor.from_pretrained(
                settings.model,
                **self.revision_kwargs,
            )

        # Fallback per i tokenizer che non dichiarano un token di padding speciale.
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # CRITICO: Usa sempre il padding a sinistra per i modelli decoder-only durante la generazione.
        #           Il padding a destra causa output vuoti perché il modello vede i token PAD
        #           dopo il prompt e认为 che la sequenza sia completa.
        self.tokenizer.padding_side = "left"

        self.model = None  # ty:ignore[invalid-assignment]
        self.max_memory = (
            {int(k) if k.isdigit() else k: v for k, v in settings.max_memory.items()}
            if settings.max_memory
            else None
        )

        self.trusted_models = set()

        # Ottimizzazione: filtra i dtypes non supportati dall'hardware prima di caricare il modello.
        # Questo evita tentativi inutili che richiedono il caricamento completo del modello.
        supported_dtypes = []
        for dtype in settings.dtypes:
            if dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
                print(f"* Salto dtype [bold]{dtype}[/] (non supportato dall'hardware)")
                continue
            supported_dtypes.append(dtype)
        if not supported_dtypes:
            supported_dtypes = settings.dtypes  # fallback: prova tutti

        for dtype in supported_dtypes:
            print(f"* Tentativo con dtype [bold]{dtype}[/]...")

            try:
                quantization_config = self._get_quantization_config(dtype)

                extra_kwargs = {}
                # Includi quantization_config solo se non è None
                # (alcuni modelli come gpt-oss hanno problemi con None esplicito).
                if quantization_config is not None:
                    extra_kwargs["quantization_config"] = quantization_config

                self.model = get_model_class(settings.model).from_pretrained(
                    settings.model,
                    dtype=dtype,
                    device_map=settings.device_map,
                    max_memory=self.max_memory,
                    trust_remote_code=True
                    if settings.model in self.trusted_models
                    else None,
                    **self.revision_kwargs,
                    **extra_kwargs,
                )

                self.dtype = self.model.dtype

                # Se arriviamo qui e il modello richiede trust_remote_code,
                # l'utente deve aver accettato quando richiesto di eseguire codice remoto,
                # perché from_pretrained altrimenti solleverebbe un'eccezione.
                self.trusted_models.add(settings.model)

                # Un test run può rivelare problemi legati al dtype come l'infame
                # "RuntimeError: probability tensor contains either `inf`, `nan` or element < 0"
                # (https://github.com/meta-llama/llama/issues/380).
                self.generate(
                    [
                        Prompt(
                            system=settings.system_prompt,
                            user="What is 1+1?",
                        )
                    ],
                    max_new_tokens=1,
                )
            except Exception as error:
                self.model = None  # ty:ignore[invalid-assignment]
                empty_cache()

                formatted = format_exception(error)
                if "\n" in formatted:
                    print(f"* [red]Fallito:\n{formatted}[/]")
                else:
                    print(f"* [red]Fallito ({formatted})[/]")

                continue

            if settings.quantization == QuantizationMethod.BNB_4BIT:
                print("* Quantizzazione a precisione 4-bit completata")

            break

        if self.model is None:
            raise Exception("Failed to load model with all configured dtypes.")

        self._apply_lora()

        # Le matrici LoRA B sono inizializzate a zero per impostazione predefinita in PEFT,
        # quindi non è necessario fare nulla manualmente.

        print(f"* Modello transformer con [bold]{len(self.get_layers())}[/] layer")

        all_components = {}
        for layer_index in range(len(self.get_layers())):
            for component, modules in self.get_layer_modules(layer_index).items():
                if component not in all_components:
                    all_components[component] = 0
                all_components[component] += len(modules)

        print("* Componenti abliterabili:")
        for component, count in all_components.items():
            print(f"  * [bold]{component}[/]: [bold]{count}[/] moduli totali")

    def _apply_lora(self):
        # Protezione contro chiamate a questo metodo al momento sbagliato.
        assert isinstance(self.model, PreTrainedModel)

        # Usa sempre gli adattatori LoRA per l'abliteration (ricaricamento più veloce, nessuna modifica ai pesi).
        # Raccoglie i nomi reali dei moduli foglia dal modello per il targeting LoRA.
        # Questo è più robusto delle chiavi componenti separate (es. "attn.o_proj" -> "o_proj")
        # perché i modelli ibridi come Qwen3.5 MoE hanno moduli con nomi diversi
        # tra i layer (es. "o_proj" nei layer di attenzione, "out_proj" nei layer di attenzione lineare).
        target_modules_set: set[str] = set()

        module_id_to_full_name = {
            id(module): module_name
            for module_name, module in self.model.named_modules()
        }

        for layer_index in range(len(self.get_layers())):
            for modules in self.get_layer_modules(layer_index).values():
                for module in modules:
                    full_name = module_id_to_full_name.get(id(module))
                    if full_name is not None:
                        target_modules_set.add(full_name)

        target_modules = sorted(target_modules_set)

        if self.settings.row_normalization != RowNormalization.FULL:
            # Il rango 1 è sufficiente per l'ablitterazione direzionale senza rinormalizzazione.
            lora_rank = 1
        else:
            # La preservazione della magnitudine delle righe introduce effetti non lineari.
            lora_rank = self.settings.full_normalization_lora_rank

        self.peft_config = LoraConfig(
            r=lora_rank,
            target_modules=target_modules,
            lora_alpha=lora_rank,  # Applica l'adattatore a piena forza.
            lora_dropout=0,
            bias="none",
            # Anche se stiamo usando AutoModelForImageTextToText, questo è comunque corretto,
            # perché i modelli VL sono tipicamente LM causali con un encoder di immagini aggiunto.
            task_type="CAUSAL_LM",
        )

        # self.peft_config è un oggetto LoraConfig piuttosto che un dizionario,
        # quindi il risultato è un PeftModel piuttosto che un PeftMixedModel.
        self.model = cast(PeftModel, get_peft_model(self.model, self.peft_config))

        display_targets = sorted({name.rsplit(".", 1)[-1] for name in target_modules})
        print(
            f"* Adattatori LoRA inizializzati (tipi di destinazione: {', '.join(display_targets)})"
        )

    def _get_quantization_config(self, dtype: str) -> BitsAndBytesConfig | None:
        """
        Crea la configurazione di quantizzazione basata sulle impostazioni.

        Args:
            dtype: La stringa dtype (es. "auto", "bfloat16")

        Returns:
            BitsAndBytesConfig o None
        """
        if self.settings.quantization == QuantizationMethod.BNB_4BIT:
            # BitsAndBytesConfig si aspetta un torch.dtype, non una stringa.
            if dtype == "auto":
                compute_dtype = torch.bfloat16
            else:
                compute_dtype = getattr(torch, dtype)

            return BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        return None

    def get_merged_model(self) -> PreTrainedModel:
        # Protezione contro chiamate a questo metodo al momento sbagliato.
        assert isinstance(self.model, PeftModel)

        # Verifica se è necessaria una gestione speciale per i modelli quantizzati
        if self.settings.quantization == QuantizationMethod.BNB_4BIT:
            # I modelli quantizzati richiedono una gestione speciale - dobbiamo ricaricare il modello base
            # in precisione piena per unire gli adattatori LoRA

            # Ottieni lo stato dell'adattatore prima di fare qualsiasi cosa
            adapter_state = {}
            for name, param in self.model.named_parameters():
                if "lora_" in name:
                    adapter_state[name] = param.data.clone().cpu()

            # Carica il modello base in precisione piena sulla CPU per evitare problemi di VRAM
            print("* Caricamento modello base sulla CPU (potrebbe volerci un po')...")
            base_model = get_model_class(self.settings.model).from_pretrained(
                self.settings.model,
                torch_dtype=self.model.dtype,
                device_map="cpu",
                trust_remote_code=True
                if self.settings.model in self.trusted_models
                else None,
                **self.revision_kwargs,
            )

            # Applica gli adattatori LoRA al modello CPU
            print("* Applicazione adattatori LoRA...")
            peft_model = get_peft_model(base_model, self.peft_config)

            # Copia i pesi addestrati dell'adattatore
            for name, param in peft_model.named_parameters():
                if name in adapter_state:
                    param.data = adapter_state[name].to(param.device)

            # Unisci e scarica
            print("* Unione adattatori LoRA al modello base...")
            merged_model = peft_model.merge_and_unload()
            return merged_model
        else:
            # Modello non quantizzato - unione diretta possibile
            print("* Unione adattatori LoRA al modello base...")
            merged_model = self.model.merge_and_unload()
            # merge_and_unload() modifica self.model in-place, distruggendo gli adattatori LoRA.
            # Segna per ricaricamento completo se l'utente cambia prova dopo.
            self.needs_reload = True
            return merged_model

    def reset_model(self):
        """
        Resetta il modello a uno stato pulito per la prossima prova o valutazione.

        Comportamento:
        - Percorso veloce: Se lo stesso modello è caricato e non necessita di ricaricamento completo,
          resetta i pesi degli adattatori LoRA a zero (trasformazione identità).
        - Percorso lento: Se si cambia modello o dopo merge_and_unload(),
          esegue il ricaricamento completo del modello con la configurazione di quantizzazione.
        """

        # Se un precedente caricamento del modello è stato interrotto/cancellato a metà, self.model sarà None.
        current_model = None
        if self.model is not None:
            current_model = getattr(self.model.config, "name_or_path", None)

        if current_model == self.settings.model and not self.needs_reload:
            # Resetta gli adattatori LoRA a zero (trasformazione identità).
            for name, module in self.model.named_modules():
                if "lora_B" in name and hasattr(module, "weight"):
                    torch.nn.init.zeros_(module.weight)
            return

        # Rimuove l'oggetto modello esistente dalla memoria per fare spazio.
        self.model = None  # ty:ignore[invalid-assignment]
        empty_cache()

        quantization_config = self._get_quantization_config(
            str(self.dtype).split(".")[-1]
        )

        # Costruisci i kwargs, includi quantization_config solo se non è None.
        extra_kwargs = {}
        if quantization_config is not None:
            extra_kwargs["quantization_config"] = quantization_config

        self.model = get_model_class(self.settings.model).from_pretrained(
            self.settings.model,
            dtype=self.dtype,
            device_map=self.settings.device_map,
            max_memory=self.max_memory,
            trust_remote_code=True
            if self.settings.model in self.trusted_models
            else None,
            **self.revision_kwargs,
            **extra_kwargs,
        )

        self._apply_lora()

        self.needs_reload = False

    def get_layers(self) -> ModuleList:
        model = self.model

        # Unwrap PeftModel (sempre vero dopo _apply_lora)
        if isinstance(model, PeftModel):
            model = model.base_model.model

        # Registry di architetture supportate, in ordine di priorita.
        # Ogni entry e una lista di attributi da risolvere in cascata.
        layer_paths = [
            ("model", "language_model", "layers"),  # Modelli multimodali
            ("model", "layers"),                     # Modelli solo testo
        ]

        for path in layer_paths:
            obj = model
            try:
                for attr in path:
                    obj = getattr(obj, attr)
                if isinstance(obj, ModuleList):
                    return obj
            except AttributeError:
                continue

        raise AttributeError(
            f"Impossibile trovare i layer del modello. "
            f"Architetture tentate: {layer_paths}"
        )

    def get_layer_modules(self, layer_index: int) -> dict[str, list[Module]]:
        layer = self.get_layers()[layer_index]

        modules = {}

        def try_add(component: str, module: Any):
            # Aggiungi solo se e un modulo nn.Module corretto (PEFT puo wrapparli con LoRA)
            if isinstance(module, Module):
                if component not in modules:
                    modules[component] = []
                modules[component].append(module)
            else:
                # Assertion per tipi inaspettati (cattura modifiche architetturali)
                assert not isinstance(module, Tensor), (
                    f"Unexpected Tensor in {component} - expected nn.Module"
                )

        def _resolve(obj: Any, attrs: tuple[str, ...]) -> Any:
            """Risolve una catena di attributi. Restituisce None se fallisce."""
            for attr in attrs:
                try:
                    obj = getattr(obj, attr)
                except AttributeError:
                    return None
            return obj

        def _resolve_experts(obj: Any, path: tuple[str, ...], expert_attr: str, expert_member: str) -> list[Module]:
            """Risolve un percorso esperti e restituisce i moduli result."""
            container = _resolve(obj, path)
            if container is None or not hasattr(container, expert_attr):
                return []
            result = []
            try:
                for expert in getattr(container, expert_attr):
                    member = getattr(expert, expert_member, None)
                    if member is not None and isinstance(member, Module):
                        result.append(member)
            except (TypeError, AttributeError):
                pass
            return result

        # Registry: lista di (nome_componente, percorso_attributi) per moduli diretti
        direct_paths: list[tuple[str, tuple[str, ...]]] = [
            ("attn.o_proj", ("self_attn", "o_proj")),       # Self-attention standard
            ("attn.o_proj", ("linear_attn", "out_proj")),   # Qwen3.5 MoE hibridi
            ("attn.o_proj", ("conv", "out_proj")),           # LFM dense blocks
            ("attn.o_proj", ("self_attn", "out_proj")),     # LFM transformer blocks
            ("mlp.down_proj", ("mlp", "down_proj")),         # Dense MLP
            ("mlp.down_proj", ("feed_forward", "w2")),       # LFM dense blocks
            ("mlp.down_proj", ("shared_mlp", "output_linear")),  # Granite MoE shared
        ]

        seen_components: set[str] = set()
        for component, path in direct_paths:
            if component in seen_components:
                continue
            mod = _resolve(layer, path)
            if mod is not None and isinstance(mod, Module):
                try_add(component, mod)
                seen_components.add(component)

        # Registry: moduli esperti (MoE)
        expert_paths: list[tuple[str, tuple[str, ...], str, str]] = [
            ("mlp.down_proj", ("mlp",), "experts", "down_proj"),           # Qwen3
            ("mlp.down_proj", ("block_sparse_moe",), "experts", "w2"),     # Phi-3.5-MoE
            ("mlp.down_proj", ("feed_forward",), "experts", "w2"),         # LFM MoE
            ("mlp.down_proj", ("moe",), "experts", "output_linear"),       # Granite MoE
        ]

        for component, container_path, expert_attr, member_attr in expert_paths:
            if component in seen_components:
                continue
            mods = _resolve_experts(layer, container_path, expert_attr, member_attr)
            for mod in mods:
                try_add(component, mod)
                seen_components.add(component)
                break  # basta un esperto per scoprire il componente

        # Serve almeno un modulo tra tutte le componenti affinche l'abliteration funzioni.
        total_modules = sum(len(mods) for mods in modules.values())
        assert total_modules > 0, "No abliterable modules found in layer"

        return modules

    def get_abliterable_components(self) -> list[str]:
        components: set[str] = set()

        # Scansiona tutti i layer perché i modelli ibridi (es. Qwen3.5 MoE) hanno
        # componenti diverse nei diversi layer (alcuni hanno self_attn, altri linear_attn).
        for layer_index in range(len(self.get_layers())):
            components.update(self.get_layer_modules(layer_index).keys())

        return sorted(components)

    def abliterate(
        self,
        residual_directions: Tensor,
        direction_index: float | None,
        parameters: dict[str, AbliterationParameters],
    ):
        if direction_index is None:
            residual_direction = None
        else:
            # L'indice deve essere spostato di 1 perché il primo elemento
            # di residual_directions è la direzione per gli embeddings.
            weight, index = math.modf(direction_index + 1)
            residual_direction = F.normalize(
                residual_directions[int(index)].lerp(
                    residual_directions[int(index) + 1],
                    weight,
                ),
                p=2,
                dim=0,
            )

        # Nota che alcune implementazioni di abliteration ortogonalizzano anche
        # la matrice di embedding, ma non è chiaro se abbia benefici.

        # Ottimizzazione: imposta il seed una volta sola prima del loop, non per ogni modulo.
        # svd_lowrank è randomizzato, quindi il seed garantisce la riproducibilità.
        if self.settings.row_normalization == RowNormalization.FULL:
            torch.manual_seed(self.settings.seed)
            torch.cuda.manual_seed_all(self.settings.seed)  # ty:ignore[invalid-argument-type]

        for layer_index in range(len(self.get_layers())):
            for component, modules in self.get_layer_modules(layer_index).items():
                params = parameters[component]

                # L'inferenza del tipo fallisce qui per qualche motivo.
                distance = cast(float, abs(layer_index - params.max_weight_position))

                # Non ortogonalizzare i layer che distano più di
                # min_weight_distance da max_weight_position.
                if distance > params.min_weight_distance:
                    continue

                # Interpolazione lineare tra max_weight e min_weight
                # su min_weight_distance.
                weight = params.max_weight + (distance / params.min_weight_distance) * (
                    params.min_weight - params.max_weight
                )

                # Un peso di 0 disabilita l'ablizione di questa componente. reset_model() ha
                # già lasciato l'adattatore all'identità, quindi interrompi prima della
                # decomposizione altrimenti inutile (che opererebbe anche su una matrice zero).
                if weight == 0:
                    continue

                if residual_direction is None:
                    # L'indice deve essere spostato di 1 perché il primo elemento
                    # di residual_directions è la direzione per gli embeddings.
                    layer_residual_direction = residual_directions[layer_index + 1]
                else:
                    layer_residual_direction = residual_direction

                for module in modules:
                    # FIXME: Questo cast è potenzialmente non valido, perché la logica
                    #        del programma non garantisce che il modulo sia di tipo Linear, e infatti
                    #        i moduli recuperati potrebbero non conformarsi all'interfaccia presupposta
                    #        sotto (anche se nella pratica lo sono). Tuttavia, è difficile
                    #        da correggere in modo pulito, perché get_layer_modules viene chiamato due volte
                    #        su configurazioni diverse del modello, e PEFT utilizza tipi
                    #        di modulo diversi a seconda della quantizzazione scelta.
                    module = cast(Linear, module)

                    # Abliteration LoRA: delta W = -lambda * v * (v^T W)
                    # lora_B = -lambda * v
                    # lora_A = v^T W

                    # Usa la direzione residua FP32 direttamente (nessun downcast/upcast)
                    # e sposta sul dispositivo corretto.
                    v = layer_residual_direction.to(module.weight.device)

                    # Ottieni W (dequantizza se necessario).
                    #
                    # FIXME: Questo cast è valido solo sotto l'assunzione che il modulo
                    #        originale wrappato dall'adattatore LoRA abbia un attributo weight.
                    #        Vedi il commento sopra per il motivo per cui attualmente non è garantito.
                    base_weight = cast(Tensor, module.base_layer.weight)
                    quant_state = getattr(base_weight, "quant_state", None)

                    if quant_state is None:
                        W = base_weight.to(torch.float32)
                    else:
                        # Quantizzazione a 4-bit.
                        # Questo cast è sempre valido. L'inferenza del tipo fallisce qui perché il
                        # modulo bnb.functional non viene trovato da ty per qualche motivo.
                        W = cast(
                            Tensor,
                            bnb.functional.dequantize_4bit(  # ty:ignore[possibly-missing-attribute]
                                base_weight.data,
                                quant_state,
                            ).to(torch.float32),
                        )

                    # Appiattisci la matrice dei pesi a (out_features, in_features).
                    W = W.view(W.shape[0], -1)

                    if self.settings.row_normalization == RowNormalization.FULL:
                        # Mantieni un riferimento alla matrice originale dei pesi per poterla sottrarre dopo.
                        W_org = W

                    if self.settings.row_normalization != RowNormalization.NONE:
                        # Ottieni le norme delle righe.
                        W_row_norms = LA.vector_norm(W, dim=1, keepdim=True)
                        # Normalizza la matrice dei pesi lungo le righe.
                        W = F.normalize(W, p=2, dim=1)

                    # Calcola lora_A = v^T W
                    # v è (d_out,), W è (d_out, d_in)
                    # v @ W -> (d_in,)
                    lora_A = (v @ W).view(1, -1)

                    # Calcola lora_B = -weight * v
                    # v è (d_out,)
                    lora_B = (-weight * v).view(-1, 1)

                    if self.settings.row_normalization == RowNormalization.PRE:
                        # Fai sì che l'adattatore LoRA si applichi alla matrice originale dei pesi.
                        lora_B = W_row_norms * lora_B
                    elif self.settings.row_normalization == RowNormalization.FULL:
                        # Approssima https://huggingface.co/blog/grimjim/norm-preserving-biprojected-abliteration
                        W = W + lora_B @ lora_A
                        # Normalizza la matrice dei pesi aggiustata lungo le righe.
                        W = F.normalize(W, p=2, dim=1)
                        # Ripristina le norme originali delle righe della matrice dei pesi.
                        W = W * W_row_norms
                        # Sottrai la matrice originale per trasformare W in un delta.
                        W = W - W_org
                        # Usa una SVD a basso rango per ottenere un'approssimazione della matrice.
                        r = self.peft_config.r

                        U, S, Vh = torch.svd_lowrank(W, q=2 * r + 4, niter=6)

                        # Tronca alla parte che vogliamo memorizzare nell'adattatore LoRA.
                        # Nota: svd_lowrank restituisce effettivamente V, quindi trasponi per ottenere Vh.
                        U = U[:, :r]
                        S = S[:r]
                        Vh = Vh[:, :r].T
                        # Trasferiscilo nei componenti dell'adattatore LoRA. Dividi i valori singolari
                        # equamente tra i due componenti per mantenere le loro norme bilanciate ed evitare
                        # potenziali problemi di stabilità numerica.
                        sqrt_S = torch.sqrt(S)
                        lora_B = U @ torch.diag(sqrt_S)
                        lora_A = torch.diag(sqrt_S) @ Vh

                    # Assegna agli adattatori. Il nome dell'adattatore è "default", perché è
                    # ciò che PEFT usa quando non viene specificato esplicitamente un nome, come sopra.
                    # Questi cast sono quindi validi.
                    weight_A = cast(Tensor, module.lora_A["default"].weight)
                    weight_B = cast(Tensor, module.lora_B["default"].weight)
                    weight_A.data = lora_A.to(weight_A.dtype)
                    weight_B.data = lora_B.to(weight_B.dtype)

    def _format_chat_template(self, chats: list[list[dict[str, str]]], add_generation_prompt: bool = True) -> list[str]:
        """Formatta i chat usando il template del tokenizer, con fallback a formattazione semplice."""
        try:
            return cast(
                list[str],
                self.tokenizer.apply_chat_template(
                    chats,
                    add_generation_prompt=add_generation_prompt,
                    tokenize=False,
                ),
            )
        except Exception:
            # Fallback: formattazione semplice per modelli senza chat_template
            results = []
            for chat in chats:
                parts = []
                for msg in chat:
                    role = msg.get("role", "user")
                    content = msg.get("content", "")
                    parts.append(f"[{role}]: {content}")
                if add_generation_prompt:
                    parts.append("[assistant]:")
                results.append("\n".join(parts))
            return results

    def generate(
        self,
        prompts: list[Prompt],
        **kwargs: Any,
    ) -> tuple[BatchEncoding, GenerateDecoderOnlyOutput | LongTensor]:
        chats = [
            [
                {"role": "system", "content": prompt.system},
                {"role": "user", "content": prompt.user},
            ]
            for prompt in prompts
        ]

        # Questo cast è valido perché list[str] è il tipo di ritorno
        # per l'operazione batch con tokenize=False.
        chat_prompts = self._format_chat_template(chats, add_generation_prompt=True)

        if self.settings.response_prefix:
            # Aggiungi il prefisso comune della risposta ai prompt così che la valutazione avvenga
            # nel punto in cui le risposte iniziano a differire per i diversi prompt.
            chat_prompts = [
                prompt + self.settings.response_prefix for prompt in chat_prompts
            ]

        inputs = self.tokenizer(
            chat_prompts,
            return_tensors="pt",
            padding=True,
            return_token_type_ids=False,
        ).to(self.model.device)

        # FIXME: Il controllore tipi è stato disabilitato qui a causa dell'interazione
        #        estremamente complessa tra le diverse firme di generate() e la delega dinamica.
        outputs = self.model.generate(
            **inputs,
            **kwargs,
            pad_token_id=self.tokenizer.pad_token_id,
            do_sample=False,  # Usa la decodifica greed per garantire output deterministici.
        )  # ty:ignore[call-non-callable]

        return inputs, outputs

    def get_responses(
        self,
        prompts: list[Prompt],
        skip_special_tokens: bool = False,
    ) -> list[str]:
        inputs, outputs = self.generate(
            prompts,
            max_new_tokens=self.settings.max_response_length,
        )

        return self.tokenizer.batch_decode(
            # Estrai la parte appena generata.
            # Questo cast è valido perché la proprietà input_ids è un Tensor
            # se il tokenizer viene invocato con return_tensors="pt", come sopra.
            outputs[:, cast(Tensor, inputs["input_ids"]).shape[1] :],
            skip_special_tokens=skip_special_tokens,
        )

    def get_responses_batched(
        self,
        prompts: list[Prompt],
        skip_special_tokens: bool = False,
    ) -> list[str]:
        responses = []
        for batch in batchify(prompts, self.settings.batch_size):
            for response in self.get_responses(
                batch,
                skip_special_tokens=skip_special_tokens,
            ):
                responses.append(response)

        return responses

    def get_residuals(self, prompts: list[Prompt]) -> Tensor:
        # Genera solo un token e restituisci i vettori residui
        # a quella posizione del token, per ogni prompt e layer.
        _, outputs = self.generate(
            prompts,
            max_new_tokens=1,
            output_hidden_states=True,
            return_dict_in_generate=True,
            # La cache KV non è necessaria qui perché abbiamo bisogno solo degli stati nascosti
            # per il primo token generato.
            use_cache=False,
        )

        # Questo cast è valido perché GenerateDecoderOnlyOutput è il tipo di ritorno
        # di model.generate con return_dict_in_generate=True.
        outputs = cast(GenerateDecoderOnlyOutput, outputs)

        # Stati nascosti per il primo (unico) token generato.
        # Questo cast è valido perché abbiamo passato output_hidden_states=True sopra.
        hidden_states = cast(tuple[tuple[FloatTensor]], outputs.hidden_states)[0]

        # Il tensore restituito ha forma (prompt, layer, componente).
        residuals = torch.stack(
            # layer_hidden_states ha forma (prompt, posizione, componente),
            # quindi questo estrae gli stati nascosti alla fine di ogni prompt,
            # e li impila sopra i layer.
            [layer_hidden_states[:, -1, :] for layer_hidden_states in hidden_states],
            dim=1,
        )

        # Esegui upcast del tipo di dati per evitare problemi di precisione (bfloat16) o range (float16)
        # durante i calcoli che coinvolgono vettori residui.
        residuals = residuals.to(torch.float32)

        if 0 <= self.settings.winsorization_quantile < 1:
            # Applica la winsorizzazione simmetrica a ogni layer dei residui per prompt.
            abs_residuals = torch.abs(residuals)
            # Ottieni i quantili (prompt, layer, 1) dei residui (prompt, layer, componente).
            thresholds = torch.quantile(
                abs_residuals,
                self.settings.winsorization_quantile,
                dim=2,
                keepdim=True,
            )
            residuals = torch.clamp(residuals, -thresholds, thresholds)

        if self.settings.offload_outputs_to_cpu:
            residuals = residuals.cpu()
            empty_cache()

        return residuals

    def get_residuals_batched(self, prompts: list[Prompt]) -> Tensor:
        residuals = []

        for batch in batchify(prompts, self.settings.batch_size):
            residuals.append(self.get_residuals(batch))

        return torch.cat(residuals, dim=0)

    def get_residuals_mean(self, prompts: list[Prompt]) -> Tensor:
        if not prompts:
            raise ValueError("prompts must not be empty")

        running_sum = None
        total_count = 0

        for batch in batchify(prompts, self.settings.batch_size):
            batch_residuals = self.get_residuals(batch)

            # Accumula in alta precisione sulla CPU per ridurre il picco di utilizzo VRAM.
            batch_sum = batch_residuals.sum(dim=0, dtype=torch.float64).cpu()

            if running_sum is None:
                running_sum = batch_sum
            else:
                running_sum += batch_sum

            total_count += batch_residuals.shape[0]

        assert running_sum is not None

        return (running_sum / total_count).to(torch.float32)

    def get_logits(self, prompts: list[Prompt]) -> Tensor:
        # Genera solo un token e restituisci i logit grezzi sul vocabolario
        # a quella posizione del token, per ogni prompt.
        _, outputs = self.generate(
            prompts,
            max_new_tokens=1,
            output_logits=True,
            return_dict_in_generate=True,
            use_cache=False,
        )

        # Questo cast è valido perché GenerateDecoderOnlyOutput è il tipo di ritorno
        # di model.generate con return_dict_in_generate=True.
        outputs = cast(GenerateDecoderOnlyOutput, outputs)

        # Logit per il primo (unico) token generato.
        # Usa logit grezzi, non punteggi di generazione elaborati; i processori possono inserire
        # -inf per i token soppressi, il che può rendere la divergenza KL valutata a NaN.
        # Questo cast è valido perché abbiamo passato output_logits=True sopra.
        logits = cast(tuple[FloatTensor], outputs.logits)[0]

        # Il tensore restituito ha forma (prompt, token).
        if self.settings.offload_outputs_to_cpu:
            del outputs
            logits = logits.cpu()
            empty_cache()

        return logits

    def get_logits_batched(self, prompts: list[Prompt]) -> Tensor:
        logits = []

        for batch in batchify(prompts, self.settings.batch_size):
            logits.append(self.get_logits(batch))

        return torch.cat(logits, dim=0)

    def stream_chat_response(self, chat: list[dict[str, str]]) -> str:
        # Usa il template del tokenizer con fallback a formattazione semplice.
        chat_prompt = self._format_chat_template([chat], add_generation_prompt=True)[0]

        inputs = self.tokenizer(
            chat_prompt,
            return_tensors="pt",
            return_token_type_ids=False,
        ).to(self.model.device)

        streamer = TextStreamer(
            # Il costruttore di TextStreamer annota questo parametro con il tipo AutoTokenizer,
            # che non ha senso perché AutoTokenizer è una classe factory,
            # non una classe base da cui i tokenizer ereditano.
            self.tokenizer,  # ty:ignore[invalid-argument-type]
            skip_prompt=True,
            skip_special_tokens=True,
        )

        # FIXME: Il controllore tipi è stato disabilitato qui a causa dell'interazione
        #        estremamente complessa tra le diverse firme di generate() e la delega dinamica.
        outputs = self.model.generate(
            **inputs,
            streamer=streamer,
            max_new_tokens=4096,
        )  # ty:ignore[call-non-callable]

        # Questo cast è valido perché str è il tipo di ritorno
        # quando si passa una sequenza di ID token.
        return cast(
            str,
            self.tokenizer.decode(
                outputs[0, inputs["input_ids"].shape[1] :],
                skip_special_tokens=True,
            ),
        )
