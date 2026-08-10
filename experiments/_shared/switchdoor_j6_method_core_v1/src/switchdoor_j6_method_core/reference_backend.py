"""Runnable Transformers/PEFT implementation of the narrow ``TensorBackend``.

The shared runner remains the only owner of sample order, effective batches,
loss weights, epochs and candidate definitions.  This backend performs only
host-side latent lookup and tensor/model work.  It is intentionally written as
a readable reference that a server agent may adapt for distributed execution.
"""

from __future__ import annotations

import hashlib
import importlib
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .artifacts import checkpoint_artifact_identity
from .domain import RULE_FIELDS, RULE_ORDER, RULE_VALUE_WEIGHTS
from .errors import ContractError
from .io import sha256_file, sha256_json, write_json
from .model_io import (
    discover_language_linear_targets,
    hidden_size,
    inject_registered_lora,
    input_device,
    load_lora,
    load_registered_base_model,
    trainable_names,
)
from .semantic import value_character_spans
from .soft_prefix import (
    PrefixSample,
    SoftPrefixInterface,
    alignment_user_text,
    candidate_field_token_log_likelihoods,
    per_sample_span_losses,
    per_sample_weighted_span_losses,
    rule_user_text,
    span_hidden_means,
    weighted_sample_loss,
)


def _torch() -> Any:
    try:
        return importlib.import_module("torch")
    except ImportError as exc:  # pragma: no cover - server dependency
        raise RuntimeError("reference backend requires PyTorch") from exc


def _load_state(path: str | Path, torch: Any) -> Mapping[str, Any]:
    try:
        value = torch.load(path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, TypeError) as exc:
        raise ContractError(f"could not load tensor state: {path}") from exc
    if isinstance(value, Mapping) and isinstance(value.get("state_dict"), Mapping):
        value = value["state_dict"]
    if not isinstance(value, Mapping) or not value:
        raise ContractError("tensor initialization artifact is not a state dict")
    return value


def _strict_load(
    module: Any, state: Mapping[str, Any], *, allowed_missing: set[str] | None = None
) -> None:
    result = module.load_state_dict(dict(state), strict=False)
    missing = set(result.missing_keys)
    unexpected = set(result.unexpected_keys)
    if missing != (allowed_missing or set()) or unexpected:
        raise ContractError(
            f"state dict differs; missing={sorted(missing)}, unexpected={sorted(unexpected)}"
        )


def _save_state(module: Any, path: Path, torch: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        name: value.detach().cpu().contiguous()
        for name, value in module.state_dict().items()
    }
    torch.save(state, path)


def _module_state_identity(module: Any, torch: Any) -> str:
    entries: list[dict[str, Any]] = []
    for name, value in sorted(module.state_dict().items()):
        tensor = value.detach().cpu().contiguous()
        raw = tensor.view(torch.uint8).numpy().tobytes()
        entries.append(
            {
                "name": name,
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        )
    if not entries:
        raise ContractError("initialized method component has no tensor state")
    return sha256_json(entries)


def _finite_scalar(value: Any, *, label: str) -> Any:
    torch = _torch()
    if (
        not isinstance(value, torch.Tensor)
        or value.ndim != 0
        or not bool(torch.isfinite(value))
    ):
        raise ContractError(f"{label} must be one finite scalar tensor")
    return value


class ReferenceTensorBackend:
    """Stateful two-stage backend used by every registered method plugin."""

    def __init__(
        self,
        *,
        runtime: Mapping[str, Any],
        suite_config: Mapping[str, Any],
        method: Any,
        components: Mapping[str, Any] | None = None,
    ) -> None:
        self.runtime = dict(runtime)
        self.suite_config = suite_config
        self.method = method
        self.hooks = method.method_hooks
        self.components = dict(components or {})
        self.torch = self.components.get("torch") or _torch()
        self.base_model: Any = None
        self.tokenizer: Any = None
        self.projector: Any = None
        self.interface: SoftPrefixInterface | None = None
        self.alignment_objective: Any = None
        self.decoder: Any = None
        self.teacher_projector: Any = None
        self.teacher_interface: SoftPrefixInterface | None = None
        self.optimizer: Any = None
        self.scheduler: Any = None
        self.optimizer_contract: dict[str, Any] | None = None
        self.stage: str | None = None
        self.context: dict[str, Any] = {}
        self.projector_metadata: dict[str, Any] = {}
        self.alignment_component_roles: dict[str, list[str]] = {}
        self.final_component_roles: dict[str, list[str]] = {}
        self.method_component_initialization: dict[str, dict[str, Any]] = {}
        self.active_lora_dropout_modules: list[str] = []
        self.diagnostic_sums: dict[str, float] = {}
        self.diagnostic_weights: dict[str, float] = {}
        self.semantic_diagnostics: dict[str, dict[str, Any]] = {}
        self.reconstruction_additive = {
            "squared_error_sum": 0.0,
            "target_sum": 0.0,
            "target_squared_sum": 0.0,
            "element_count": 0,
        }
        self.method_diagnostics_summary: dict[str, Any] = {}
        self.method_diagnostics_sidecar: dict[str, str] = {}

    # ------------------------------------------------------------------ model
    def _ensure_base(self) -> None:
        if self.base_model is not None:
            return
        if "model" in self.components and "tokenizer" in self.components:
            self.base_model = self.components["model"]
            self.tokenizer = self.components["tokenizer"]
            for parameter in self.base_model.parameters():
                parameter.requires_grad_(False)
        else:
            _, _, self.base_model, self.tokenizer = load_registered_base_model(
                self.runtime, self.suite_config
            )
        self.base_model.eval()

    @property
    def llm_hidden_size(self) -> int:
        self._ensure_base()
        return hidden_size(self.base_model)

    @property
    def projector_device(self) -> Any:
        requested = self.runtime.get("projector_device")
        return (
            self.torch.device(requested) if requested else input_device(self.base_model)
        )

    def _build_projector(self) -> Any:
        builder = getattr(self.hooks, "build_projector", None)
        if not callable(builder):
            raise ContractError("method plugin does not provide build_projector")
        built = builder(
            llm_hidden_size=self.llm_hidden_size,
            suite_config=self.suite_config,
        )
        metadata: dict[str, Any] = {}
        if isinstance(built, tuple):
            if len(built) != 2 or not isinstance(built[1], Mapping):
                raise ContractError("projector builder returned an invalid receipt")
            built, metadata = built
        if not isinstance(built, self.torch.nn.Module):
            raise ContractError("method projector is not a torch module")
        self.projector_metadata = dict(metadata)
        built.to(device=self.projector_device, dtype=self.torch.float32)
        return built

    def _load_raw_projector(self, context: Mapping[str, Any]) -> None:
        receipt = context["raw_projector_initialization"]
        state = _load_state(receipt["artifact_path"], self.torch)
        allowed_missing = (
            {"locality_bias"}
            if self.method.recipe_id == "j68.local16_soft_grid"
            else set()
        )
        _strict_load(self.projector, state, allowed_missing=allowed_missing)

    def _make_interface(self, projector: Any) -> SoftPrefixInterface:
        return SoftPrefixInterface(
            base_model=self.base_model,
            tokenizer=self.tokenizer,
            projector=projector,
            enable_thinking=False,
        )

    def execution_attestation(self) -> Mapping[str, Any]:
        self._ensure_base()
        if any(parameter.requires_grad for parameter in self.base_model.parameters()):
            raise ContractError("base model is not frozen before alignment")
        embeddings = self.base_model.get_input_embeddings()
        output = getattr(self.base_model, "get_output_embeddings", lambda: None)()
        if embeddings is None or any(
            parameter.requires_grad for parameter in embeddings.parameters()
        ):
            raise ContractError("token embeddings are not frozen")
        if output is not None and any(
            parameter.requires_grad for parameter in output.parameters()
        ):
            raise ContractError("LM head is not frozen")
        # The runner compares this live result byte-for-byte with the registered
        # runtime attestation after model loading and freeze checks above.
        return dict(self.runtime["execution_attestation"])

    # -------------------------------------------------------------- optimizer
    def _reset_stream(self, stage: str) -> None:
        stream = self.context["paired_stochastic_stream"]
        key = "alignment_stream_seed" if stage == "alignment" else "rule_stream_seed"
        seed = int(stream[key])
        self.torch.manual_seed(seed)
        if self.torch.cuda.is_available():
            self.torch.cuda.manual_seed_all(seed)

    def _reset_component_initialization(self, component: str) -> int:
        seed = int(
            sha256_json([int(self.context["seed"]), self.method.recipe_id, component])[
                :15
            ],
            16,
        )
        self.torch.manual_seed(seed)
        if self.torch.cuda.is_available():
            self.torch.cuda.manual_seed_all(seed)
        return seed

    def _record_component_initialization(
        self, component: str, module: Any, seed: int
    ) -> None:
        self.method_component_initialization[component] = {
            "seed": seed,
            "initial_state_identity": _module_state_identity(module, self.torch),
        }

    def _add_diagnostic(self, name: str, value: Any, *, weight: float = 1.0) -> None:
        scalar = (
            float(value.detach().float().cpu())
            if isinstance(value, self.torch.Tensor)
            else float(value)
        )
        if not math.isfinite(scalar) or not math.isfinite(weight) or weight <= 0:
            raise ContractError("method diagnostic is non-finite or has invalid weight")
        self.diagnostic_sums[name] = (
            self.diagnostic_sums.get(name, 0.0) + scalar * weight
        )
        self.diagnostic_weights[name] = self.diagnostic_weights.get(name, 0.0) + weight

    def _add_semantic_diagnostic(
        self, *, field: str, prediction: Any, target: Any
    ) -> None:
        prediction = prediction.detach().float().reshape(-1)
        target = target.detach().to(prediction).reshape(-1)
        if prediction.shape != target.shape or not bool(
            self.torch.isfinite(prediction).all() and self.torch.isfinite(target).all()
        ):
            raise ContractError("semantic diagnostic tensors differ")
        cosine = self.torch.nn.functional.cosine_similarity(
            prediction.unsqueeze(0), target.unsqueeze(0), dim=-1
        )[0]
        entry = self.semantic_diagnostics.get(field)
        if entry is None:
            entry = {
                "count": 0,
                "cosine_sum": prediction.new_zeros(()),
                "prediction_sum": self.torch.zeros_like(prediction),
                "prediction_squared_sum": self.torch.zeros_like(prediction),
            }
            self.semantic_diagnostics[field] = entry
        entry["count"] += 1
        entry["cosine_sum"] += cosine
        entry["prediction_sum"] += prediction
        entry["prediction_squared_sum"] += prediction.square()

    def _finalize_method_diagnostics(self) -> dict[str, Any]:
        metrics: dict[str, Any] = {
            name: self.diagnostic_sums[name] / self.diagnostic_weights[name]
            for name in sorted(self.diagnostic_sums)
        }
        if self.semantic_diagnostics:
            cosine_by_field: dict[str, float] = {}
            variance_by_field: dict[str, float] = {}
            for field, entry in sorted(self.semantic_diagnostics.items()):
                count = int(entry["count"])
                cosine_by_field[field] = float(entry["cosine_sum"].cpu()) / count
                mean = entry["prediction_sum"] / count
                variance = entry["prediction_squared_sum"] / count - mean.square()
                variance_by_field[field] = float(variance.clamp_min(0).mean())
            metrics["semantic_atom_cosine_by_field"] = cosine_by_field
            metrics["semantic_atom_cosine_macro"] = sum(cosine_by_field.values()) / len(
                cosine_by_field
            )
            metrics["semantic_prediction_variance_by_field"] = variance_by_field
        additive = self.reconstruction_additive
        if int(additive["element_count"]) > 0:
            count = int(additive["element_count"])
            total_variation = (
                float(additive["target_squared_sum"])
                - float(additive["target_sum"]) ** 2 / count
            )
            metrics["dataset_aggregated_variance_normalized_r2"] = (
                1.0 - float(additive["squared_error_sum"]) / total_variation
                if total_variation > 0
                else None
            )
        return {
            "schema_version": 1,
            "recipe_id": self.method.recipe_id,
            "scope": "training_trajectory_diagnostics",
            "metrics": metrics,
            "enters_loss_or_selection": False,
        }

    def _trainable_parameters(self) -> list[Any]:
        modules = [
            self.projector,
            self.alignment_objective,
            self.decoder,
            self.base_model,
        ]
        values: list[Any] = []
        seen: set[int] = set()
        for module in modules:
            if module is None:
                continue
            for parameter in module.parameters():
                if parameter.requires_grad and id(parameter) not in seen:
                    values.append(parameter)
                    seen.add(id(parameter))
        if not values:
            raise ContractError("training stage has no trainable tensor")
        return values

    def _ensure_optimizer(self, spec: Mapping[str, Any]) -> None:
        normalized = dict(spec)
        if self.optimizer is not None:
            if normalized != self.optimizer_contract:
                raise ContractError("core optimizer contract changed within a stage")
            return
        if normalized.get("name") != "adamw" or normalized.get("scheduler") != "cosine":
            raise ContractError(
                "reference backend received an unsupported core optimizer"
            )
        parameters = self._trainable_parameters()
        self.optimizer = self.torch.optim.AdamW(
            parameters,
            lr=float(normalized["learning_rate"]),
            weight_decay=float(normalized["weight_decay"]),
        )
        total = int(normalized["total_updates"])
        # Match the already validated J6.2 reference schedule: a nonzero warmup
        # ratio receives ceil(total * ratio) optimizer steps.
        warmup = math.ceil(total * float(normalized["warmup_ratio"]))

        def rate(step: int) -> float:
            if warmup and step < warmup:
                return float(step + 1) / warmup
            progress = (step - warmup) / max(1, total - warmup)
            return 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))

        self.scheduler = self.torch.optim.lr_scheduler.LambdaLR(self.optimizer, rate)
        self.optimizer_contract = normalized

    def _finish_step(self, spec: Mapping[str, Any], loss: Any) -> float:
        _finite_scalar(loss, label="total step loss")
        parameters = self._trainable_parameters()
        for parameter in parameters:
            if parameter.grad is not None and not bool(
                self.torch.isfinite(parameter.grad).all()
            ):
                raise ContractError("training produced a non-finite gradient")
        self.torch.nn.utils.clip_grad_norm_(
            parameters, float(spec["max_grad_norm"]), error_if_nonfinite=True
        )
        self.optimizer.step()
        self.scheduler.step()
        return float(loss.detach().cpu())

    # --------------------------------------------------------------- examples
    def _latent_history(self, frame_ids: Sequence[str]) -> Any:
        root = Path(self.context["latent_dir"])
        frames: list[np.ndarray] = []
        for frame_id in frame_ids:
            if (
                not isinstance(frame_id, str)
                or not frame_id
                or "/" in frame_id
                or "\\" in frame_id
            ):
                raise ContractError("unsafe host-only latent frame identifier")
            path = root / f"{frame_id}.npy"
            try:
                value = np.load(path, allow_pickle=False)
            except Exception as exc:
                raise ContractError(
                    f"could not load observed latent {frame_id}"
                ) from exc
            if value.shape != tuple(self.suite_config["encoder"]["latent_shape"]):
                raise ContractError("observed latent shape differs from suite")
            if not np.isfinite(value).all():
                raise ContractError("observed latent contains non-finite values")
            frames.append(value)
        return np.stack(frames)

    def _alignment_sample(
        self,
        item: Any,
        *,
        target_text: str | None = None,
        spans: Mapping[str, tuple[int, int]] | None = None,
    ) -> PrefixSample:
        payload = item.model_input
        if set(payload) != {"frame_indices", "incoming_actions", "question"}:
            raise ContractError("alignment model payload fields differ")
        return PrefixSample(
            record_key=item.record_key,
            system_prompt=str(self._alignment_prompt),
            user_text=alignment_user_text(
                frame_indices=payload["frame_indices"],
                incoming_actions=payload["incoming_actions"],
                question=payload["question"],
            ),
            frames=self._latent_history(item.latent_frame_ids),
            frame_indices=tuple(payload["frame_indices"]),
            incoming_actions=tuple(payload["incoming_actions"]),
            target_text=target_text if target_text is not None else item.target_text,
            target_spans=spans if spans is not None else item.target_value_spans,
        )

    def _rule_sample(
        self, item: Any, *, target_text: str, spans: Mapping[str, tuple[int, int]]
    ) -> PrefixSample:
        payload = item.public_input.model_input_payload()
        if set(payload) != {"frames", "actions", "frame_indices", "incoming_actions"}:
            raise ContractError("rule model payload fields differ")
        return PrefixSample(
            record_key=item.record_key,
            system_prompt=str(self._rule_prompt),
            user_text=rule_user_text(
                frame_indices=payload["frame_indices"],
                incoming_actions=payload["incoming_actions"],
            ),
            frames=payload["frames"],
            frame_indices=tuple(payload["frame_indices"]),
            incoming_actions=tuple(payload["incoming_actions"]),
            target_text=target_text,
            target_spans=spans,
        )

    # --------------------------------------------------------------- alignment
    def begin_alignment(
        self, *, context: Mapping[str, Any], method: Any
    ) -> Mapping[str, Any]:
        if method.recipe_id != self.method.recipe_id:
            raise ContractError("backend received a different method recipe")
        self._ensure_base()
        self.context = dict(context)
        self.method_component_initialization = {}
        self.diagnostic_sums = {}
        self.diagnostic_weights = {}
        self.semantic_diagnostics = {}
        self.reconstruction_additive = {
            "squared_error_sum": 0.0,
            "target_sum": 0.0,
            "target_squared_sum": 0.0,
            "element_count": 0,
        }
        self.method_diagnostics_summary = {}
        self.method_diagnostics_sidecar = {}
        self._reset_component_initialization("projector_builder")
        self.projector = self._build_projector()
        self._load_raw_projector(context)
        for parameter in self.projector.parameters():
            parameter.requires_grad_(True)
        self.interface = self._make_interface(self.projector)
        builder = getattr(self.hooks, "build_alignment_objective", None)
        if callable(builder):
            component_seed = self._reset_component_initialization("alignment_objective")
            self.alignment_objective = builder(llm_hidden_size=self.llm_hidden_size)
            self.alignment_objective.to(
                device=self.projector_device, dtype=self.torch.float32
            )
            for parameter in self.alignment_objective.parameters():
                parameter.requires_grad_(True)
            self._record_component_initialization(
                "alignment_objective", self.alignment_objective, component_seed
            )
        decoder_builder = getattr(self.hooks, "build_decoder", None)
        if callable(decoder_builder):
            component_seed = self._reset_component_initialization(
                "reconstruction_decoder"
            )
            self.decoder = decoder_builder(
                llm_hidden_size=self.llm_hidden_size,
                suite_config=self.suite_config,
            ).to(device=self.projector_device, dtype=self.torch.float32)
            self._record_component_initialization(
                "reconstruction_decoder", self.decoder, component_seed
            )
        if self.method.recipe_id == "j67.global16_distilled_student":
            self._load_teacher()
        self.stage = "alignment"
        self.optimizer = self.scheduler = self.optimizer_contract = None
        self._reset_stream("alignment")
        self._audit_alignment_scope()
        return {
            "trainable_scope": list(
                context["recipe_contract"]["alignment_trainable_scope"]
            ),
            "encoder_frozen": True,
            "language_model_frozen": not any(
                parameter.requires_grad for parameter in self.base_model.parameters()
            ),
            "raw_initialization_identity": context["scientific_bindings"][
                "raw_initialization_identity"
            ],
        }

    def _audit_alignment_scope(self) -> None:
        if any(parameter.requires_grad for parameter in self.base_model.parameters()):
            raise ContractError("language model became trainable during alignment")
        if not trainable_names(self.projector):
            raise ContractError("projector is not trainable during alignment")
        recipe = self.method.recipe_id
        if recipe in {"j64.multitask_qformer", "j65.semantic_embedding"}:
            if self.alignment_objective is None or not trainable_names(
                self.alignment_objective
            ):
                raise ContractError("registered train-only alignment head is absent")
        elif self.alignment_objective is not None:
            raise ContractError("unregistered alignment head was constructed")
        if (recipe == "j66.latent_reconstruction") != (self.decoder is not None):
            raise ContractError("reconstruction decoder scope differs")
        if self.teacher_projector is not None and any(
            parameter.requires_grad for parameter in self.teacher_projector.parameters()
        ):
            raise ContractError("distillation teacher is not frozen")

    @property
    def _alignment_prompt(self) -> str:
        return self._current_prompt["alignment_system"]

    @property
    def _rule_prompt(self) -> str:
        return self._current_prompt["rule_system"]

    def _generation_backward(self, batch: Any) -> Any:
        micro = max(1, int(self.runtime.get("alignment_micro_batch_size", 1)))
        total = self.torch.zeros((), device=self.projector_device)
        for offset in range(0, len(batch.items), micro):
            items = batch.items[offset : offset + micro]
            samples = [self._alignment_sample(item) for item in items]
            result = self.interface.forward(samples)
            per_sample = per_sample_span_losses(
                result, [tuple(item.target_value_spans) for item in items]
            )
            loss = weighted_sample_loss(
                per_sample, [item.loss_weight for item in items]
            )
            _finite_scalar(loss, label="broad generation loss").backward()
            total = total + loss.detach().to(total)
        return total

    def _j64_backward(self, batch: Any) -> Any:
        samples = [self._alignment_sample(item) for item in batch.items]
        pooled_visual: list[Any] = []
        positive_texts: list[str] = []
        negative_texts: list[str] = []
        semantic_keys: list[str] = []
        for item, sample in zip(batch.items, samples, strict=True):
            projected, _ = self.interface.project_sample(sample)
            pooled_visual.append(projected.reshape(-1, projected.shape[-1]).mean(dim=0))
            annotation = self.hooks.alignment_annotation(item.record_key)["supervision"]
            positive_texts.append(str(annotation["positive_text"]))
            negative_texts.append(str(annotation["negative_text"]))
            semantic_keys.append(str(annotation["semantic_key"]))
        positive = self.interface.encode_frozen_text(
            positive_texts, [(0, len(value)) for value in positive_texts]
        ).to(self.projector_device)
        negative = self.interface.encode_frozen_text(
            negative_texts, [(0, len(value)) for value in negative_texts]
        ).to(self.projector_device)
        zero = pooled_visual[0].new_zeros(())
        result = self.alignment_objective(
            zero,
            projected_tokens=self.torch.stack(pooled_visual).unsqueeze(1),
            positive_text_embeddings=positive,
            negative_text_embeddings=negative,
            semantic_keys=semantic_keys,
            loss_weights=self.torch.tensor(
                [item.loss_weight for item in batch.items],
                device=self.projector_device,
            ),
        )
        loss = _finite_scalar(result["loss"], label="J6.4 auxiliary loss")
        for name in (
            "itc_retrieval_recall_at_1",
            "itm_balanced_accuracy",
            "hard_negative_accuracy",
        ):
            self._add_diagnostic(name, result[name])
        loss.backward()
        return loss.detach()

    def _j65_backward(self, batch: Any) -> Any:
        total = self.torch.zeros((), device=self.projector_device)
        prepared: list[tuple[Any, Any, Sequence[Mapping[str, Any]]]] = []
        target_texts: list[str] = []
        target_spans: list[tuple[int, int]] = []
        for item in batch.items:
            sample = self._alignment_sample(item)
            projected, _ = self.interface.project_sample(sample)
            annotations = self.hooks.alignment_annotations(item.record_key)
            if not annotations:
                raise ContractError("J6.5 record has no semantic atoms")
            prepared.append((item, projected, annotations))
            for annotation in annotations:
                supervision = annotation["supervision"]
                target_texts.append(str(supervision["target_prompt"]))
                target_spans.append(
                    tuple(int(value) for value in supervision["value_character_span"])
                )
        semantic_targets = self.interface.encode_frozen_text(
            target_texts, target_spans, overlap_spans=True
        ).to(self.projector_device)
        cursor = 0
        for item, projected, annotations in prepared:
            record_loss = projected.new_zeros(())
            for annotation in annotations:
                supervision = annotation["supervision"]
                indices = tuple(
                    int(value) for value in supervision["evidence_frame_indices"]
                )
                evidence = self.torch.cat(
                    [projected[index] for index in indices], dim=0
                )
                target = semantic_targets[cursor : cursor + 1]
                cursor += 1
                result = self.alignment_objective(
                    projected.new_zeros(()),
                    evidence_visual_tokens=evidence.unsqueeze(0),
                    semantic_targets=target,
                    atom_fields=[str(supervision["field"])],
                    record_keys=[item.record_key],
                    loss_weights=self.torch.ones(1, device=self.projector_device),
                )
                self._add_semantic_diagnostic(
                    field=str(supervision["field"]),
                    prediction=result["semantic_predictions"][0],
                    target=result["semantic_targets"][0],
                )
                record_loss = record_loss + result["loss"] / len(annotations)
            weighted = float(item.loss_weight) * record_loss
            _finite_scalar(weighted, label="J6.5 auxiliary loss").backward()
            total = total + weighted.detach()
        return total

    def _j66_backward(self, batch: Any) -> Any:
        total = self.torch.zeros((), device=self.projector_device)
        for item in batch.items:
            sample = self._alignment_sample(item)
            _, base = self.interface.project_sample(sample)
            prediction = self.decoder(base)
            target = self.torch.as_tensor(
                sample.frames, device=prediction.device, dtype=prediction.dtype
            )
            reconstruction, diagnostics = self.hooks.reconstruction_loss(
                prediction, target
            )
            self._add_diagnostic(
                "normalized_mse",
                diagnostics["normalized_mse"],
                weight=float(item.loss_weight),
            )
            self._add_diagnostic(
                "mean_patch_cosine",
                diagnostics["mean_patch_cosine"],
                weight=float(item.loss_weight),
            )
            for name in (
                "squared_error_sum",
                "target_sum",
                "target_squared_sum",
            ):
                self.reconstruction_additive[name] += float(diagnostics[name].cpu())
            self.reconstruction_additive["element_count"] += int(
                diagnostics["element_count"]
            )
            combined = self.hooks.combine_alignment_loss(
                prediction.new_zeros(()), reconstruction
            )
            weighted = float(item.loss_weight) * combined
            _finite_scalar(weighted, label="J6.6 reconstruction loss").backward()
            total = total + weighted.detach()
        return total

    def _load_teacher(self) -> None:
        module = importlib.import_module("j67_teacher_student.plugin")
        teacher_hooks = module.build_teacher_plugin()
        self._reset_component_initialization("teacher_projector_builder")
        teacher = teacher_hooks.build_projector(
            llm_hidden_size=self.llm_hidden_size,
            suite_config=self.suite_config,
        ).to(device=self.projector_device, dtype=self.torch.float32)
        checkpoint = Path(self.context["lineage"]["teacher_alignment_checkpoint_path"])
        _strict_load(teacher, _load_state(checkpoint / "projector.pt", self.torch))
        teacher.eval()
        for parameter in teacher.parameters():
            parameter.requires_grad_(False)
        self.teacher_projector = teacher
        self.teacher_interface = self._make_interface(teacher)

    @staticmethod
    def _candidate_scores(result: Any, candidates: Sequence[Any]) -> Any:
        torch = _torch()
        scores: list[Any] = []
        for index, candidate in enumerate(candidates):
            log_probs = torch.nn.functional.log_softmax(
                result.logits[index, :-1].float(), dim=-1
            )
            parts: list[Any] = []
            for name in candidate.value_spans_by_fact_path:
                labels = result.labels_by_span[name][index, 1:]
                mask = labels != -100
                safe = labels.masked_fill(~mask, 0)
                selected = log_probs.gather(-1, safe.unsqueeze(-1)).squeeze(-1)
                parts.append((selected * mask).sum() / mask.sum())
            scores.append(torch.stack(parts).mean())
        return torch.stack(scores)

    def _j67_backward(self, batch: Any) -> Any:
        total = self.torch.zeros((), device=self.projector_device)
        for item in batch.items:
            candidates = item.observable_candidates
            if len(candidates) < 2:
                raise ContractError("J6.7 requires observable candidate alternatives")
            student_samples = [
                self._alignment_sample(
                    item,
                    target_text=candidate.text,
                    spans=candidate.value_spans_by_fact_path,
                )
                for candidate in candidates
            ]
            student_result = self.interface.forward(student_samples)
            student_scores = self._candidate_scores(
                student_result, candidates
            ).unsqueeze(0)
            with self.torch.no_grad():
                teacher_result = self.teacher_interface.forward(student_samples)
                teacher_scores = self._candidate_scores(
                    teacher_result, candidates
                ).unsqueeze(0)
            candidate_loss = self.hooks.candidate_kl(
                student_scores,
                teacher_scores,
                candidate_mask=self.torch.ones_like(
                    student_scores, dtype=self.torch.bool
                ),
                sample_weights=self.torch.ones(1, device=student_scores.device),
            )
            names = tuple(candidates[0].value_spans_by_fact_path)
            student_hidden = self.torch.stack(
                span_hidden_means(
                    student_result, [names, *(() for _ in candidates[1:])]
                )
            )
            with self.torch.no_grad():
                teacher_hidden = self.torch.stack(
                    span_hidden_means(
                        teacher_result, [names, *(() for _ in candidates[1:])]
                    )
                )
            hidden_loss = self.hooks.value_hidden_loss(
                student_hidden,
                teacher_hidden,
                span_weights=self.torch.ones(len(names), device=student_hidden.device),
            )
            self._add_diagnostic(
                "observable_candidate_kl",
                candidate_loss,
                weight=float(item.loss_weight),
            )
            self._add_diagnostic(
                "observable_value_hidden_cosine",
                1.0 - hidden_loss,
                weight=float(item.loss_weight),
            )
            combined = self.hooks.combine_alignment_loss(
                student_scores.new_zeros(()), candidate_loss, hidden_loss
            )
            weighted = float(item.loss_weight) * combined
            _finite_scalar(weighted, label="J6.7 distillation loss").backward()
            total = total + weighted.detach()
        return total

    def _j68_diagnostics(self, batch: Any) -> None:
        module = importlib.import_module("j68_locality_projector.method")
        with self.torch.no_grad():
            for item in batch.items:
                sample = self._alignment_sample(item)
                try:
                    parameter = next(self.projector.parameters())
                except (
                    StopIteration
                ) as exc:  # pragma: no cover - scope audit catches first
                    raise ContractError("locality projector has no parameters") from exc
                frames = self.torch.as_tensor(
                    sample.frames, device=parameter.device, dtype=parameter.dtype
                )
                base, attention = self.projector.base_tokens(
                    frames, return_attention=True
                )
                locality = module.attention_locality_mass(attention)
                pairwise = module.soft_token_pairwise_cosine(base)
                frame_weight = float(item.loss_weight) / max(1, int(base.shape[0]))
                for value in locality:
                    self._add_diagnostic(
                        "attention_locality_mass", value, weight=frame_weight
                    )
                for value in pairwise:
                    self._add_diagnostic(
                        "soft_token_pairwise_cosine", value, weight=frame_weight
                    )

    def alignment_step(self, batch: Any) -> Mapping[str, Any]:
        if self.stage != "alignment" or tuple(batch.objectives) != tuple(
            self.context["recipe_contract"]["alignment_objectives"]
        ):
            raise ContractError("alignment step stage/objectives differ")
        self._current_prompt = dict(batch.prompt)
        self._ensure_optimizer(batch.optimizer)
        self.optimizer.zero_grad(set_to_none=True)
        total = self._generation_backward(batch)
        recipe = self.method.recipe_id
        if recipe == "j64.multitask_qformer":
            total = total + self._j64_backward(batch)
        elif recipe == "j65.semantic_embedding":
            total = total + self._j65_backward(batch)
        elif recipe == "j66.latent_reconstruction":
            total = total + self._j66_backward(batch)
        elif recipe == "j67.global16_distilled_student":
            total = total + self._j67_backward(batch)
        elif recipe == "j68.local16_soft_grid":
            self._j68_diagnostics(batch)
        value = self._finish_step(batch.optimizer, total)
        return {
            "contract_identity": batch.contract_identity,
            "loss": value,
            "optimizer_step": True,
        }

    # --------------------------------------------------------------- artifacts
    def _alignment_metadata(self, weight_files: Sequence[str]) -> dict[str, Any]:
        recipe = self.method.recipe_id
        metadata: dict[str, Any] = {
            "backend": "transformers_peft_reference_v1",
            "weight_file_roles": dict(self.alignment_component_roles),
            "method_component_initialization": dict(
                self.method_component_initialization
            ),
            "method_diagnostics": dict(self.method_diagnostics_summary),
            "method_diagnostics_sidecar": dict(self.method_diagnostics_sidecar),
        }
        if recipe in {"j64.multitask_qformer", "j65.semantic_embedding"}:
            metadata["train_only_heads_exported"] = False
        if recipe == "j66.latent_reconstruction":
            metadata["reconstruction_decoder_exported_for_rule_sft_or_inference"] = (
                False
            )
        if recipe == "j68.local16_soft_grid":
            metadata["paired_projector_receipt"] = self.projector_metadata
        return metadata

    def save_alignment_checkpoint(
        self, *, context: Mapping[str, Any], method: Any
    ) -> Mapping[str, Any]:
        root = Path(context["output_dir"]) / "alignment_checkpoint"
        root.mkdir(parents=True, exist_ok=False)
        _save_state(self.projector, root / "projector.pt", self.torch)
        files = ["projector.pt"]
        self.alignment_component_roles = {"projector.pt": ["projector"]}
        if self.decoder is not None:
            _save_state(self.decoder, root / "reconstruction_decoder.pt", self.torch)
            files.append("reconstruction_decoder.pt")
            self.alignment_component_roles["reconstruction_decoder.pt"] = [
                "reconstruction_decoder"
            ]
        self.method_diagnostics_summary = self._finalize_method_diagnostics()
        write_json(root / "method_diagnostics.json", self.method_diagnostics_summary)
        self.method_diagnostics_sidecar = {
            "path": "method_diagnostics.json",
            "sha256": sha256_file(root / "method_diagnostics.json"),
        }
        return {
            "checkpoint_path": str(root),
            "weight_files": files,
            "method_metadata": self._alignment_metadata(files),
        }

    # ---------------------------------------------------------------- rule SFT
    def _inject_lora(self) -> None:
        callback = self.components.get("inject_lora")
        if callback is not None:
            self.base_model = callback(self.base_model, self.suite_config)
        else:
            targets = discover_language_linear_targets(self.base_model)
            self.base_model = inject_registered_lora(
                self.base_model,
                target_modules=targets["target_modules"],
                suite_config=self.suite_config,
            )
        for name, parameter in self.base_model.named_parameters():
            parameter.requires_grad_("lora_" in name.lower())
        state = _load_state(
            self.context["lora_initialization"]["artifact_path"], self.torch
        )
        named = dict(self.base_model.named_parameters())
        expected = {name for name in named if "lora_" in name.lower()}
        if set(state) != expected:
            raise ContractError("rank-16 LoRA initialization keys differ")
        with self.torch.no_grad():
            for name in expected:
                value = state[name]
                if tuple(value.shape) != tuple(named[name].shape):
                    raise ContractError("LoRA initialization shape differs")
                named[name].copy_(value.to(named[name]))

    def begin_rule_sft(
        self, *, context: Mapping[str, Any], method: Any
    ) -> Mapping[str, Any]:
        if self.stage != "alignment":
            raise ContractError(
                "rule SFT must follow alignment in one backend instance"
            )
        for parameter in self.projector.parameters():
            parameter.requires_grad_(False)
        self.alignment_objective = None
        self.decoder = None
        self.teacher_projector = None
        self.teacher_interface = None
        self._inject_lora()
        self.base_model.eval()
        self.projector.eval()
        self.active_lora_dropout_modules = []
        for name, module in self.base_model.named_modules():
            if "lora_dropout" in name.lower() and isinstance(
                module, self.torch.nn.Dropout
            ):
                module.train()
                self.active_lora_dropout_modules.append(name)
        if not self.active_lora_dropout_modules:
            raise ContractError("registered LoRA dropout has no active module")
        self.interface = self._make_interface(self.projector)
        self.stage = "rule_sft"
        self.optimizer = self.scheduler = self.optimizer_contract = None
        self._reset_stream("rule_sft")
        trainable = trainable_names(self.base_model)
        if not trainable or any("lora_" not in name.lower() for name in trainable):
            raise ContractError("rule SFT trainable scope is not LoRA-only")
        if trainable_names(self.projector):
            raise ContractError("projector remained trainable during rule SFT")
        return {
            "trainable_scope": list(context["recipe_contract"]["rule_trainable_scope"]),
            "projector_frozen": True,
            "lora_rank": int(self.suite_config["training"]["lora_rank"]),
            "lora_initialization_identity": context["scientific_bindings"][
                "lora_initialization_identity"
            ],
            "paired_stochastic_stream_identity": context["scientific_bindings"][
                "paired_stochastic_stream_identity"
            ],
        }

    def rule_step(self, batch: Any) -> Mapping[str, Any]:
        if self.stage != "rule_sft":
            raise ContractError("rule step called outside rule-SFT stage")
        self._current_prompt = dict(batch.prompt)
        self._ensure_optimizer(batch.optimizer)
        self.optimizer.zero_grad(set_to_none=True)
        micro = max(1, int(self.runtime.get("rule_micro_batch_size", 1)))
        total = self.torch.zeros((), device=input_device(self.base_model))
        for offset in range(0, len(batch.items), micro):
            items = batch.items[offset : offset + micro]
            samples = [
                self._rule_sample(
                    item,
                    target_text=item.target_text,
                    spans=item.target_value_spans,
                )
                for item in items
            ]
            result = self.interface.forward(samples)
            per_sample = per_sample_weighted_span_losses(
                result,
                [tuple(item.target_value_spans) for item in items],
                batch.field_weights,
            )
            loss = weighted_sample_loss(
                per_sample, [item.loss_weight for item in items]
            )
            _finite_scalar(loss, label="rule semantic loss").backward()
            total = total + loss.detach().to(total)
        value = self._finish_step(batch.optimizer, total)
        return {
            "contract_identity": batch.contract_identity,
            "loss": value,
            "optimizer_step": True,
        }

    def _save_lora(self, root: Path) -> list[str]:
        directory = root / "lora"
        callback = self.components.get("save_lora")
        if callback is not None:
            callback(self.base_model, directory)
        else:
            self.base_model.save_pretrained(directory, safe_serialization=True)
        files = sorted(
            path.relative_to(root).as_posix()
            for path in directory.rglob("*")
            if path.is_file()
        )
        if not files:
            raise ContractError("LoRA export produced no files")
        return files

    def _final_metadata(self) -> dict[str, Any]:
        recipe = self.method.recipe_id
        metadata: dict[str, Any] = {
            "backend": "transformers_peft_reference_v1",
            "weight_file_roles": dict(self.final_component_roles),
            "method_component_initialization": dict(
                self.method_component_initialization
            ),
            "method_diagnostics": dict(self.method_diagnostics_summary),
            "active_lora_dropout_modules": list(self.active_lora_dropout_modules),
        }
        if recipe in {"j64.multitask_qformer", "j65.semantic_embedding"}:
            metadata["train_only_heads_exported"] = False
        if recipe == "j66.latent_reconstruction":
            metadata["reconstruction_decoder_exported_for_rule_sft_or_inference"] = (
                False
            )
        if recipe == "j67.global16_distilled_student":
            metadata[
                "teacher_connection_exported_or_active_during_rule_sft_or_inference"
            ] = False
        return metadata

    def save_checkpoint(
        self, *, context: Mapping[str, Any], method: Any
    ) -> Mapping[str, Any]:
        root = Path(context["output_dir"]) / "final_checkpoint"
        root.mkdir(parents=True, exist_ok=False)
        _save_state(self.projector, root / "projector.pt", self.torch)
        lora_files = self._save_lora(root)
        files = ["projector.pt", *lora_files]
        self.final_component_roles = {"projector.pt": ["projector"]}
        self.final_component_roles.update(
            {name: ["rank16_lora"] for name in lora_files}
        )
        return {
            "checkpoint_path": str(root),
            "weight_files": files,
            "method_metadata": self._final_metadata(),
        }

    # --------------------------------------------------------------- evaluate
    def load_checkpoint(self, *, context: Mapping[str, Any]) -> Mapping[str, Any]:
        self._ensure_base()
        root = Path(context["checkpoint_path"])
        if checkpoint_artifact_identity(root) != context["checkpoint_identity"]:
            raise ContractError("live final checkpoint identity differs")
        self.context = dict(context)
        self.projector = self._build_projector()
        _strict_load(self.projector, _load_state(root / "projector.pt", self.torch))
        for parameter in self.projector.parameters():
            parameter.requires_grad_(False)
        callback = self.components.get("load_lora")
        if callback is not None:
            self.base_model = callback(self.base_model, root / "lora", False)
        else:
            self.base_model = load_lora(self.base_model, root / "lora", trainable=False)
        for parameter in self.base_model.parameters():
            parameter.requires_grad_(False)
        self.base_model.eval()
        self.projector.eval()
        self.interface = self._make_interface(self.projector)
        self.stage = "evaluation"
        return {"checkpoint_identity": context["checkpoint_identity"]}

    def candidate_token_log_likelihoods(
        self, *, examples: Sequence[Any], context: Mapping[str, Any]
    ) -> Sequence[Mapping[str, Any]]:
        if self.stage != "evaluation" or context["rule_fields"] != RULE_FIELDS:
            raise ContractError("candidate evaluation contract differs")
        self._current_prompt = dict(context["prompt"])
        candidates = tuple(context["candidates"])
        if len(candidates) != len(RULE_ORDER):
            raise ContractError("candidate set is not the registered four rules")
        rows: list[dict[str, Any]] = []
        with self.torch.inference_mode():
            for example in examples:
                pseudo = type(
                    "RuleItem",
                    (),
                    {"record_key": example.record_key, "public_input": example},
                )
                samples = [
                    self._rule_sample(
                        pseudo,
                        target_text=text,
                        spans=value_character_spans(text, tuple(RULE_VALUE_WEIGHTS)),
                    )
                    for text in candidates
                ]
                result = self.interface.forward(samples)
                by_rule = {
                    rule_id: candidate_field_token_log_likelihoods(
                        result,
                        sample_index=index,
                        field_names=tuple(RULE_VALUE_WEIGHTS),
                    )
                    for index, rule_id in enumerate(RULE_ORDER)
                }
                rows.append(
                    {
                        "record_key": example.record_key,
                        "candidate_token_log_likelihoods": by_rule,
                    }
                )
        return rows


def build_backend(
    *, runtime: Mapping[str, Any], suite_config: Mapping[str, Any], method: Any
) -> ReferenceTensorBackend:
    """Runtime factory used as ``backend_factory`` in server JSON."""

    return ReferenceTensorBackend(
        runtime=runtime,
        suite_config=suite_config,
        method=method,
    )
