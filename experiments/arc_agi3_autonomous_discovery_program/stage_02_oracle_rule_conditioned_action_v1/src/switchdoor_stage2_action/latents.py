"""Environment-adaptable frozen V-JEPA latent/cache boundary.

The scientific contract fixes only the model-visible tensor shape and ordering.
CUDA placement, image preprocessing implementation, cache layout and batching
remain server-owned and are recorded by the runner.
"""

from __future__ import annotations

import importlib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .models import LATENT_SHAPE, ContractError

BatchLatentCallable = Callable[[tuple[Any, ...]], Any]


def _shape(value: Any) -> tuple[int, ...] | None:
    raw = getattr(value, "shape", None)
    if raw is None:
        return None
    try:
        return tuple(int(item) for item in raw)
    except (TypeError, ValueError) as exc:
        raise ContractError("latent provider returned an invalid shape object") from exc


def validate_latent_frame(value: Any) -> Any:
    """Validate one frozen frame while preserving the provider's array type."""

    shape = _shape(value)
    if shape is not None:
        if shape != LATENT_SHAPE:
            raise ContractError(f"JEPA frame shape {shape} != {LATENT_SHAPE}")
        # Torch and NumPy both expose isfinite through their own APIs, but do not
        # make either an authoring-machine dependency.  The projector repeats the
        # finite check after conversion on the execution server.
        try:
            import torch

            if isinstance(value, torch.Tensor) and not torch.isfinite(value).all():
                raise ContractError("JEPA frame contains non-finite values")
        except ImportError:  # pragma: no cover - local contract-only environment
            pass
        return value
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ContractError("JEPA frame must be an array or nested sequence")
    if len(value) != LATENT_SHAPE[0]:
        raise ContractError(f"JEPA frame must contain {LATENT_SHAPE[0]} patches")
    for patch in value:
        if not isinstance(patch, Sequence) or isinstance(patch, (str, bytes)):
            raise ContractError("JEPA patch must be a numeric sequence")
        if len(patch) != LATENT_SHAPE[1]:
            raise ContractError(f"JEPA patch width must be {LATENT_SHAPE[1]}")
        for scalar in patch:
            if isinstance(scalar, bool) or not isinstance(scalar, (int, float)):
                raise ContractError("JEPA latent contains a non-numeric scalar")
            if not math.isfinite(float(scalar)):
                raise ContractError("JEPA latent contains a non-finite scalar")
    return value


def validate_latent_batch(value: Any, *, expected_batch: int) -> Any:
    """Validate ``[B,49,768]`` output without changing provider ordering."""

    if expected_batch <= 0:
        raise ContractError("expected latent batch must be positive")
    shape = _shape(value)
    if shape is not None:
        expected = (expected_batch, *LATENT_SHAPE)
        if shape != expected:
            raise ContractError(f"latent batch shape {shape} != {expected}")
        try:
            import torch

            if isinstance(value, torch.Tensor) and not torch.isfinite(value).all():
                raise ContractError("latent batch contains non-finite values")
        except ImportError:  # pragma: no cover
            pass
        return value
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ContractError("latent provider must return an array or sequence")
    if len(value) != expected_batch:
        raise ContractError("latent provider changed batch length or order")
    for frame in value:
        validate_latent_frame(frame)
    return value


def _resolve_factory(reference: str) -> Callable[..., Any]:
    module_name, separator, attribute_name = str(reference).partition(":")
    if not separator or not module_name or not attribute_name:
        raise ContractError("latent adapter reference must be module:function")
    try:
        factory = getattr(importlib.import_module(module_name), attribute_name)
    except (ImportError, AttributeError) as exc:
        raise ContractError(f"cannot resolve latent adapter factory {reference!r}") from exc
    if not callable(factory):
        raise ContractError(f"latent adapter factory is not callable: {reference!r}")
    return factory


@dataclass
class RuntimeLatentAdapter:
    """Uniform wrapper over a server encoder or content-bound latent cache."""

    reference: str
    provider: BatchLatentCallable
    mode: str
    identity: Mapping[str, Any]

    def get_many(self, frame_references: Sequence[Any]) -> Any:
        references = tuple(frame_references)
        if not references:
            raise ContractError("cannot request an empty latent batch")
        try:
            value = self.provider(references)
        except Exception as exc:
            raise ContractError(
                f"runtime latent adapter {self.reference!r} failed in {self.mode} mode"
            ) from exc
        return validate_latent_batch(value, expected_batch=len(references))

    __call__ = get_many


def load_latent_cache_adapter(
    reference: str,
    *,
    factory_kwargs: Mapping[str, Any] | None = None,
) -> RuntimeLatentAdapter:
    """Load a server-owned ``module:function`` latent/cache adapter.

    The factory receives only ``factory_kwargs`` and may return either a callable
    or an object exposing ``get_many``, ``load_batch`` or ``encode_batch``.  The
    resulting callable must preserve input order and return ``[B,49,768]``.
    ``mode`` and ``identity`` are recorded when exposed by the provider; they are
    not used as architecture hard gates.
    """

    factory = _resolve_factory(reference)
    try:
        instance = factory(**dict(factory_kwargs or {}))
    except Exception as exc:
        raise ContractError(f"latent adapter factory {reference!r} failed") from exc
    provider: Any = instance if callable(instance) else None
    for method_name in ("get_many", "load_batch", "encode_batch"):
        candidate = getattr(instance, method_name, None)
        if callable(candidate):
            provider = candidate
            break
    if not callable(provider):
        raise ContractError(
            "latent adapter factory must return a callable or an object exposing "
            "get_many/load_batch/encode_batch"
        )
    raw_mode = getattr(instance, "mode", "runtime_adapter")
    mode = str(raw_mode)
    raw_identity = getattr(instance, "identity", {})
    if callable(raw_identity):
        raw_identity = raw_identity()
    if not isinstance(raw_identity, Mapping):
        raise ContractError("latent adapter identity must be a JSON-like mapping")
    return RuntimeLatentAdapter(
        reference=reference,
        provider=provider,
        mode=mode,
        identity=dict(raw_identity),
    )


# The same interface supports an online frozen encoder and a precomputed cache.
load_encoder_adapter = load_latent_cache_adapter


__all__ = [
    "BatchLatentCallable",
    "RuntimeLatentAdapter",
    "load_encoder_adapter",
    "load_latent_cache_adapter",
    "validate_latent_batch",
    "validate_latent_frame",
]
