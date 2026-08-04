"""Model-neutral inference backend contract.

The scientific core owns request identity, input ordering, and scoring.  A
server-specific plugin owns model loading and the concrete inference API.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any, Mapping

from .common import ContractError


BACKEND_IDENTITY_FIELDS = (
    "backend_id",
    "backend_sha256",
    "model_identity_sha256",
    "inference_interface_sha256",
    "generation_profile_sha256",
)


def load_backend(
    *,
    condition_role: str,
    condition_binding: Mapping[str, Any],
    generation_profile: Mapping[str, Any],
) -> Any:
    """Load one server plugin from ``module:function``.

    The factory must return an object exposing ``describe()`` and
    ``generate(request)``.  This deliberately avoids importing any model
    family or serving framework in the scientific package.
    """

    backend = condition_binding.get("backend")
    if not isinstance(backend, Mapping):
        raise ContractError("condition binding has no backend object")
    entrypoint = backend.get("entrypoint")
    if not isinstance(entrypoint, str) or entrypoint.count(":") != 1:
        raise ContractError("backend entrypoint must be module:function")
    module_name, function_name = entrypoint.split(":", 1)
    if not module_name or not function_name:
        raise ContractError("backend entrypoint must be module:function")
    try:
        module = import_module(module_name)
        factory = getattr(module, function_name)
    except (ImportError, AttributeError) as exc:
        raise ContractError(f"cannot load backend entrypoint {entrypoint}") from exc
    if not callable(factory):
        raise ContractError("backend entrypoint is not callable")
    instance = factory(
        condition_role=condition_role,
        condition_binding=dict(condition_binding),
        generation_profile=dict(generation_profile),
    )
    if not callable(getattr(instance, "describe", None)) or not callable(
        getattr(instance, "generate", None)
    ):
        raise ContractError("backend must expose describe() and generate(request)")
    return instance


def validate_backend_description(
    description: Any,
    *,
    condition_binding: Mapping[str, Any],
    generation_profile_sha256: str,
) -> dict[str, Any]:
    """Verify that the loaded backend reports the pre-bound identity."""

    if not isinstance(description, Mapping):
        raise ContractError("backend describe() must return an object")
    backend = condition_binding.get("backend")
    if not isinstance(backend, Mapping):
        raise ContractError("condition binding has no backend object")
    expected = {
        "backend_id": backend.get("id"),
        "backend_sha256": condition_binding.get("backend_sha256"),
        "model_identity_sha256": condition_binding.get("identity_sha256"),
        "inference_interface_sha256": condition_binding.get(
            "inference_interface_sha256"
        ),
        "generation_profile_sha256": generation_profile_sha256,
    }
    observed = {key: description.get(key) for key in BACKEND_IDENTITY_FIELDS}
    if observed != expected:
        raise ContractError("loaded backend identity differs from runtime binding")
    return observed
