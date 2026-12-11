"""Model registry CRUD endpoints (`/api/models`)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request, status

from app.model_registry import RegistryValidationError
from app.schemas import (
    ModelConfig,
    ModelCreateRequest,
    ModelDefaultsRequest,
    ModelOut,
    ModelsListResponse,
    ModelUpdateRequest,
)


router = APIRouter(prefix="/api/models", tags=["models"])

# Saved in the settings table (not registry.yaml, whose comments a YAML rewrite would drop).
USER_DEFAULTS_KEY = "model_defaults"


async def _all_user_defaults(request: Request) -> dict[str, dict[str, Any]]:
    stored = (await request.app.state.db.get_all_settings()).get(USER_DEFAULTS_KEY)
    return stored if isinstance(stored, dict) else {}


def _to_out(request: Request, model: ModelConfig, user_defaults: dict[str, Any] | None) -> ModelOut:
    data = model.model_dump()
    factory = dict(data.get("defaults") or {})
    data["defaults"] = {**factory, **(user_defaults or {})}
    return ModelOut(
        **data,
        factory_defaults=factory,
        has_user_defaults=bool(user_defaults),
        drive_cached=request.app.state.orchestrator.is_model_drive_cached(model.id),
    )


def _clean_params(params: dict[str, Any]) -> dict[str, Any]:
    """Keep JSON scalars only (numbers, strings, booleans); drop nested or null values."""
    return {
        str(k): v
        for k, v in params.items()
        if isinstance(v, (str, int, float, bool)) and not isinstance(v, bytes)
    }


@router.get("", response_model=ModelsListResponse)
async def list_models(request: Request) -> ModelsListResponse:
    registry = request.app.state.registry
    orchestrator = request.app.state.orchestrator
    user_defaults = await _all_user_defaults(request)
    models_out = [_to_out(request, m, user_defaults.get(m.id)) for m in registry.list_models()]
    active_ids = orchestrator.active_model_ids()
    return ModelsListResponse(
        active_model_id=active_ids[0] if active_ids else None,
        active_model_ids=active_ids,
        policy=registry.policy,
        models=models_out,
    )


@router.post("", response_model=ModelOut, status_code=status.HTTP_201_CREATED)
async def create_model(req: ModelCreateRequest, request: Request) -> ModelOut:
    registry = request.app.state.registry
    try:
        model = registry.add_model(req)
    except RegistryValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _to_out(request, model, (await _all_user_defaults(request)).get(model.id))


@router.patch("/{model_id}", response_model=ModelOut)
async def update_model(
    model_id: str, patch: ModelUpdateRequest, request: Request
) -> ModelOut:
    registry = request.app.state.registry
    try:
        model = registry.update_model(model_id, patch)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RegistryValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _to_out(request, model, (await _all_user_defaults(request)).get(model.id))


@router.put("/{model_id}", response_model=ModelOut)
async def replace_model(model_id: str, req: ModelCreateRequest, request: Request) -> ModelOut:
    """Full edit of a model (form save). The id can't change; duplicate the model instead."""
    registry = request.app.state.registry
    if model_id in request.app.state.orchestrator.active_model_ids():
        raise HTTPException(status_code=409, detail="Stop or switch away from this model before editing it.")
    try:
        model = registry.replace_model(model_id, req)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RegistryValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _to_out(request, model, (await _all_user_defaults(request)).get(model.id))


@router.delete("/{model_id}")
async def delete_model(model_id: str, request: Request) -> dict[str, bool]:
    registry = request.app.state.registry
    orchestrator = request.app.state.orchestrator
    if model_id in orchestrator.active_model_ids():
        raise HTTPException(
            status_code=409,
            detail="Cannot delete a model currently active in a Colab VM. Stop its GPU first.",
        )
    try:
        registry.delete_model(model_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"deleted": True}


@router.put("/{model_id}/defaults", response_model=ModelOut)
async def set_model_defaults(model_id: str, req: ModelDefaultsRequest, request: Request) -> ModelOut:
    """Save the current parameters as this model's defaults (overrides the registry's)."""
    model = request.app.state.registry.get_model(model_id)
    if model is None:
        raise HTTPException(status_code=404, detail=f"Unknown model '{model_id}'.")
    cleaned = _clean_params(req.params)
    if not cleaned:
        raise HTTPException(status_code=422, detail="No parameters to save.")
    all_defaults = await _all_user_defaults(request)
    all_defaults[model_id] = cleaned
    await request.app.state.db.set_setting(USER_DEFAULTS_KEY, all_defaults)
    return _to_out(request, model, cleaned)


@router.delete("/{model_id}/defaults", response_model=ModelOut)
async def reset_model_defaults(model_id: str, request: Request) -> ModelOut:
    """Drop saved defaults so the model uses its registry (factory) defaults again."""
    model = request.app.state.registry.get_model(model_id)
    if model is None:
        raise HTTPException(status_code=404, detail=f"Unknown model '{model_id}'.")
    all_defaults = await _all_user_defaults(request)
    all_defaults.pop(model_id, None)
    await request.app.state.db.set_setting(USER_DEFAULTS_KEY, all_defaults)
    return _to_out(request, model, None)
