"""Model setup helpers: adapter schemas, Hugging Face inspection, validation, templates, YAML.

Everything here is read-only towards Colab: nothing boots a GPU or spends compute units.
"""

from __future__ import annotations

from typing import Any

import yaml
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from app.adapter_schemas import adapter_catalog
from app.hf_inspect import inspect_repo, validate_config
from app.hf_tasks import category_catalog
from app.model_registry import RegistryValidationError
from app.schemas import ModelCreateRequest
from app.templates_store import TemplateError

router = APIRouter(prefix="/api", tags=["model-setup"])

# Fields that describe runtime state, not configuration; dropped on export/template save.
_STATE_FIELDS = {"drive_cached", "factory_defaults", "has_user_defaults"}


def _clean(model: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in model.items() if k not in _STATE_FIELDS}


class InspectRequest(BaseModel):
    repo_id: str
    revision: str = "main"


class ValidateRequest(BaseModel):
    config: dict[str, Any]
    editing_id: str | None = None
    check_remote: bool = True


class TemplateSaveRequest(BaseModel):
    id: str
    name: str
    description: str = ""
    model: dict[str, Any]


class ImportRequest(BaseModel):
    yaml: str = Field(..., description="A model config, or a template file (with a `model:` key).")
    id: str | None = Field(default=None, description="Override the model id on import.")


@router.get("/adapters")
async def list_adapters() -> dict[str, Any]:
    return adapter_catalog()


@router.get("/categories")
async def list_categories() -> dict[str, Any]:
    """Hugging Face model categories, grouped by domain, with the ones Lumen Bench can run."""
    return category_catalog()


@router.post("/hf/inspect")
async def hf_inspect(req: InspectRequest, request: Request) -> dict[str, Any]:
    if "/" not in req.repo_id.strip().removeprefix("https://huggingface.co/").strip("/"):
        raise HTTPException(status_code=422, detail="Use the Hugging Face repo id, e.g. org/model-name.")
    return await inspect_repo(request.app.state.hf_client, req.repo_id, req.revision)


@router.post("/models/validate")
async def validate_model(req: ValidateRequest, request: Request) -> dict[str, Any]:
    client = request.app.state.hf_client if req.check_remote else None
    return await validate_config(req.config, request.app.state.registry, client, editing_id=req.editing_id)


@router.get("/models/{model_id}/export", response_class=PlainTextResponse)
async def export_model(model_id: str, request: Request) -> str:
    model = request.app.state.registry.get_model(model_id)
    if model is None:
        raise HTTPException(status_code=404, detail=f"Unknown model '{model_id}'.")
    return yaml.safe_dump(_clean(model.model_dump(mode="json")), sort_keys=False, allow_unicode=True)


@router.post("/models/import")
async def import_model(req: ImportRequest, request: Request) -> dict[str, Any]:
    try:
        data = yaml.safe_load(req.yaml)
    except yaml.YAMLError as exc:
        raise HTTPException(status_code=422, detail=f"Invalid YAML: {exc}") from exc
    if isinstance(data, dict) and isinstance(data.get("model"), dict):
        data = data["model"]  # a template file
    if not isinstance(data, dict):
        raise HTTPException(status_code=422, detail="Expected a model config mapping.")
    data = _clean(data)
    if req.id:
        data["id"] = req.id
    try:
        created = request.app.state.registry.add_model(ModelCreateRequest.model_validate(data))
    except RegistryValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ValueError as exc:  # pydantic ValidationError
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return created.model_dump(mode="json")


@router.get("/templates")
async def list_templates(request: Request) -> list[dict[str, Any]]:
    return request.app.state.template_store.list()


@router.post("/templates")
async def save_template(req: TemplateSaveRequest, request: Request) -> dict[str, Any]:
    try:
        ModelCreateRequest.model_validate(_clean(req.model))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Template model is not a valid config: {exc}") from exc
    try:
        return request.app.state.template_store.save(req.id, req.name, req.description, _clean(req.model))
    except TemplateError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.delete("/templates/{template_id}")
async def delete_template(template_id: str, request: Request) -> dict[str, bool]:
    try:
        deleted = request.app.state.template_store.delete(template_id)
    except TemplateError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail="Template not found.")
    return {"deleted": True}
