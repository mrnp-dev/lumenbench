"""Application settings endpoints (`/api/settings`)."""

from __future__ import annotations

from fastapi import APIRouter, Request

from app.schemas import SettingsOut, SettingsPatch


router = APIRouter(prefix="/api/settings", tags=["settings"])


async def _build_settings_out(request: Request) -> SettingsOut:
    db = request.app.state.db
    registry = request.app.state.registry
    settings = request.app.state.settings
    stored = await db.get_all_settings()
    models = registry.list_models()
    fallback_default = models[0].id if models else None
    return SettingsOut(
        idle_timeout_minutes=int(
            stored.get("idle_timeout_minutes", registry.policy.default_idle_timeout_minutes)
        ),
        cu_alert_threshold=stored.get("cu_alert_threshold"),
        prefer_drive_cache=bool(stored.get("prefer_drive_cache", True)),
        default_model_id=stored.get("default_model_id", fallback_default),
        max_concurrent_vms=int(stored.get("max_concurrent_vms", 3)),
        vm_mode=stored.get("vm_mode", "shared_vm"),
        allow_gpu_fallback=bool(stored.get("allow_gpu_fallback", True)),
        agent_gpu_control=bool(stored.get("agent_gpu_control", False)),
        hf_token_configured=bool(settings.hf_token),
    )


@router.get("", response_model=SettingsOut)
async def get_settings(request: Request) -> SettingsOut:
    return await _build_settings_out(request)


@router.patch("", response_model=SettingsOut)
async def patch_settings(patch: SettingsPatch, request: Request) -> SettingsOut:
    db = request.app.state.db
    orchestrator = request.app.state.orchestrator
    data = patch.model_dump(exclude_unset=True)
    for k, v in data.items():
        await db.set_setting(k, v)
    if "idle_timeout_minutes" in data and data["idle_timeout_minutes"] is not None:
        orchestrator.set_idle_timeout_minutes(int(data["idle_timeout_minutes"]))
    if "max_concurrent_vms" in data and data["max_concurrent_vms"] is not None:
        orchestrator.set_max_concurrent_vms(int(data["max_concurrent_vms"]))
    if "vm_mode" in data and data["vm_mode"] is not None:
        await orchestrator.set_vm_mode(data["vm_mode"])
    if "allow_gpu_fallback" in data and data["allow_gpu_fallback"] is not None:
        orchestrator.set_allow_gpu_fallback(bool(data["allow_gpu_fallback"]))
    if "cu_alert_threshold" in data:
        orchestrator.set_cu_alert_threshold(data["cu_alert_threshold"])
    return await _build_settings_out(request)
