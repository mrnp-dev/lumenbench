"""Per-request LoRA weights and scheduler modes declared in the model registry.

Registry LoRAs may set `scale_param` (request param for the weight, e.g. "lora_scale") or
`toggle_param` (boolean param switching between `scale` and 0, e.g. a Lightning accelerator).
"""

from __future__ import annotations

from typing import Any


def truthy(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def adapter_weights(
    lora_cfgs: list[tuple[str, dict[str, Any]]],
    params: dict[str, Any],
    lora_scale: float,
) -> tuple[list[str], list[float]] | None:
    """Per-adapter weights, or None when no LoRA declares controls (legacy global scale)."""
    if not any(c.get("scale_param") or c.get("toggle_param") for _, c in lora_cfgs):
        return None
    names: list[str] = []
    weights: list[float] = []
    for name, cfg in lora_cfgs:
        base = float(cfg.get("scale", 1.0))
        if cfg.get("toggle_param"):
            weight = base if truthy(params.get(cfg["toggle_param"])) else 0.0
        elif cfg.get("scale_param"):
            raw = params.get(cfg["scale_param"])
            if raw is not None:
                weight = float(raw)
            else:
                weight = lora_scale if cfg["scale_param"] == "lora_scale" else base
        else:
            weight = base
        names.append(name)
        weights.append(weight)
    return names, weights


def active_modes(mode_overrides: dict[str, dict[str, Any]], params: dict[str, Any]) -> tuple[str, ...]:
    return tuple(sorted(k for k in mode_overrides if truthy(params.get(k))))
