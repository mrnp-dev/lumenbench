"""Lumen Bench MCP server: lets an AI agent (Claude Code, Codex, Antigravity, ...) set up models.

It is a thin stdio client of the *running* gateway's HTTP API, so it shares the web UI's validation,
GPU policy (A100/H100 stay blocked) and registry. Run it with::

    uv --directory <repo>/backend run python -m app.mcp_server

Environment: LUMENBENCH_URL (default http://127.0.0.1:8100).

Configuration tools (inspect, validate, add, edit, templates) never touch Colab. Tools that boot or
stop a GPU spend compute units, so they only work after the user turns on
"Allow AI agents (MCP) to start and stop GPUs" in Lumen Bench Settings.
"""

from __future__ import annotations

import copy
import os
from typing import Any

import httpx
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

DEFAULT_URL = "http://127.0.0.1:8100"

INSTRUCTIONS = """\
You configure models for Lumen Bench, a local app that runs models on Google Colab GPUs.

Adding a model:
1. inspect_hf_repo(repo_id) suggests a config for a Hugging Face repo, or list_templates() /
   get_adapter_schema(adapter) show what each model type needs.
2. validate_model(config) checks repos, files, GPU policy and download size. Nothing is downloaded.
3. add_model(config, dry_run=false) saves it. add_model defaults to a dry run so you can show the
   user the final config first. Ask before saving unless the user already told you to.
Every model has a `task` (its Hugging Face category, e.g. text-generation, image-to-video) and free-form
`tags`. inspect_hf_repo reports a repo's category and suggests both; list_categories shows which categories
Lumen Bench can run. If a repo's category has no runner yet, say so rather than forcing it into another type.
Only L4, G4 and T4 GPUs are allowed (A100/H100 are blocked). Model files are downloaded later, on the
Colab VM, the first time the model loads. Starting or stopping a GPU costs compute units and works
only if the user enabled it in Lumen Bench Settings; ask them first either way.
"""


class GatewayUnavailable(ToolError):
    pass


class Gateway:
    """Async JSON client for the Lumen Bench gateway."""

    def __init__(self, base_url: str | None = None, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.base_url = (base_url or os.environ.get("LUMENBENCH_URL") or DEFAULT_URL).rstrip("/")
        self._transport = transport

    async def call(self, method: str, path: str, *, json: Any = None, params: dict[str, Any] | None = None) -> Any:
        try:
            async with httpx.AsyncClient(base_url=self.base_url, transport=self._transport, timeout=60.0) as c:
                r = await c.request(method, path, json=json, params=params)
        except httpx.HTTPError as exc:
            raise GatewayUnavailable(
                f"Can't reach Lumen Bench at {self.base_url} ({type(exc).__name__}). "
                "Ask the user to start it with `lumenbench start` (or set LUMENBENCH_URL)."
            ) from exc
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail", r.text)
            except ValueError:
                detail = r.text
            if isinstance(detail, list):
                detail = "; ".join(str(d.get("msg", d)) if isinstance(d, dict) else str(d) for d in detail)
            raise ToolError(f"Lumen Bench returned HTTP {r.status_code}: {detail}")
        if not r.content:
            return None
        return r.json() if "json" in r.headers.get("content-type", "") else r.text


def _deep_merge(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


READ = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
WRITE = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False)
DESTRUCTIVE = ToolAnnotations(readOnlyHint=False, destructiveHint=True, openWorldHint=False)
GPU = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=True)


def build_server(gateway: Gateway | None = None) -> MCPServer:
    gw = gateway or Gateway()
    mcp = MCPServer("lumenbench", instructions=INSTRUCTIONS)

    async def require_gpu_opt_in() -> None:
        settings = await gw.call("GET", "/api/settings")
        if not settings.get("agent_gpu_control"):
            raise ToolError(
                "GPU control by AI agents is turned off. Starting or stopping a Colab GPU spends compute "
                "units, so the user must enable Settings → 'Allow AI agents (MCP) to start and stop GPUs' "
                "in Lumen Bench first. Ask them to do that, or to start the GPU from the web UI."
            )

    # ── Read-only: discover ────────────────────────────────────────────────────

    @mcp.tool(annotations=READ)
    async def list_adapters() -> dict[str, Any]:
        """List the model types Lumen Bench can run (adapter ids, modalities, one-line descriptions)."""
        cat = await gw.call("GET", "/api/adapters")
        return {
            "adapters": {
                k: {"label": v["label"], "description": v["description"], "modalities": v["modalities"]}
                for k, v in cat["adapters"].items()
            },
            "next": "Call get_adapter_schema(adapter) for the fields a model type accepts.",
        }

    @mcp.tool(annotations=READ)
    async def list_categories() -> dict[str, Any]:
        """Hugging Face model categories (pipeline tags) by domain, and which ones Lumen Bench can run today.

        Every model has one `task` (its Hugging Face category) plus free-form `tags`. Only categories with a
        `runner` can run; inspect_hf_repo tells you the category of any repo."""
        cat = await gw.call("GET", "/api/categories")
        domains = {d["id"]: d["label"] for d in cat["domains"]}
        return {
            "runnable": [t for t in cat["tasks"] if t["runner"]],
            "not_runnable_yet": {
                domains[d["id"]]: [t["id"] for t in cat["tasks"] if t["domain"] == d["id"] and not t["runner"]]
                for d in cat["domains"]
            },
            "note": "A model's `task` must be a Hugging Face category id; put anything else in `tags`.",
        }

    @mcp.tool(annotations=READ)
    async def get_adapter_schema(adapter: str) -> dict[str, Any]:
        """Every field a model type reads: common fields, source, LoRA and component entries, runtime args, default params."""
        cat = await gw.call("GET", "/api/adapters")
        spec = cat["adapters"].get(adapter)
        if spec is None:
            raise ToolError(f"Unknown adapter '{adapter}'. Known: {', '.join(cat['adapters'])}.")
        return {
            "adapter": spec,
            "common_fields": cat["common_fields"],
            "lora_fields": cat["lora_fields"] if spec["supports_loras"] else [],
            "component_fields": cat["component_fields"] if spec["supports_components"] else [],
        }

    @mcp.tool(annotations=READ)
    async def list_models() -> list[dict[str, Any]]:
        """The models currently configured (id, name, type, GPU, download state)."""
        res = await gw.call("GET", "/api/models")
        return [
            {k: m.get(k) for k in ("id", "name", "adapter", "modality", "task", "tags", "gpu", "quantization", "drive_cached")}
            for m in res["models"]
        ] + ([] if res["models"] else [{"note": "No models yet. Use list_templates or inspect_hf_repo to start."}])

    @mcp.tool(annotations=READ)
    async def get_model(model_id: str) -> dict[str, Any]:
        """The full saved config of one model (as add_model/update_model accept it)."""
        res = await gw.call("GET", "/api/models")
        for m in res["models"]:
            if m["id"] == model_id:
                return {k: v for k, v in m.items() if k not in ("drive_cached", "factory_defaults", "has_user_defaults")}
        raise ToolError(f"No model with id '{model_id}'. Known: {', '.join(x['id'] for x in res['models']) or 'none'}.")

    @mcp.tool(annotations=READ)
    async def list_templates() -> list[dict[str, Any]]:
        """Ready-made model configs (built-in and the user's own). Use add_from_template to add one."""
        return [
            {"id": t["id"], "name": t["name"], "description": t["description"], "builtin": t["builtin"],
             "adapter": t["model"].get("adapter"), "modality": t["model"].get("modality"),
             "task": t["model"].get("task"), "tags": t["model"].get("tags", [])}
            for t in await gw.call("GET", "/api/templates")
        ]

    @mcp.tool(annotations=READ)
    async def inspect_hf_repo(repo_id: str) -> dict[str, Any]:
        """Read a Hugging Face repo's file list (no download) and suggest a model config, e.g. 'org/Model-GGUF'."""
        return await gw.call("POST", "/api/hf/inspect", json={"repo_id": repo_id})

    @mcp.tool(annotations=READ)
    async def validate_model(config: dict[str, Any], editing_id: str | None = None) -> dict[str, Any]:
        """Check a model config without saving it: schema, GPU policy, repos/files/globs on Hugging Face, download size."""
        return await gw.call("POST", "/api/models/validate", json={"config": config, "editing_id": editing_id})

    @mcp.tool(annotations=READ)
    async def get_runtime_status() -> dict[str, Any]:
        """Is a Colab GPU running, with which model, and the compute-unit balance."""
        st = await gw.call("GET", "/api/runtime/status")
        sessions = {
            k: {f: v.get(f) for f in ("state", "gpu", "active_model_id", "session_name", "stage_message", "last_error")}
            for k, v in (st.get("sessions") or {}).items()
        }
        return {"state": st.get("state"), "active_vm_count": st.get("active_vm_count"), "sessions": sessions, "usage": st.get("usage")}

    # ── Configuration changes (no GPU, no compute units) ─────────────────────

    async def _checked(config: dict[str, Any], editing_id: str | None) -> dict[str, Any]:
        return await gw.call("POST", "/api/models/validate", json={"config": config, "editing_id": editing_id})

    @mcp.tool(annotations=WRITE)
    async def add_model(config: dict[str, Any], dry_run: bool = True) -> dict[str, Any]:
        """Add a model to the registry. Validates first. dry_run (default) only validates; pass dry_run=false to save."""
        check = await _checked(config, None)
        if not check["ok"]:
            return {"saved": False, "validation": check}
        if dry_run:
            return {"saved": False, "dry_run": True, "validation": check, "config": config,
                    "next": "Show this to the user, then call add_model again with dry_run=false to save."}
        created = await gw.call("POST", "/api/models", json=config)
        return {"saved": True, "model": created, "validation": check,
                "note": "Files download when the model first loads. Boot a GPU from the web UI to try it."}

    @mcp.tool(annotations=WRITE)
    async def update_model(model_id: str, config: dict[str, Any], dry_run: bool = True) -> dict[str, Any]:
        """Replace a model's config (full config, same id). Validates first; dry_run (default) only validates."""
        full = {**config, "id": model_id}
        check = await _checked(full, model_id)
        if not check["ok"]:
            return {"saved": False, "validation": check}
        if dry_run:
            return {"saved": False, "dry_run": True, "validation": check, "config": full,
                    "next": "Call update_model again with dry_run=false to save."}
        return {"saved": True, "model": await gw.call("PUT", f"/api/models/{model_id}", json=full), "validation": check}

    @mcp.tool(annotations=DESTRUCTIVE)
    async def delete_model(model_id: str, confirm: bool = False) -> dict[str, Any]:
        """Remove a model from the registry (downloaded files stay in Drive). Requires confirm=true."""
        if not confirm:
            return {"deleted": False, "note": f"Not deleted. Ask the user, then call again with confirm=true to delete '{model_id}'."}
        await gw.call("DELETE", f"/api/models/{model_id}")
        return {"deleted": True, "model_id": model_id}

    @mcp.tool(annotations=WRITE)
    async def set_model_defaults(model_id: str, params: dict[str, Any]) -> dict[str, Any]:
        """Save default generation parameters for a model (steps, guidance, temperature, ...). Use get_adapter_schema for keys."""
        m = await gw.call("PUT", f"/api/models/{model_id}/defaults", json={"params": params})
        return {"model_id": model_id, "defaults": m["defaults"]}

    @mcp.tool(annotations=WRITE)
    async def add_from_template(
        template_id: str,
        model_id: str | None = None,
        overrides: dict[str, Any] | None = None,
        dry_run: bool = True,
    ) -> dict[str, Any]:
        """Add a model from a template. `overrides` is deep-merged into the template's config (lists are replaced),
        e.g. {"source": {"loras": [...]}} to add LoRAs. dry_run (default) only validates."""
        tpl = next((t for t in await gw.call("GET", "/api/templates") if t["id"] == template_id), None)
        if tpl is None:
            raise ToolError(f"No template '{template_id}'. Call list_templates to see the options.")
        config = _deep_merge(tpl["model"], overrides or {})
        if model_id:
            config["id"] = model_id
        return await add_model(config, dry_run=dry_run)

    # ── GPU control: only after the user opted in ──────────────────────────────

    @mcp.tool(annotations=GPU)
    async def start_gpu(model_id: str) -> dict[str, Any]:
        """Boot a Colab GPU and load a model. SPENDS COMPUTE UNITS. Works only if the user enabled GPU control for agents."""
        await require_gpu_opt_in()
        res = await gw.call("POST", "/api/runtime/start", json={"model_id": model_id})
        return {"started": True, "details": res, "note": "Boot takes a few minutes; poll get_runtime_status."}

    @mcp.tool(annotations=GPU)
    async def stop_gpu() -> dict[str, Any]:
        """Stop all Lumen Bench Colab GPUs (stops compute-unit spending). Works only if the user enabled GPU control for agents."""
        await require_gpu_opt_in()
        st = await gw.call("POST", "/api/runtime/stop", json={"all": True})
        return {"stopped": True, "state": st.get("state")}

    return mcp


def main() -> None:
    build_server().run("stdio")


if __name__ == "__main__":
    main()
