"""MCP server tests: real MCP protocol (in-memory client) against the real gateway app, no network/Colab."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from mcp import Client

from app.config import Settings
from app.main import create_app
from app.mcp_server import Gateway, build_server

from test_model_setup import FakeHF  # noqa: E402  (shared fake Hugging Face)

REPO_ROOT = Path(__file__).resolve().parents[2]
GEMMA_FILES = {"gemma-3-4b-it-Q4_K_M.gguf": 2.49, "gemma-3-4b-it-Q8_0.gguf": 4.13, "mmproj-model-f16.gguf": 0.85}

EXPECTED_TOOLS = {
    "list_adapters", "get_adapter_schema", "list_models", "get_model", "list_templates", "inspect_hf_repo",
    "validate_model", "get_runtime_status", "add_model", "update_model", "delete_model", "set_model_defaults",
    "add_from_template", "start_gpu", "stop_gpu", "list_categories",
}


@asynccontextmanager
async def mcp_env(tmp_path: Path):
    """Gateway app + in-memory MCP client. A context manager (not a fixture) so anyio's cancel scopes
    open and close in the same task as the test."""
    reg = tmp_path / "registry.yaml"
    reg.write_text((REPO_ROOT / "models" / "registry.example.yaml").read_text())
    hf = FakeHF()
    hf.add("ggml-org/gemma-3-4b-it-GGUF", GEMMA_FILES)
    app = create_app(
        settings=Settings(registry_path_override=reg, data_dir_override=tmp_path / "data"),
        start_background=False,
        hf_client=hf,
    )
    async with app.router.lifespan_context(app):
        gateway = Gateway("http://gateway", transport=httpx.ASGITransport(app=app))
        async with Client(build_server(gateway)) as client:
            yield client, app, hf


def _data(result: Any) -> Any:
    assert not result.is_error, result.content[0].text
    if result.structured_content is not None:
        sc = result.structured_content
        return sc.get("result", sc) if isinstance(sc, dict) and set(sc) == {"result"} else sc
    return json.loads(result.content[0].text)


async def _call(client: Client, name: str, **args: Any) -> Any:
    return _data(await client.call_tool(name, args))


async def test_exposes_the_expected_tools_with_safety_annotations(tmp_path: Path) -> None:
    async with mcp_env(tmp_path) as env:
        await _exposes_the_expected_tools_with_safety_annotations(*env)


async def _exposes_the_expected_tools_with_safety_annotations(client: Client, app: Any, hf: FakeHF) -> None:
    tools = {t.name: t for t in (await client.list_tools()).tools}
    assert set(tools) == EXPECTED_TOOLS
    for name in ("list_models", "inspect_hf_repo", "validate_model", "get_runtime_status"):
        assert tools[name].annotations.read_only_hint is True
    assert tools["delete_model"].annotations.destructive_hint is True
    assert tools["start_gpu"].annotations.open_world_hint is True
    assert "A100" in client.instructions and "compute units" in client.instructions


async def test_agent_can_discover_inspect_and_add_a_model(tmp_path: Path) -> None:
    async with mcp_env(tmp_path) as env:
        await _agent_can_discover_inspect_and_add_a_model(*env)


async def _agent_can_discover_inspect_and_add_a_model(client: Client, app: Any, hf: FakeHF) -> None:
    adapters = await _call(client, "list_adapters")
    assert set(adapters["adapters"]) == {"qwen_image_edit", "wan_i2v", "llama_server", "transformers_pipeline"}
    cats = await _call(client, "list_categories")
    assert {t["id"] for t in cats["runnable"]} >= {"text-generation", "image-to-video"}
    assert "voice-activity-detection" in cats["not_runnable_yet"]["Audio"]
    assert "automatic-speech-recognition" in {t["id"] for t in cats["runnable"]}
    schema = await _call(client, "get_adapter_schema", adapter="llama_server")
    assert schema["lora_fields"] == [] and any(f["key"] == "entry_model_glob" for f in schema["adapter"]["source_fields"])
    assert (await client.call_tool("get_adapter_schema", {"adapter": "nope"})).is_error

    empty = await _call(client, "list_models")
    assert "No models yet" in json.dumps(empty)

    suggestion = (await _call(client, "inspect_hf_repo", repo_id="ggml-org/gemma-3-4b-it-GGUF"))["suggestion"]
    assert suggestion["adapter"] == "llama_server"

    dry = await _call(client, "add_model", config=suggestion)  # dry_run defaults to true
    assert dry["saved"] is False and dry["dry_run"] is True and dry["validation"]["ok"] is True
    assert "No models yet" in json.dumps(await _call(client, "list_models"))  # nothing was saved

    done = await _call(client, "add_model", config=suggestion, dry_run=False)
    assert done["saved"] is True and done["model"]["id"] == suggestion["id"]
    listed = await _call(client, "list_models")
    assert [m["id"] for m in listed] == [suggestion["id"]]
    assert listed[0]["task"] and "gguf" in listed[0]["tags"]  # category + tags travel through the agent flow
    assert (await _call(client, "get_model", model_id=suggestion["id"]))["source"]["repo_id"] == "ggml-org/gemma-3-4b-it-GGUF"
    assert (await client.call_tool("get_model", {"model_id": "nope"})).is_error


async def test_policy_and_validation_stop_bad_configs_before_saving(tmp_path: Path) -> None:
    async with mcp_env(tmp_path) as env:
        await _policy_and_validation_stop_bad_configs_before_saving(*env)


async def _policy_and_validation_stop_bad_configs_before_saving(client: Client, app: Any, hf: FakeHF) -> None:
    suggestion = (await _call(client, "inspect_hf_repo", repo_id="ggml-org/gemma-3-4b-it-GGUF"))["suggestion"]

    blocked = await _call(client, "add_model", config={**suggestion, "gpu": "A100"}, dry_run=False)
    assert blocked["saved"] is False and any("blocked" in e.lower() for e in blocked["validation"]["errors"])
    missing_repo = await _call(
        client, "add_model", config={**suggestion, "source": {**suggestion["source"], "repo_id": "org/nope"}}, dry_run=False
    )
    assert missing_repo["saved"] is False and any("not found" in e for e in missing_repo["validation"]["errors"])
    assert "No models yet" in json.dumps(await _call(client, "list_models"))

    v = await _call(client, "validate_model", config={**suggestion, "gpu": "H100"})
    assert v["ok"] is False


async def test_update_delete_and_defaults_flow(tmp_path: Path) -> None:
    async with mcp_env(tmp_path) as env:
        await _update_delete_and_defaults_flow(*env)


async def _update_delete_and_defaults_flow(client: Client, app: Any, hf: FakeHF) -> None:
    cfg = (await _call(client, "inspect_hf_repo", repo_id="ggml-org/gemma-3-4b-it-GGUF"))["suggestion"]
    await _call(client, "add_model", config=cfg, dry_run=False)
    mid = cfg["id"]

    renamed = {**cfg, "name": "Renamed"}
    assert (await _call(client, "update_model", model_id=mid, config=renamed))["saved"] is False  # dry run
    assert (await _call(client, "get_model", model_id=mid))["name"] != "Renamed"
    assert (await _call(client, "update_model", model_id=mid, config=renamed, dry_run=False))["model"]["name"] == "Renamed"

    defaults = await _call(client, "set_model_defaults", model_id=mid, params={"temperature": 0.2, "max_tokens": 1024})
    assert defaults["defaults"]["temperature"] == 0.2

    not_yet = await _call(client, "delete_model", model_id=mid)  # confirm defaults to false
    assert not_yet["deleted"] is False and "confirm" in not_yet["note"]
    assert any(m["id"] == mid for m in await _call(client, "list_models"))
    assert (await _call(client, "delete_model", model_id=mid, confirm=True))["deleted"] is True
    assert "No models yet" in json.dumps(await _call(client, "list_models"))


async def test_add_from_template_with_overrides(tmp_path: Path) -> None:
    async with mcp_env(tmp_path) as env:
        await _add_from_template_with_overrides(*env)


async def _add_from_template_with_overrides(client: Client, app: Any, hf: FakeHF) -> None:
    templates = {t["id"] for t in await _call(client, "list_templates")}
    assert {"gemma3-4b-vision-chat", "wan22-i2v-a14b", "qwen-image-edit-2511-4bit"} <= templates

    dry = await _call(client, "add_from_template", template_id="gemma3-4b-vision-chat", model_id="my-gemma",
                      overrides={"defaults": {"temperature": 0.1}, "gpu": "L4"})
    assert dry["saved"] is False and dry["config"]["id"] == "my-gemma"
    assert dry["config"]["defaults"]["temperature"] == 0.1 and dry["config"]["defaults"]["top_p"] == 0.9  # merged, not replaced
    assert dry["config"]["gpu"] == "L4"
    saved = await _call(client, "add_from_template", template_id="gemma3-4b-vision-chat", model_id="my-gemma", dry_run=False)
    assert saved["saved"] is True
    assert (await client.call_tool("add_from_template", {"template_id": "nope"})).is_error


async def test_gpu_tools_are_refused_until_the_user_opts_in(tmp_path: Path) -> None:
    async with mcp_env(tmp_path) as env:
        await _gpu_tools_are_refused_until_the_user_opts_in(*env)


async def _gpu_tools_are_refused_until_the_user_opts_in(client: Client, app: Any, hf: FakeHF) -> None:
    orch = app.state.orchestrator
    started: list[str] = []

    async def fake_start(model_id: str, **kw: Any) -> None:
        started.append(model_id)

    async def fake_stop(**kw: Any):
        return orch.snapshot()

    orch.start_in_background = fake_start  # never touch Colab in tests
    orch.stop_runtime = fake_stop
    cfg = (await _call(client, "inspect_hf_repo", repo_id="ggml-org/gemma-3-4b-it-GGUF"))["suggestion"]
    await _call(client, "add_model", config=cfg, dry_run=False)

    for tool, args in (("start_gpu", {"model_id": cfg["id"]}), ("stop_gpu", {})):
        res = await client.call_tool(tool, args)
        assert res.is_error and "Allow AI agents" in res.content[0].text
    assert started == []  # nothing was booted

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        r = await c.patch("/api/settings", json={"agent_gpu_control": True})
        assert r.json()["agent_gpu_control"] is True

    assert (await _call(client, "start_gpu", model_id=cfg["id"]))["started"] is True
    assert started == [cfg["id"]]
    assert (await _call(client, "stop_gpu"))["stopped"] is True
    status = await _call(client, "get_runtime_status")
    assert "sessions" in status

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        await c.patch("/api/settings", json={"agent_gpu_control": False})
    assert (await client.call_tool("start_gpu", {"model_id": cfg["id"]})).is_error  # opt-out is honoured immediately


async def test_unreachable_gateway_gives_an_actionable_error() -> None:
    async with Client(build_server(Gateway("http://127.0.0.1:9"))) as client:
        res = await client.call_tool("list_models", {})
    assert res.is_error and "lumenbench start" in res.content[0].text
