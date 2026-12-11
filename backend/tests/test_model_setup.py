"""Model setup API: adapter schemas, HF inspection, validation, templates, edit, YAML (no network)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

from app.config import Settings
from app.hf_inspect import RepoInfo
from app.main import create_app

REPO_ROOT = Path(__file__).resolve().parents[2]
GB = 10**9


class FakeHF:
    def __init__(self) -> None:
        self.repos: dict[str, RepoInfo] = {}
        self.jsons: dict[tuple[str, str], dict[str, Any]] = {}

    def add(self, repo_id: str, files: dict[str, float], *, gated: bool = False, tags: list[str] | None = None) -> None:
        self.repos[repo_id] = RepoInfo(repo_id, True, gated=gated, files={p: int(s * GB) for p, s in files.items()}, tags=tags or [])

    async def repo(self, repo_id: str, revision: str = "main") -> RepoInfo:
        return self.repos.get(repo_id) or RepoInfo(repo_id, False, error="Repository not found (or private).")

    async def json_file(self, repo_id: str, path: str, revision: str = "main") -> dict[str, Any] | None:
        return self.jsons.get((repo_id, path))


@pytest.fixture
def setup_app(tmp_path: Path):
    reg = tmp_path / "registry.yaml"
    reg.write_text((REPO_ROOT / "models" / "registry.example.yaml").read_text())
    hf = FakeHF()
    app = create_app(
        settings=Settings(registry_path_override=reg, data_dir_override=tmp_path / "data"),
        start_background=False,
        hf_client=hf,
    )
    return app, hf


def _client(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")


async def test_adapter_catalog_describes_every_model_type(setup_app) -> None:
    app, _ = setup_app
    async with app.router.lifespan_context(app), _client(app) as c:
        cat = (await c.get("/api/adapters")).json()
    assert set(cat["adapters"]) == {"qwen_image_edit", "wan_i2v", "llama_server"}
    llama = cat["adapters"]["llama_server"]
    assert {"text_chat", "multimodal_chat"} == set(llama["modalities"])
    assert any(f["key"] == "entry_model_glob" and f.get("required") for f in llama["source_fields"])
    assert any(f["key"] == "ctx_size" for f in llama["runtime_fields"])
    assert any(f["key"] == "toggle_param" for f in cat["lora_fields"])


async def test_inspect_suggests_configs_for_each_repo_kind(setup_app) -> None:
    app, hf = setup_app
    hf.add("org/Chat-GGUF", {"Chat-Q4_K_M.gguf": 4.9, "Chat-Q8_0.gguf": 8.5, "mmproj-BF16.gguf": 0.9})
    hf.add("org/Big-GGUF", {"Q4_K_M/Big-Q4_K_M-00001-of-00002.gguf": 9, "Q4_K_M/Big-Q4_K_M-00002-of-00002.gguf": 9})
    hf.add("org/Edit-4bit", {"model_index.json": 0, "transformer/config.json": 0, "transformer/a.safetensors": 11.5})
    hf.jsons[("org/Edit-4bit", "model_index.json")] = {"_class_name": "QwenImageEditPlusPipeline"}
    hf.jsons[("org/Edit-4bit", "transformer/config.json")] = {"quantization_config": {"load_in_4bit": True, "llm_int8_skip_modules": None}}
    hf.add("org/Wan-Diffusers", {"model_index.json": 0, "text_encoder/m.safetensors": 11.4, "transformer/x.safetensors": 57})
    hf.jsons[("org/Wan-Diffusers", "model_index.json")] = {"_class_name": "WanImageToVideoPipeline"}
    hf.add("org/style-lora", {"style.safetensors": 0.3}, tags=["lora"])
    async with app.router.lifespan_context(app), _client(app) as c:
        chat = (await c.post("/api/hf/inspect", json={"repo_id": "org/Chat-GGUF"})).json()
        big = (await c.post("/api/hf/inspect", json={"repo_id": "https://huggingface.co/org/Big-GGUF"})).json()
        edit = (await c.post("/api/hf/inspect", json={"repo_id": "org/Edit-4bit"})).json()
        wan = (await c.post("/api/hf/inspect", json={"repo_id": "org/Wan-Diffusers"})).json()
        lora = (await c.post("/api/hf/inspect", json={"repo_id": "org/style-lora"})).json()
        missing = (await c.post("/api/hf/inspect", json={"repo_id": "org/nope"})).json()
        assert (await c.post("/api/hf/inspect", json={"repo_id": "justaname"})).status_code == 422

    s = chat["suggestion"]
    assert s["adapter"] == "llama_server" and s["modality"] == "multimodal_chat" and s["quantization"] == "Q4_K_M"
    assert s["source"]["entry_model_glob"] == "*Q4_K_M*.gguf" and s["source"]["mmproj_glob"] == "*mmproj*.gguf"
    assert s["estimated_disk_gb"] == pytest.approx(5.8, abs=0.01)
    assert big["suggestion"]["source"]["entry_model_glob"] == "*Q4_K_M*-00001-of-*.gguf"
    assert big["suggestion"]["modality"] == "text_chat"
    assert edit["suggestion"]["adapter"] == "qwen_image_edit" and any("noisy" in n for n in edit["notes"])
    assert wan["suggestion"]["adapter"] == "wan_i2v" and "vae/*" in wan["suggestion"]["source"]["allow_patterns"]
    assert wan["suggestion"]["estimated_disk_gb"] == pytest.approx(11.4, abs=0.01)  # skips the 57 GB experts
    assert lora["kind"] == "lora" and lora["lora_files"] == ["style.safetensors"]
    assert missing["kind"] == "missing"


async def test_validate_reports_errors_warnings_and_download_size(setup_app) -> None:
    app, hf = setup_app
    hf.add("org/Chat-GGUF", {"Chat-Q4_K_M.gguf": 4.9, "mmproj-BF16.gguf": 0.9})
    hf.add("org/gated-GGUF", {"G-Q4_K_M.gguf": 2.0}, gated=True)
    good = {
        "id": "chat", "name": "Chat", "adapter": "llama_server", "modality": "multimodal_chat", "gpu": "L4",
        "estimated_disk_gb": 5.8,
        "source": {"repo_id": "org/Chat-GGUF", "allow_patterns": ["*Q4_K_M*.gguf", "mmproj-BF16.gguf"],
                   "entry_model_glob": "*Q4_K_M*.gguf", "mmproj_glob": "*mmproj*.gguf"},
    }
    async with app.router.lifespan_context(app), _client(app) as c:
        async def v(cfg, **kw):
            return (await c.post("/api/models/validate", json={"config": cfg, **kw})).json()

        ok = await v(good)
        assert ok["ok"] and ok["errors"] == [] and ok["download_gb"] == pytest.approx(5.8, abs=0.01)

        bad_pattern = await v({**good, "source": {**good["source"], "allow_patterns": ["*Q5_K_M*.gguf"]}})
        assert not bad_pattern["ok"] and any("matches no file" in e for e in bad_pattern["errors"])
        a100 = await v({**good, "gpu": "A100"})
        assert any("blocked" in e.lower() for e in a100["errors"])
        wrong_mod = await v({**good, "modality": "image_edit"})
        assert any("supports" in e for e in wrong_mod["errors"])
        no_entry = await v({**good, "source": {"repo_id": "org/Chat-GGUF"}})
        assert any("entry_model_glob" in e for e in no_entry["errors"])
        missing = await v({**good, "source": {**good["source"], "repo_id": "org/nope"}})
        assert any("not found" in e for e in missing["errors"])
        gated = await v({**good, "source": {"repo_id": "org/gated-GGUF", "entry_model_glob": "*.gguf"}, "estimated_disk_gb": 2})
        assert gated["ok"] and any("gated" in w for w in gated["warnings"])
        vram = await v({**good, "gpu": "T4", "estimated_vram_gb": 20})
        assert any("exceeds" in w for w in vram["warnings"])
        offline = await v({**good, "source": {**good["source"], "repo_id": "org/nope"}}, check_remote=False)
        assert offline["ok"]  # no network checks requested
        malformed = await v({"id": "Bad Id!", "name": "x"})
        assert not malformed["ok"] and malformed["errors"]

        assert (await c.post("/api/models", json=good)).status_code == 201
        dup = await v(good)
        assert any("already exists" in e for e in dup["errors"])
        assert (await v(good, editing_id="chat"))["ok"]


async def test_builtin_templates_are_valid_and_user_templates_round_trip(setup_app) -> None:
    app, _ = setup_app
    async with app.router.lifespan_context(app), _client(app) as c:
        templates = (await c.get("/api/templates")).json()
        builtin = {t["id"]: t for t in templates if t["builtin"]}
        assert set(builtin) == {"qwen-image-edit-2511-4bit", "wan22-i2v-a14b", "gemma3-4b-vision-chat"}
        for t in builtin.values():
            res = (await c.post("/api/models/validate", json={"config": t["model"], "check_remote": False})).json()
            assert res["ok"], (t["id"], res["errors"])
            text = yaml.safe_dump(t["model"]).lower()
            assert "nsfw" not in text and "uncensor" not in text

        mine = {**builtin["gemma3-4b-vision-chat"]["model"], "id": "my-chat", "drive_cached": True}
        saved = await c.post("/api/templates", json={"id": "my-chat-template", "name": "My chat", "model": mine})
        assert saved.status_code == 200 and "drive_cached" not in saved.json()["model"]
        listed = {t["id"]: t for t in (await c.get("/api/templates")).json()}
        assert listed["my-chat-template"]["builtin"] is False
        assert (await c.post("/api/templates", json={"id": "wan22-i2v-a14b", "name": "x", "model": mine})).status_code == 422
        assert (await c.post("/api/templates", json={"id": "Bad Id", "name": "x", "model": mine})).status_code == 422
        assert (await c.delete("/api/templates/wan22-i2v-a14b")).status_code == 422
        assert (await c.delete("/api/templates/my-chat-template")).status_code == 200
        assert (await c.delete("/api/templates/my-chat-template")).status_code == 404


async def test_full_edit_and_yaml_export_import(setup_app) -> None:
    app, _ = setup_app
    async with app.router.lifespan_context(app), _client(app) as c:
        tpl = next(t for t in (await c.get("/api/templates")).json() if t["id"] == "gemma3-4b-vision-chat")
        model = tpl["model"]
        assert (await c.post("/api/models", json=model)).status_code == 201

        edited = {**model, "name": "Renamed", "modality": "text_chat",
                  "capabilities": {"supports_streaming": True, "supports_system_prompt": True}}
        r = await c.put(f"/api/models/{model['id']}", json=edited)
        assert r.status_code == 200 and r.json()["name"] == "Renamed" and r.json()["modality"] == "text_chat"
        assert (await c.put(f"/api/models/{model['id']}", json={**edited, "id": "other"})).status_code == 422
        assert (await c.put("/api/models/nope", json={**edited, "id": "nope"})).status_code == 404

        exported = (await c.get(f"/api/models/{model['id']}/export")).text
        assert "drive_cached" not in exported and "Renamed" in exported
        imported = await c.post("/api/models/import", json={"yaml": exported, "id": "renamed-copy"})
        assert imported.status_code == 200 and imported.json()["id"] == "renamed-copy"
        assert (await c.post("/api/models/import", json={"yaml": exported})).status_code == 422  # id taken
        template_file = yaml.safe_dump({"template": {"id": "t"}, "model": {**model, "id": "from-template"}})
        assert (await c.post("/api/models/import", json={"yaml": template_file})).json()["id"] == "from-template"
        assert (await c.post("/api/models/import", json={"yaml": "::not yaml"})).status_code == 422
        ids = [m["id"] for m in (await c.get("/api/models")).json()["models"]]
        assert ids == [model["id"], "renamed-copy", "from-template"]
