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

    def add(
        self,
        repo_id: str,
        files: dict[str, float],
        *,
        gated: bool = False,
        tags: list[str] | None = None,
        pipeline_tag: str | None = None,
        library: str | None = None,
    ) -> None:
        self.repos[repo_id] = RepoInfo(
            repo_id, True, gated=gated, files={p: int(s * GB) for p, s in files.items()},
            tags=tags or [], pipeline_tag=pipeline_tag, library=library,
        )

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
    assert set(cat["adapters"]) == {"qwen_image_edit", "wan_i2v", "llama_server", "transformers_pipeline"}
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
        assert set(builtin) == {"qwen-image-edit-2511-4bit", "wan22-i2v-a14b", "gemma3-4b-vision-chat", "whisper-small-speech-to-text"}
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


# ── Categories (Hugging Face tasks) and tags ─────────────────────────────────


async def test_category_catalog_lists_every_hub_task_and_what_runs(setup_app) -> None:
    app, _ = setup_app
    async with app.router.lifespan_context(app), _client(app) as c:
        cat = (await c.get("/api/categories")).json()
    ids = {t["id"] for t in cat["tasks"]}
    assert len(ids) >= 50 and {"text-generation", "automatic-speech-recognition", "text-to-3d", "robotics"} <= ids
    assert {d["id"] for d in cat["domains"]} == {"multimodal", "cv", "nlp", "audio", "tabular", "rl", "other"}
    assert all(t["domain"] in {d["id"] for d in cat["domains"]} for t in cat["tasks"])
    by_id = {t["id"]: t for t in cat["tasks"]}
    runnable = {i: t["runners"] for i, t in by_id.items() if t["runners"]}
    assert by_id["image-to-video"]["runner"] == {"adapter": "wan_i2v", "modality": "image_to_video"}
    # a category can have several runners, best first: GGUF chat via llama.cpp, safetensors via transformers
    assert [r["adapter"] for r in runnable["text-generation"]] == ["llama_server", "transformers_pipeline"]
    assert [r["adapter"] for r in runnable["automatic-speech-recognition"]] == ["transformers_pipeline"]
    assert cat["runnable"] == sorted(runnable) and len(runnable) >= 28
    assert by_id["automatic-speech-recognition"]["io"] == {
        "inputs": ["audio"], "needs_prompt": False, "outputs": ["text"], "hint": "Attach an audio file to transcribe",
    }
    assert by_id["image-to-video"]["io"] is None  # only pipeline categories describe their own I/O
    assert by_id["text-to-3d"]["runner"] is None and by_id["text-to-3d"]["runners"] == []
    # every runner points at a real adapter/modality pair
    adapters = (await _adapters(app))["adapters"]
    for runs in runnable.values():
        for r in runs:
            assert r["modality"] in adapters[r["adapter"]]["modalities"]


async def _adapters(app):
    async with _client(app) as c:
        return (await c.get("/api/adapters")).json()


async def test_models_get_a_default_task_and_normalized_tags(setup_app) -> None:
    app, _ = setup_app
    cfg = {
        "id": "chat", "name": "Chat", "adapter": "llama_server", "modality": "text_chat", "gpu": "T4",
        "source": {"repo_id": "org/Chat-GGUF", "entry_model_glob": "*.gguf"},
        "tags": [" Chat ", "chat", "Long Context", ""],
    }
    async with app.router.lifespan_context(app), _client(app) as c:
        created = (await c.post("/api/models", json=cfg)).json()
        assert created["task"] == "text-generation"  # derived from the modality
        assert created["tags"] == ["chat", "long-context"]
        explicit = (await c.post("/api/models", json={**cfg, "id": "vis", "modality": "multimodal_chat",
                                                       "task": "visual-question-answering"})).json()
        assert explicit["task"] == "visual-question-answering"
        bad = await c.post("/api/models", json={**cfg, "id": "bad", "task": "Not A Task!"})
        assert bad.status_code == 422
        listed = (await c.get("/api/models")).json()["models"]
        assert {m["id"]: m["task"] for m in listed} == {"chat": "text-generation", "vis": "visual-question-answering"}
        patched = (await c.patch("/api/models/chat", json={"tags": ["Fast"], "task": "summarization"})).json()
        assert patched["tags"] == ["fast"] and patched["task"] == "summarization"


async def test_validate_warns_when_the_category_does_not_match_the_runner(setup_app) -> None:
    app, hf = setup_app
    hf.add("org/Chat-GGUF", {"Chat-Q4_K_M.gguf": 4.9})
    cfg = {"id": "chat", "name": "Chat", "adapter": "llama_server", "modality": "text_chat", "gpu": "L4",
           "source": {"repo_id": "org/Chat-GGUF", "entry_model_glob": "*Q4_K_M*.gguf"}}
    async with app.router.lifespan_context(app), _client(app) as c:
        async def v(**extra):
            return (await c.post("/api/models/validate", json={"config": {**cfg, **extra}})).json()

        assert (await v(task="text-generation"))["warnings"] == []
        threed = await v(task="text-to-3d")
        assert threed["ok"] and any("no runner for Text-to-3D" in w for w in threed["warnings"])
        asr = await v(task="automatic-speech-recognition")
        assert any("normally run with the transformers_pipeline" in w for w in asr["warnings"])
        mismatch = await v(task="image-to-video")
        assert any("normally run with the wan_i2v" in w for w in mismatch["warnings"])
        both = await v(task="text-generation", adapter="llama_server")
        assert both["warnings"] == []
        unknown = await v(task="made-up-task")
        assert any("isn't one of Hugging Face's known categories" in w for w in unknown["warnings"])


async def test_inspect_reports_the_hub_category_and_suggests_task_and_tags(setup_app) -> None:
    app, hf = setup_app
    hf.add("org/Vision-GGUF", {"V-Q4_K_M.gguf": 3.0, "mmproj-f16.gguf": 0.5}, pipeline_tag="image-text-to-text",
           library="gguf", tags=["gguf", "vision", "en", "license:apache-2.0", "region:us", "endpoints_compatible"])
    hf.add("org/Plain-GGUF", {"P-Q4_K_M.gguf": 3.0}, pipeline_tag="summarization")
    hf.add("org/Whisper-small", {"config.json": 0.001, "tokenizer.json": 0.002, "model.safetensors": 0.97,
                                 "pytorch_model.bin": 0.97, "tf_model.h5": 0.97, "flax_model.msgpack": 0.97},
           pipeline_tag="automatic-speech-recognition", library="transformers", tags=["audio", "whisper", "en"])
    hf.add("org/LLM-bf16", {"config.json": 0, "model-00001.safetensors": 8, "model-00002.safetensors": 8},
           pipeline_tag="text-generation", library="transformers")
    hf.add("org/Custom-code", {"config.json": 0, "model.safetensors": 1.0}, pipeline_tag="feature-extraction")
    hf.jsons[("org/Custom-code", "config.json")] = {"auto_map": {"AutoModel": "modeling.Custom"}}
    hf.add("org/Noisy", {"config.json": 0, "model.safetensors": 0.2}, pipeline_tag="automatic-speech-recognition",
           library="transformers", tags=["transformers", "pytorch", "jax", "safetensors", "whisper", "audio", "hf-asr-leaderboard",
                                         "haw", "yue", "vit", "model-index", "endpoints_compatible", "region:us"])
    hf.add("org/Mesh", {"model.safetensors": 0.15}, pipeline_tag="image-to-3d")
    hf.add("org/Styled", {"style.safetensors": 0.2}, pipeline_tag="text-to-image", tags=["lora"])
    hf.add("org/Futuristic", {"model.bin": 8}, pipeline_tag="smell-to-text")
    async with app.router.lifespan_context(app), _client(app) as c:
        async def ins(repo):
            return (await c.post("/api/hf/inspect", json={"repo_id": repo})).json()

        vis, plain, asr, llm, code, mesh, styled, fut, noisy = [await ins(r) for r in (
            "org/Vision-GGUF", "org/Plain-GGUF", "org/Whisper-small", "org/LLM-bf16", "org/Custom-code",
            "org/Mesh", "org/Styled", "org/Futuristic", "org/Noisy")]
    assert vis["hf_task"] == "image-text-to-text" and vis["runnable"] is True and vis["hf_domain"] == "multimodal"
    s = vis["suggestion"]
    assert s["task"] == "image-text-to-text"
    assert s["tags"] == ["gguf", "vision"]  # library/extra tags kept; en, license:, region:, noise dropped
    # a Hub category this runner doesn't cover falls back to the runner's own default task
    assert plain["suggestion"]["task"] == "text-generation"

    # a plain transformers repo in a pipeline category is runnable by the generic runner
    a = asr["suggestion"]
    assert asr["kind"] == "model" and a["adapter"] == "transformers_pipeline" and a["modality"] == "task_pipeline"
    assert a["task"] == "automatic-speech-recognition" and {"audio", "whisper"} <= set(a["tags"])
    assert "*.safetensors" in a["source"]["allow_patterns"] and "*.bin" not in a["source"]["allow_patterns"]
    assert a["estimated_disk_gb"] == pytest.approx(0.973, abs=0.01)  # one weight format, not four copies
    assert a["gpu"] == "T4" and a["runtime_args"]["trust_remote_code"] is False
    assert any("audio file" in n for n in asr["notes"])
    big = llm["suggestion"]
    assert big["runtime_args"]["device_map"] is True and big["gpu"] == "L4"
    assert any("device_map" in n for n in llm["notes"]) and big["defaults"] == {"max_new_tokens": 256}
    assert any("own Python code" in n for n in code["notes"])  # remote code is flagged, never switched on

    # a suggestion must pass validation as it is: no pattern that matches nothing
    for suggestion in (a, big, noisy["suggestion"]):
        async with app.router.lifespan_context(app), _client(app) as c:
            res = (await c.post("/api/models/validate", json={"config": suggestion})).json()
        assert res["ok"], (suggestion["id"], res["errors"])
    assert a["source"]["allow_patterns"] == ["*.json", "*.safetensors"]  # no .txt/.model/.tiktoken in that repo

    # packaging, leaderboard and language-code tags are dropped; what the model is stays
    assert noisy["suggestion"]["tags"] == ["whisper", "audio", "vit"]

    # unsupported categories are explained; a small non-LoRA repo is not mistaken for a LoRA
    assert mesh["kind"] == "unsupported" and mesh["runnable"] is False and mesh["hf_domain_label"] == "Computer vision"
    assert any("no runner for that category yet" in n and "Image-to-3D" in n for n in mesh["notes"])
    assert styled["kind"] == "lora"
    assert fut["hf_task_label"] == "Smell to text" and any("newer than this Lumen Bench" in n for n in fut["notes"])
