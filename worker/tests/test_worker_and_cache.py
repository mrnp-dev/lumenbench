"""Tests for worker Two-Tier Drive<->NVMe CacheManager, single-model VRAM invariant, and LlamaServer flags."""

from __future__ import annotations

import asyncio
import json
import shutil
from typing import Any
from pathlib import Path

import httpx
import pytest

from worker.adapters.llama_server import build_llama_server_command, resolve_gguf_paths
from worker.cache_manager import CacheManager, CacheSecurityError
from worker.server import create_worker_app


def test_cache_manager_path_traversal_guard(tmp_path: Path) -> None:
    mgr = CacheManager(
        drive_cache_root=tmp_path / "drive" / "LumenBench",
        nvme_cache_root=tmp_path / "nvme",
        drive_mount_probe=tmp_path / "drive",
        bin_nvme_root=tmp_path / "bin",
    )
    with pytest.raises(CacheSecurityError):
        mgr.model_nvme_dir("../escape")
    with pytest.raises(CacheSecurityError):
        mgr.model_drive_dir("a/b")


async def test_two_tier_cache_prefers_hf_and_falls_back_to_drive(tmp_path: Path) -> None:
    drive_mount = tmp_path / "drive"
    (drive_mount / "MyDrive").mkdir(parents=True)
    drive_root = drive_mount / "MyDrive" / "LumenBench"
    nvme_root = tmp_path / "nvme"

    hf_calls: list[str] = []

    def fake_hf_download(
        repo_id: str,
        local_dir: Path,
        revision: str = "main",
        allow_patterns: list[str] | None = None,
        hf_token: str | None = None,
    ) -> Path:
        hf_calls.append(repo_id)
        local_dir.mkdir(parents=True, exist_ok=True)
        (local_dir / "weights.safetensors").write_bytes(b"fake-weights")
        return local_dir

    async def noop_cb(msg: str, prog: float | None = None) -> None:
        return None

    mgr1 = CacheManager(
        drive_cache_root=drive_root,
        nvme_cache_root=nvme_root,
        drive_mount_probe=drive_mount / "MyDrive",
        bin_nvme_root=tmp_path / "bin",
        hf_download_fn=fake_hf_download,
    )
    source = {
        "repo_id": "seochan99/Qwen-Image-Edit-2511-bnb-nf4",
        "loras": [{"id": "style-lora", "repo_id": "example/qwen-image-edit-style-lora"}],
    }

    # First-ever run fetches from HF -> NVMe -> Drive
    staged1 = await mgr1.stage_model("qwen-image-edit-2511", source, noop_cb)
    assert len(hf_calls) == 2  # base + lora
    assert (staged1 / "base" / "weights.safetensors").exists()
    assert (drive_root / "models" / "qwen-image-edit-2511" / ".cached_ok").exists()

    # Simulate fresh Colab VM (new empty NVMe directory, same Google Drive)
    fresh_nvme = tmp_path / "fresh_vm_nvme"
    mgr2 = CacheManager(
        drive_cache_root=drive_root,
        nvme_cache_root=fresh_nvme,
        drive_mount_probe=drive_mount / "MyDrive",
        bin_nvme_root=tmp_path / "bin",
        hf_download_fn=fake_hf_download,
    )
    drive_marker = drive_root / "models" / "qwen-image-edit-2511" / ".cached_ok"
    drive_mtime = drive_marker.stat().st_mtime_ns
    staged2 = await mgr2.stage_model("qwen-image-edit-2511", source, noop_cb)
    assert len(hf_calls) == 4  # Hugging Face first: it is faster than the Drive mount
    assert (staged2 / "base" / "weights.safetensors").exists()
    assert (staged2 / "loras" / "style-lora" / "weights.safetensors").exists()
    assert drive_marker.stat().st_mtime_ns == drive_mtime  # fresh Drive copy is not re-saved

    # Hugging Face down on a third fresh VM -> restore from the Drive cache instead.
    def broken_hf(**kwargs: Any) -> Path:
        raise ConnectionError("HF unreachable")

    mgr3 = CacheManager(
        drive_cache_root=drive_root,
        nvme_cache_root=tmp_path / "third_vm_nvme",
        drive_mount_probe=drive_mount / "MyDrive",
        bin_nvme_root=tmp_path / "bin",
        hf_download_fn=broken_hf,
    )
    msgs: list[str] = []

    async def record_cb(msg: str, prog: float | None = None) -> None:
        msgs.append(msg)

    staged3 = await mgr3.stage_model("qwen-image-edit-2511", source, record_cb)
    assert (staged3 / "base" / "weights.safetensors").read_bytes() == b"fake-weights"
    assert (staged3 / ".staged_ok").exists()
    assert any("HF unreachable" in m and "Google Drive cache instead" in m for m in msgs)

    # No Drive cache to fall back on -> the Hugging Face error surfaces.
    mgr4 = CacheManager(
        drive_cache_root=tmp_path / "empty_drive" / "MyDrive" / "LumenBench",
        nvme_cache_root=tmp_path / "fourth_vm_nvme",
        drive_mount_probe=drive_mount / "MyDrive",
        bin_nvme_root=tmp_path / "bin",
        hf_download_fn=broken_hf,
    )
    with pytest.raises(ConnectionError):
        await mgr4.stage_model("qwen-image-edit-2511", source, noop_cb)
    assert not (tmp_path / "fourth_vm_nvme" / "qwen-image-edit-2511" / ".staged_ok").exists()

    status = mgr2.get_cache_status()
    assert status["drive_mounted"] is True
    assert status["models"][0]["drive_cached"] is True
    assert status["models"][0]["nvme_staged"] is True


def test_llama_server_command_and_gguf_resolution(tmp_path: Path) -> None:
    staged = tmp_path / "example-chat-gguf" / "base"
    staged.mkdir(parents=True)
    shard1 = staged / "Example-35B-UD-IQ4_XS-00001-of-00002.gguf"
    shard2 = staged / "Example-35B-UD-IQ4_XS-00002-of-00002.gguf"
    mmproj = staged / "qwen4-mmproj-BF16.gguf"
    for f in (shard1, shard2, mmproj):
        f.write_bytes(b"gguf")

    entry, mm = resolve_gguf_paths(
        staged.parent,
        {
            "entry_model_glob": "*UD-IQ4_XS*-00001-of-*.gguf",
            "mmproj_glob": "*mmproj*.gguf",
        },
    )
    assert entry == shard1
    assert mm == mmproj

    cmd = build_llama_server_command(
        binary_path=Path("/content/bin/llama-server/llama-server"),
        model_path=entry,
        mmproj_path=mm,
        runtime_args={
            "n_gpu_layers": 99,
            "override_tensor": "per_layer_token_embd=CPU",
            "load_mode": "mmap",
            "lazy_mode": "on",
            "ctx_size": 32768,
            "flash_attn": "on",
            "threads": 8,
        },
    )
    joined = " ".join(cmd)
    assert "-ngl 99" in joined
    assert "-ot per_layer_token_embd=CPU" in joined
    assert "--load-mode mmap" in joined
    assert "--lazy-mode on" in joined
    assert "--ctx-size 32768" in joined
    assert "--mmproj" in joined


async def test_worker_single_model_invariant(tmp_path: Path) -> None:
    cache = CacheManager(
        drive_cache_root=tmp_path / "drive",
        nvme_cache_root=tmp_path / "nvme",
        drive_mount_probe=tmp_path / "no_drive",
        bin_nvme_root=tmp_path / "bin",
    )
    app = create_worker_app(cache_mgr=cache)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://127.0.0.1:8188",
    ) as client:
        r1 = await client.post(
            "/models/load",
            json={"model_id": "m1", "model_cfg": {"id": "m1", "adapter": "mock_echo"}},
        )
        assert r1.status_code == 200
        assert (await client.get("/health")).json()["loaded_model_id"] == "m1"

        # Loading m2 automatically unloads m1 so only 1 model is loaded
        r2 = await client.post(
            "/models/load",
            json={"model_id": "m2", "model_cfg": {"id": "m2", "adapter": "mock_echo"}},
        )
        assert r2.status_code == 200
        assert (await client.get("/health")).json()["loaded_model_id"] == "m2"

        r_un = await client.post("/models/unload")
        assert r_un.status_code == 200
        assert (await client.get("/health")).json()["loaded_model_id"] is None


def test_packages_satisfied_respects_minimum_versions() -> None:
    assert CacheManager._packages_satisfied(["fastapi>=0.1.0"]) is True
    assert CacheManager._packages_satisfied(["fastapi>=999.0.0"]) is False
    assert CacheManager._packages_satisfied(["diffusers>=999.0.0"]) is False


async def test_qwen_image_edit_adapter_uses_attention_kwargs(monkeypatch: pytest.MonkeyPatch) -> None:
    import base64
    import contextlib
    import io
    import sys
    from types import SimpleNamespace
    from PIL import Image
    from worker.adapters.qwen_image_edit import QwenImageEditAdapter

    class FakeGenerator:
        def __init__(self, device: str = "cpu") -> None:
            self.device = device
            self.seed = 0

        def manual_seed(self, seed: int) -> "FakeGenerator":
            self.seed = seed
            return self

    fake_torch = SimpleNamespace(
        Generator=FakeGenerator,
        no_grad=contextlib.nullcontext,
        cuda=SimpleNamespace(is_available=lambda: False),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    recorded_kwargs: dict[str, object] = {}

    class FakePipeline:
        def __call__(
            self,
            *,
            image,
            prompt,
            negative_prompt,
            num_inference_steps,
            true_cfg_scale,
            guidance_scale,
            num_images_per_prompt,
            generator,
            callback_on_step_end=None,
            attention_kwargs=None,
        ):
            recorded_kwargs.update(
                {
                    "attention_kwargs": attention_kwargs,
                    "device": generator.device,
                }
            )
            if callback_on_step_end is not None:
                callback_on_step_end(self, 0, None, {})
            return SimpleNamespace(images=[Image.new("RGB", (32, 32), color=(10, 200, 30))])

    adapter = QwenImageEditAdapter()
    adapter._pipe = FakePipeline()
    adapter._has_lora = True

    buf = io.BytesIO()
    Image.new("RGB", (16, 16), color=(255, 0, 0)).save(buf, format="PNG")
    in_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    events = [
        evt
        async for evt in adapter.infer(
            {
                "prompt": "edit prompt",
                "images": [{"data_b64": in_b64, "mime_type": "image/png"}],
                "params": {"num_inference_steps": 1, "lora_scale": 0.75, "seed": 123},
            }
        )
    ]

    assert recorded_kwargs["attention_kwargs"] == {"scale": 0.75}
    assert recorded_kwargs["device"] == "cpu"
    assert any(e["type"] == "progress" for e in events)
    assert any(e["type"] == "image" for e in events)
    assert any(e["type"] == "done" for e in events)


async def test_qwen_image_edit_adapter_adapts_for_t4_vram_and_bf16(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys
    from types import SimpleNamespace
    from worker.adapters.qwen_image_edit import QwenImageEditAdapter

    recorded: dict[str, object] = {}

    class FakePipe:
        def load_lora_weights(self, *args, **kwargs) -> None:
            return None

        def enable_model_cpu_offload(self) -> None:
            recorded["cpu_offload"] = True

        def enable_vae_slicing(self) -> None:
            recorded["vae_slicing"] = True

        def enable_vae_tiling(self) -> None:
            recorded["vae_tiling"] = True

        def to(self, device: str) -> None:
            recorded["to_device"] = device

        def set_progress_bar_config(self, **kwargs) -> None:
            return None

    class FakeQwenImageEditPlusPipeline:
        @classmethod
        def from_pretrained(cls, path: str, **kwargs):
            recorded["torch_dtype"] = kwargs.get("torch_dtype")
            return FakePipe()

    fake_torch = SimpleNamespace(
        bfloat16="bfloat16",
        float16="float16",
        cuda=SimpleNamespace(
            is_available=lambda: True,
            is_bf16_supported=lambda: False,
            get_device_properties=lambda _idx: SimpleNamespace(total_memory=15 * 1024**3),
            empty_cache=lambda: None,
            ipc_collect=lambda: None,
        ),
    )
    fake_diffusers = SimpleNamespace(
        BitsAndBytesConfig=lambda **kwargs: kwargs,
        QwenImageEditPlusPipeline=FakeQwenImageEditPlusPipeline,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)

    staged = tmp_path / "qwen-t4"
    (staged / "base").mkdir(parents=True)
    adapter = QwenImageEditAdapter()

    async def _cb(msg: str, progress: float | None = None) -> None:
        return None

    await adapter.load(
        {
            "id": "qwen-image-edit-2511",
            "quantization": "nf4",
            "source": {"repo_id": "seochan99/Qwen-Image-Edit-2511-bnb-nf4", "loras": []},
            "runtime_args": {"torch_dtype": "bfloat16", "enable_cpu_offload": False},
        },
        staged,
        _cb,
    )

    assert recorded["torch_dtype"] == "float16"
    assert recorded.get("cpu_offload") is True
    assert recorded.get("vae_slicing") is True
    assert "to_device" not in recorded


async def test_qwen_image_edit_load_diagnostics_flag_ignored_zero_cond_t(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json as _json
    import sys
    from types import SimpleNamespace
    from worker.adapters.qwen_image_edit import QwenImageEditAdapter

    transformer_cfg: dict[str, object] = {}

    class FakePipe:
        def __init__(self) -> None:
            self.transformer = SimpleNamespace(config=SimpleNamespace(**transformer_cfg))

        def load_lora_weights(self, *args, **kwargs) -> None:
            return None

        def to(self, device: str) -> None:
            return None

        def enable_vae_tiling(self) -> None:
            return None

        def set_progress_bar_config(self, **kwargs) -> None:
            return None

    class FakeQwenImageEditPlusPipeline:
        @classmethod
        def from_pretrained(cls, path: str, **kwargs):
            import logging

            logging.getLogger("diffusers.configuration_utils").warning(
                "The config attributes {'zero_cond_t': True} were passed but are not expected and will be ignored."
            )
            return FakePipe()

    fake_torch = SimpleNamespace(
        bfloat16="bfloat16",
        float16="float16",
        cuda=SimpleNamespace(
            is_available=lambda: True,
            is_bf16_supported=lambda: True,
            get_device_properties=lambda _idx: SimpleNamespace(total_memory=22 * 1024**3),
            empty_cache=lambda: None,
            ipc_collect=lambda: None,
        ),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(
        sys.modules,
        "diffusers",
        SimpleNamespace(
            BitsAndBytesConfig=lambda **kwargs: kwargs,
            QwenImageEditPlusPipeline=FakeQwenImageEditPlusPipeline,
        ),
    )

    staged = tmp_path / "qwen"
    (staged / "base" / "transformer").mkdir(parents=True)
    (staged / "base" / "transformer" / "config.json").write_text(_json.dumps({"zero_cond_t": True}))
    (staged / "loras" / "style-lora").mkdir(parents=True)
    (staged / "loras" / "style-lora" / "w.safetensors").write_bytes(b"x")
    model_cfg = {
        "id": "qwen-image-edit-2511",
        "quantization": "nf4",
        "source": {
            "repo_id": "seochan99/Qwen-Image-Edit-2511-bnb-nf4",
            "loras": [{"id": "style-lora", "repo_id": "x/y", "weight_name": None}],
        },
        "runtime_args": {"torch_dtype": "bfloat16"},
    }

    async def _cb(msg: str, progress: float | None = None) -> None:
        return None

    adapter = QwenImageEditAdapter()
    await adapter.load(model_cfg, staged, _cb)
    diags = adapter.diagnostics()
    assert diags[0].startswith("Runtime packages: diffusers=")
    assert any("zero_cond_t=true but the installed diffusers ignored it" in d for d in diags)
    assert any("loras=['style-lora']" in d for d in diags)
    assert any(d.startswith("WARNING (diffusers.configuration_utils)") for d in diags)
    assert adapter._has_lora is True

    # A diffusers build that honours zero_cond_t reports it as OK
    transformer_cfg["zero_cond_t"] = True
    await adapter.load(model_cfg, staged, _cb)
    assert any("zero_cond_t=true honoured" in d for d in adapter.diagnostics())

    await adapter.unload()
    assert adapter.diagnostics() == []


async def test_stage_model_refetches_when_source_changes(tmp_path: Path) -> None:
    drive_mount = tmp_path / "drive"
    (drive_mount / "MyDrive").mkdir(parents=True)
    drive_root = drive_mount / "MyDrive" / "LumenBench"
    hf_calls: list[str] = []

    def fake_hf_download(repo_id: str, local_dir: Path, revision: str = "main",
                         allow_patterns: list[str] | None = None, hf_token: str | None = None) -> Path:
        hf_calls.append(repo_id)
        local_dir.mkdir(parents=True, exist_ok=True)
        (local_dir / "weights.safetensors").write_text(repo_id)
        return local_dir

    async def noop_cb(msg: str, prog: float | None = None) -> None:
        return None

    def mgr(nvme: str) -> CacheManager:
        return CacheManager(
            drive_cache_root=drive_root,
            nvme_cache_root=tmp_path / nvme,
            drive_mount_probe=drive_mount / "MyDrive",
            bin_nvme_root=tmp_path / "bin",
            hf_download_fn=fake_hf_download,
        )

    old_src = {"repo_id": "seochan99/Qwen-Image-Edit-2511-bnb-nf4"}
    new_src = {"repo_id": "ovedrive/Qwen-Image-Edit-2511-4bit"}
    m = mgr("nvme")
    await m.stage_model("qwen", old_src, noop_cb)
    assert hf_calls == ["seochan99/Qwen-Image-Edit-2511-bnb-nf4"]

    # Same VM, registry now points elsewhere: NVMe copy must not be reused.
    staged = await m.stage_model("qwen", new_src, noop_cb)
    assert hf_calls[-1] == "ovedrive/Qwen-Image-Edit-2511-4bit"
    assert (staged / "base" / "weights.safetensors").read_text() == "ovedrive/Qwen-Image-Edit-2511-4bit"

    # Fresh VM: Hugging Face is tried first; the Drive copy (already the new source) is kept as is.
    n = len(hf_calls)
    drive_marker = drive_root / "models" / "qwen" / ".cached_ok"
    assert json.loads(drive_marker.read_text())["repo_id"] == "ovedrive/Qwen-Image-Edit-2511-4bit"
    drive_mtime = drive_marker.stat().st_mtime_ns
    staged = await mgr("nvme2").stage_model("qwen", new_src, noop_cb)
    assert len(hf_calls) == n + 1
    assert drive_marker.stat().st_mtime_ns == drive_mtime
    assert (staged / "base" / "weights.safetensors").read_text() == "ovedrive/Qwen-Image-Edit-2511-4bit"

    # Legacy (pre-fingerprint) markers are treated as stale and re-fetched once.
    (drive_root / "models" / "qwen" / ".cached_ok").write_text("ok\n")
    await mgr("nvme3").stage_model("qwen", new_src, noop_cb)
    assert len(hf_calls) == n + 2
    assert json.loads(drive_marker.read_text())["repo_id"] == "ovedrive/Qwen-Image-Edit-2511-4bit"


def test_qwen_quant_skip_modules_diagnostic(tmp_path: Path) -> None:
    from worker.adapters.qwen_image_edit import _check_quant_skip_modules

    (tmp_path / "transformer").mkdir()
    cfg = tmp_path / "transformer" / "config.json"
    cfg.write_text(json.dumps({"quantization_config": {"load_in_4bit": True, "llm_int8_skip_modules": None}}))
    assert (_check_quant_skip_modules(tmp_path) or "").startswith("WARNING")
    cfg.write_text(json.dumps({"quantization_config": {"load_in_4bit": True, "llm_int8_skip_modules": ["proj_out"]}}))
    assert "1 module(s)" in (_check_quant_skip_modules(tmp_path) or "")
    cfg.write_text(json.dumps({}))
    assert _check_quant_skip_modules(tmp_path) is None


async def test_stage_model_downloads_components(tmp_path: Path) -> None:
    calls: list[tuple[str, str]] = []

    def fake_hf_download(repo_id: str, local_dir: Path, revision: str = "main",
                         allow_patterns: list[str] | None = None, hf_token: str | None = None) -> Path:
        calls.append((repo_id, local_dir.name))
        local_dir.mkdir(parents=True, exist_ok=True)
        return local_dir

    async def noop_cb(msg: str, prog: float | None = None) -> None:
        return None

    mgr = CacheManager(
        drive_cache_root=tmp_path / "no-drive",
        nvme_cache_root=tmp_path / "nvme",
        drive_mount_probe=tmp_path / "missing-mount",
        bin_nvme_root=tmp_path / "bin",
        hf_download_fn=fake_hf_download,
    )
    base_src = {"repo_id": "ovedrive/Qwen-Image-Edit-2511-4bit"}
    src = {**base_src, "components": [{"id": "transformer", "repo_id": "prithivMLmods/Qwen-Image-Edit-Rapid-AIO-V19"}]}
    staged = await mgr.stage_model("rapid", src, noop_cb)
    assert ("prithivMLmods/Qwen-Image-Edit-Rapid-AIO-V19", "transformer") in calls
    assert (staged / "components" / "transformer").is_dir()

    from worker.cache_manager import source_fingerprint

    # Adding components changes the fingerprint; models without components keep their old one.
    assert source_fingerprint(src) != source_fingerprint(base_src)
    assert source_fingerprint({**base_src, "components": []}) == source_fingerprint(base_src)


def test_fp8_checkpoint_upcast_roundtrip(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("torch without float8")
    from worker.adapters.qwen_image_edit import _has_fp8_weights, _upcast_fp8_checkpoint

    src = tmp_path / "fp8"
    src.mkdir()
    (src / "config.json").write_text("{}")
    w = torch.tensor([[0.5, -1.0], [2.0, 0.25]])
    safetensors_torch.save_file(
        {"a.weight": w.to(torch.float8_e4m3fn), "a.idx": torch.tensor([1, 2])},
        str(src / "diffusion_pytorch_model.safetensors"),
    )
    assert _has_fp8_weights(src)
    out = _upcast_fp8_checkpoint(src, tmp_path / "bf16", torch.bfloat16)
    assert not _has_fp8_weights(out)
    loaded = safetensors_torch.load_file(str(out / "diffusion_pytorch_model.safetensors"))
    assert loaded["a.weight"].dtype == torch.bfloat16
    assert torch.equal(loaded["a.weight"].float(), w)
    assert loaded["a.idx"].dtype == torch.int64
    assert (out / "config.json").exists()
    # Second call reuses the marker.
    assert _upcast_fp8_checkpoint(src, tmp_path / "bf16", torch.bfloat16) == out


async def test_drive_restore_is_atomic_and_concurrent_stages_wait(tmp_path: Path) -> None:
    """A stage request arriving mid-copy must never see a half-copied model as staged."""
    import threading

    from worker import cache_manager as cm

    drive_mount = tmp_path / "drive"
    (drive_mount / "MyDrive").mkdir(parents=True)
    drive_root = drive_mount / "MyDrive" / "LumenBench"
    src = {"repo_id": "ovedrive/Qwen-Image-Edit-2511-4bit"}
    fp = cm.source_fingerprint(src)

    # Drive cache as written by the old code: it contains a copied-in NVMe marker.
    ddir = drive_root / "models" / "qwen"
    (ddir / "base" / "vae").mkdir(parents=True)
    (ddir / "base" / "vae" / "diffusion_pytorch_model.safetensors").write_bytes(b"x" * 1000)
    (ddir / ".staged_ok").write_text(json.dumps({"repo_id": src["repo_id"], "fingerprint": fp}))
    (ddir / ".cached_ok").write_text(json.dumps({"repo_id": src["repo_id"], "fingerprint": fp}))

    def fail_hf(**kwargs: Any) -> Path:
        raise ConnectionError("Hugging Face unreachable; must fall back to the Drive cache")

    mgr = CacheManager(
        drive_cache_root=drive_root,
        nvme_cache_root=tmp_path / "nvme",
        drive_mount_probe=drive_mount / "MyDrive",
        bin_nvme_root=tmp_path / "bin",
        hf_download_fn=fail_hf,
    )

    # Slow the copy down and check the destination never looks staged mid-copy.
    gate = threading.Event()
    seen_marker_mid_copy: list[bool] = []
    real_copy2 = shutil.copy2

    def slow_copy2(s: Any, d: Any, *a: Any, **k: Any) -> Any:
        seen_marker_mid_copy.append((tmp_path / "nvme" / "qwen" / ".staged_ok").exists())
        gate.wait(5)
        return real_copy2(s, d, *a, **k)

    msgs: list[str] = []

    async def cb(msg: str, prog: float | None = None) -> None:
        msgs.append(msg)

    import unittest.mock as um

    real_copytree = shutil.copytree

    def slow_copytree(s: Any, d: Any, *a: Any, **k: Any) -> Any:
        if len(a) >= 3:  # shutil recurses with copy_function as the 3rd positional extra
            a = (*a[:2], slow_copy2, *a[3:])
        else:
            k["copy_function"] = slow_copy2
        return real_copytree(s, d, *a, **k)

    with um.patch.object(cm.shutil, "copytree", slow_copytree):
        first = asyncio.create_task(mgr.stage_model("qwen", src, cb))
        await asyncio.sleep(0.2)
        second = asyncio.create_task(mgr.stage_model("qwen", src, cb))
        await asyncio.sleep(0.2)
        assert not second.done()  # waits for the in-flight copy instead of loading a partial dir
        gate.set()
        d1, d2 = await asyncio.gather(first, second)

    assert d1 == d2
    assert seen_marker_mid_copy and not any(seen_marker_mid_copy)
    assert (d1 / "base" / "vae" / "diffusion_pytorch_model.safetensors").stat().st_size == 1000
    marker = json.loads((d1 / ".staged_ok").read_text())
    assert marker["v"] == cm.NVME_MARKER_VERSION
    assert not list((tmp_path / "nvme").glob("qwen.partial-*"))
    assert any("already being staged" in m for m in msgs)
    assert any("already staged on VM NVMe" in m for m in msgs)


async def test_legacy_nvme_marker_without_version_is_restaged(tmp_path: Path) -> None:
    from worker import cache_manager as cm

    calls: list[str] = []

    def fake_hf(repo_id: str, local_dir: Path, **kwargs: Any) -> Path:
        calls.append(repo_id)
        local_dir.mkdir(parents=True, exist_ok=True)
        return local_dir

    async def cb(msg: str, prog: float | None = None) -> None:
        return None

    mgr = CacheManager(
        drive_cache_root=tmp_path / "no-drive",
        nvme_cache_root=tmp_path / "nvme",
        drive_mount_probe=tmp_path / "missing",
        bin_nvme_root=tmp_path / "bin",
        hf_download_fn=fake_hf,
    )
    src = {"repo_id": "r/x"}
    ndir = tmp_path / "nvme" / "m"
    ndir.mkdir(parents=True)
    # Broken half-copy left by the old code, with a v1 marker.
    (ndir / ".staged_ok").write_text(json.dumps({"repo_id": "r/x", "fingerprint": cm.source_fingerprint(src)}))
    await mgr.stage_model("m", src, cb)
    assert calls == ["r/x"]


async def test_qwen_lora_controls_toggle_lightning_and_swap_scheduler(monkeypatch: pytest.MonkeyPatch) -> None:
    import base64
    import contextlib
    import io
    import sys
    from types import SimpleNamespace

    from PIL import Image

    from worker.adapters.qwen_image_edit import QwenImageEditAdapter

    class FakeGenerator:
        def __init__(self, device: str = "cpu") -> None:
            self.device = device

        def manual_seed(self, seed: int) -> "FakeGenerator":
            return self

    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            Generator=FakeGenerator,
            no_grad=contextlib.nullcontext,
            cuda=SimpleNamespace(is_available=lambda: False),
        ),
    )

    class FakeScheduler:
        def __init__(self, config: dict[str, Any]) -> None:
            self.config = config

        @classmethod
        def from_config(cls, config: dict[str, Any]) -> "FakeScheduler":
            return cls(dict(config))

    calls: list[dict[str, Any]] = []

    class FakePipeline:
        def __init__(self) -> None:
            self.scheduler = FakeScheduler({"shift": 1.0, "base_shift": 0.5, "max_shift": 0.9})
            self.adapters: tuple[list[str], list[float]] | None = None

        def set_adapters(self, names: list[str], adapter_weights: list[float]) -> None:
            self.adapters = (list(names), list(adapter_weights))

        def __call__(self, *, image, prompt, negative_prompt, num_inference_steps, true_cfg_scale,
                     guidance_scale, num_images_per_prompt, generator, callback_on_step_end=None,
                     attention_kwargs=None):
            calls.append(
                {
                    "adapters": self.adapters,
                    "attention_kwargs": attention_kwargs,
                    "max_shift": self.scheduler.config["max_shift"],
                    "steps": num_inference_steps,
                }
            )
            return SimpleNamespace(images=[Image.new("RGB", (8, 8))])

    pipe = FakePipeline()
    adapter = QwenImageEditAdapter()
    adapter._pipe = pipe
    adapter._has_lora = True
    adapter._lora_cfgs = [
        ("style-lora", {"scale": 1.0, "scale_param": "lora_scale"}),
        ("lightning-8step", {"scale": 1.0, "toggle_param": "lightning"}),
    ]
    adapter._base_scheduler_config = dict(pipe.scheduler.config)
    adapter._mode_scheduler_overrides = {"lightning": {"base_shift": 1.0986, "max_shift": 1.0986}}

    buf = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buf, format="PNG")
    img = {"data_b64": base64.b64encode(buf.getvalue()).decode(), "mime_type": "image/png"}

    async def run(params: dict[str, Any]) -> None:
        async for _ in adapter.infer({"prompt": "p", "images": [img], "params": {"seed": 1, **params}}):
            pass

    await run({"num_inference_steps": 40, "lora_scale": 0.7, "lightning": False})
    await run({"num_inference_steps": 8, "lora_scale": 0.7, "lightning": True})
    await run({"num_inference_steps": 40, "lora_scale": 0.5, "lightning": "false"})

    assert calls[0]["adapters"] == (["style-lora", "lightning-8step"], [0.7, 0.0])
    assert calls[0]["attention_kwargs"] is None  # per-adapter weights, not a global scale
    assert calls[0]["max_shift"] == 0.9
    assert calls[1]["adapters"] == (["style-lora", "lightning-8step"], [0.7, 1.0])
    assert calls[1]["max_shift"] == 1.0986  # Lightning scheduler while the toggle is on
    assert calls[2]["adapters"] == (["style-lora", "lightning-8step"], [0.5, 0.0])
    assert calls[2]["max_shift"] == 0.9  # restored


def test_wan_i2v_shape_helpers(tmp_path: Path) -> None:
    from worker.adapters.wan_i2v import _find_expert_gguf, _fit_dimensions, _valid_num_frames

    assert _valid_num_frames(81) == 81
    assert _valid_num_frames(80) == 77  # snapped down to 4k+1
    assert _valid_num_frames(1000) == 121
    w, h = _fit_dimensions(904, 1024, 480 * 832, 16)
    assert w % 16 == 0 and h % 16 == 0 and h > w
    assert w * h <= 480 * 832
    w2, h2 = _fit_dimensions(1280, 720, 480 * 832, 16)
    assert w2 > h2

    (tmp_path / "HighNoise").mkdir()
    (tmp_path / "LowNoise").mkdir()
    (tmp_path / "HighNoise" / "Wan2.2-I2V-A14B-HighNoise-Q5_K_M.gguf").write_bytes(b"")
    (tmp_path / "LowNoise" / "Wan2.2-I2V-A14B-LowNoise-Q5_K_M.gguf").write_bytes(b"")
    assert "HighNoise" in _find_expert_gguf(tmp_path, "high").name
    assert "LowNoise" in _find_expert_gguf(tmp_path, "low").name


async def test_wan_i2v_infer_sets_expert_loras_and_emits_video(monkeypatch: pytest.MonkeyPatch) -> None:
    import base64
    import contextlib
    import io
    import sys
    from types import SimpleNamespace

    from PIL import Image

    from worker.adapters import wan_i2v

    class FakeGenerator:
        def __init__(self, device: str = "cpu") -> None:
            pass

        def manual_seed(self, seed: int) -> "FakeGenerator":
            return self

    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            Generator=FakeGenerator,
            no_grad=contextlib.nullcontext,
            cuda=SimpleNamespace(is_available=lambda: False),
        ),
    )
    monkeypatch.setattr(wan_i2v, "encode_mp4", lambda frames, fps: b"\x00\x00\x00\x18ftypmp42" + bytes(len(frames)))

    seen: dict[str, Any] = {}

    class FakePipe:
        vae_scale_factor_spatial = 8
        transformer = SimpleNamespace(config=SimpleNamespace(patch_size=(1, 2, 2)))

        def set_adapters(self, names: list[str], adapter_weights: list[float]) -> None:
            seen["adapters"] = dict(zip(names, adapter_weights))

        def __call__(self, *, image, prompt, negative_prompt, height, width, num_frames,
                     num_inference_steps, guidance_scale, generator, guidance_scale_2=None,
                     callback_on_step_end=None):
            seen.update(height=height, width=width, num_frames=num_frames, g2=guidance_scale_2, size=image.size)
            for i in range(num_inference_steps):
                callback_on_step_end(self, i, None, {})
            return SimpleNamespace(frames=[[Image.new("RGB", (width, height))] * num_frames])

    adapter = wan_i2v.WanI2VAdapter()
    adapter._pipe = FakePipe()
    adapter._lora_cfgs = [
        ("style-high", {"scale_param": "lora_scale", "target": "transformer"}),
        ("style-low", {"scale_param": "lora_scale", "target": "transformer_2"}),
        ("lightning-high", {"toggle_param": "lightning", "target": "transformer"}),
        ("lightning-low", {"toggle_param": "lightning", "target": "transformer_2"}),
    ]
    buf = io.BytesIO()
    Image.new("RGB", (904, 1024)).save(buf, format="PNG")
    img = {"data_b64": base64.b64encode(buf.getvalue()).decode(), "mime_type": "image/png"}

    events = [
        e
        async for e in adapter.infer(
            {
                "prompt": "trigger-word she turns",
                "images": [img],
                "params": {"lightning": True, "lora_scale": 0.6, "num_inference_steps": 4,
                           "guidance_scale": 1.0, "num_frames": 33, "fps": 16, "seed": 5},
            }
        )
    ]
    assert seen["adapters"] == {"style-high": 0.6, "style-low": 0.6, "lightning-high": 1.0, "lightning-low": 1.0}
    assert seen["num_frames"] == 33 and seen["g2"] == 1.0
    assert seen["size"] == (seen["width"], seen["height"])
    video = next(e for e in events if e["type"] == "video")
    assert video["mime_type"] == "video/mp4" and video["seed"] == 5 and video["fps"] == 16
    assert base64.b64decode(video["data_b64"])[4:8] == b"ftyp"
    assert sum(1 for e in events if e["type"] == "progress") >= 4
    assert events[-1]["type"] == "done"

    # Missing start image is a clear, recoverable error.
    err = [e async for e in adapter.infer({"prompt": "x", "images": [], "params": {}})]
    assert err[0]["code"] == "MISSING_INPUT_IMAGE"


def test_llama_server_supports_video_probe(tmp_path: Path) -> None:
    from worker.cache_manager import llama_server_supports_video

    old = tmp_path / "old" / "llama-server"
    new = tmp_path / "new" / "llama-server"
    for exe, text in ((old, "--mmproj FILE"), (new, "--mmproj FILE\n--video-fps N  target video frame rate")):
        exe.parent.mkdir()
        exe.write_text(f"#!/bin/sh\necho '{text}'\n")
        exe.chmod(0o755)
    assert llama_server_supports_video(new) is True
    assert llama_server_supports_video(old) is False
    assert llama_server_supports_video(tmp_path / "missing") is False


async def test_llama_server_rebuilt_only_when_video_is_required_and_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from worker import cache_manager as cm

    drive_mount = tmp_path / "drive"
    (drive_mount / "MyDrive").mkdir(parents=True)
    mgr = CacheManager(
        drive_cache_root=drive_mount / "MyDrive" / "LumenBench",
        nvme_cache_root=tmp_path / "nvme",
        drive_mount_probe=drive_mount / "MyDrive",
        bin_nvme_root=tmp_path / "bin",
    )
    builds: list[Any] = []
    supports = {"v": False}

    def fake_build(nvme_bin_dir: Path, nvme_exe: Path, drive_bin_dir: Path | None) -> None:
        builds.append(drive_bin_dir)
        nvme_bin_dir.mkdir(parents=True, exist_ok=True)
        nvme_exe.write_text("#!/bin/sh\n")
        nvme_exe.chmod(0o755)

    monkeypatch.setattr(cm, "_build_llama_server_binary", fake_build)
    monkeypatch.setattr(cm, "llama_server_supports_video", lambda exe: supports["v"])
    msgs: list[str] = []

    async def cb(msg: str, prog: float | None = None) -> None:
        msgs.append(msg)

    # First run: nothing cached anywhere -> build, persisted to Drive.
    await mgr.ensure_llama_server_binary(cb)
    assert len(builds) == 1 and builds[0] is not None

    # Cached on VM without video: fine for text/image models...
    await mgr.ensure_llama_server_binary(cb)
    assert len(builds) == 1
    # ...but a video model forces a rebuild.
    await mgr.ensure_llama_server_binary(cb, require_video=True)
    assert len(builds) == 2
    assert any("no video support" in m for m in msgs)

    # Fresh VM restoring an old Drive copy also rebuilds for video; a video-capable copy does not.
    shutil.rmtree(tmp_path / "bin")
    drive_bin = drive_mount / "MyDrive" / "LumenBench"
    exe_dirs = list(drive_bin.rglob("llama-server"))
    if not exe_dirs:  # fake_build doesn't persist; simulate the Drive copy
        d = mgr._drive_bin_dir("llama-server-cu12x-qwen4")
        d.mkdir(parents=True)
        (d / "llama-server").write_text("#!/bin/sh\n")
    await mgr.ensure_llama_server_binary(cb, require_video=True)
    assert len(builds) == 3
    shutil.rmtree(tmp_path / "bin")
    supports["v"] = True
    await mgr.ensure_llama_server_binary(cb, require_video=True)
    assert len(builds) == 3


def _worker_app(tmp_path: Path):
    cache = CacheManager(
        drive_cache_root=tmp_path / "drive",
        nvme_cache_root=tmp_path / "nvme",
        drive_mount_probe=tmp_path / "no_drive",
        bin_nvme_root=tmp_path / "bin",
    )
    return create_worker_app(cache_mgr=cache)


async def test_worker_jobs_outlive_the_caller_and_replay(tmp_path: Path) -> None:
    app = _worker_app(tmp_path)
    state = app.state.worker_state
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://w") as client:
        await client.post("/models/load", json={"model_id": "m", "model_cfg": {"id": "m", "adapter": "mock_echo"}})

        # Nobody consumes the stream (the gateway went away): the job still runs to completion.
        job = state.start_job("chat", "m", "req-1", {"messages": [{"role": "user", "content": "hi"}], "params": {}})
        for _ in range(200):
            if job.done:
                break
            await asyncio.sleep(0.01)
        assert job.done

        replay = await client.get("/jobs/req-1/events")
        events = [json.loads(line) for line in replay.text.splitlines() if line.strip()]
        assert events[-1]["type"] == "done" and "hi" in events[-1]["text"]
        assert any(e["type"] == "token" for e in events)
        partial = await client.get("/jobs/req-1/events", params={"after": len(events) - 1})
        assert [json.loads(x)["type"] for x in partial.text.splitlines() if x.strip()] == ["done"]

        # Re-sending the same request_id attaches to the job instead of running it again.
        again = await client.post("/infer/chat", json={"model_id": "m", "request_id": "req-1", "messages": []})
        assert again.headers["x-job-id"] == "req-1"
        assert len(state.jobs) == 1

        health = (await client.get("/health")).json()
        assert health["jobs"][0]["id"] == "req-1" and health["jobs"][0]["done"] is True
        assert (await client.get("/jobs/nope/events")).status_code == 404


async def test_worker_load_is_idempotent_and_stage_reports_op(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from worker import server as worker_server

    app = _worker_app(tmp_path)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://w") as client:
        cfg = {"id": "m", "adapter": "mock_echo"}
        first = (await client.post("/models/load", json={"model_id": "m", "model_cfg": cfg})).json()
        again = (await client.post("/models/load", json={"model_id": "m", "model_cfg": cfg})).json()
        assert first["loaded"] and "already_loaded" not in first
        assert again.get("already_loaded") is True  # no unload + reload of the same model

        gate = asyncio.Event()

        class SlowStage:
            async def stage_assets(self, model_cfg, cache, cb, **kw):
                await cb("Copying from Drive: 1.0 / 18.0 GB", 0.4)
                await gate.wait()
                return tmp_path

        monkeypatch.setattr(worker_server, "create_adapter", lambda _id: SlowStage())
        staging = asyncio.create_task(client.post("/models/stage", json={"model_cfg": {"id": "big", "adapter": "x"}}))
        for _ in range(100):
            op = (await client.get("/health")).json()["op"]
            if op and op.get("message", "").startswith("Copying"):
                break
            await asyncio.sleep(0.01)
        assert op == {"kind": "stage", "model_id": "big", "message": "Copying from Drive: 1.0 / 18.0 GB", "progress": 0.4}
        gate.set()
        await staging
        assert (await client.get("/health")).json()["op"] is None


def test_lora_adapters_do_not_run_pipelines_under_inference_mode() -> None:
    """set_adapters() on weights moved under inference_mode fails on the next request."""
    adapters = Path(__file__).resolve().parents[1] / "adapters"
    offenders = [
        p.name
        for p in adapters.glob("*.py")
        if "set_adapters" in (src := p.read_text(encoding="utf-8")) and "torch.inference_mode(" in src
    ]
    assert offenders == []


def test_refresh_optional_package_flags_flips_stale_diffusers_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    """gguf installed after diffusers was imported must become visible to diffusers."""
    import sys
    import types

    from worker.package_flags import refresh_optional_package_flags

    installed = {"gguf": "0.19.0"}
    fake = types.ModuleType("diffusers.utils.import_utils")
    fake._is_package_available = lambda pkg, get_dist_name=False: (pkg in installed, installed.get(pkg, "N/A"))
    fake._gguf_available, fake._gguf_version = False, "N/A"  # stale: computed before the install
    fake._torchao_available, fake._torchao_version = False, "N/A"  # genuinely missing
    fake._torch_available = True
    monkeypatch.setitem(sys.modules, "diffusers.utils.import_utils", fake)

    assert refresh_optional_package_flags() == ["gguf"]
    assert fake._gguf_available is True and fake._gguf_version == "0.19.0"
    assert fake._torchao_available is False
