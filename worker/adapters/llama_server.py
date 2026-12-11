"""llama.cpp `llama-server` adapter supporting Qwen4-35B-A3B MoE + Engram CPU offload."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx

from worker.base import AdapterVRAMInfo, BaseModelAdapter, ProgressCallback, SystemRequirements


def resolve_gguf_paths(staged_dir: Path, source_cfg: dict[str, Any]) -> tuple[Path, Path | None]:
    """Locate the primary GGUF entry shard and optional multimodal mmproj file."""
    search_root = staged_dir / "base" if (staged_dir / "base").exists() else staged_dir

    entry_glob = source_cfg.get("entry_model_glob") or "*.gguf"
    entry_matches = sorted(
        p for p in search_root.rglob(entry_glob)
        if p.is_file() and "mmproj" not in p.name.lower()
    )
    if not entry_matches:
        fallback = sorted(
            p for p in search_root.rglob("*.gguf")
            if p.is_file() and "mmproj" not in p.name.lower()
        )
        if not fallback:
            raise FileNotFoundError(f"No GGUF model files found in {search_root}")
        entry_path = fallback[0]
    else:
        entry_path = entry_matches[0]

    mmproj_path: Path | None = None
    mmproj_glob = source_cfg.get("mmproj_glob")
    if mmproj_glob:
        mm_matches = sorted(p for p in search_root.rglob(mmproj_glob) if p.is_file())
        if mm_matches:
            mmproj_path = mm_matches[0]

    return entry_path, mmproj_path


def build_llama_server_command(
    *,
    binary_path: Path,
    model_path: Path,
    mmproj_path: Path | None,
    runtime_args: dict[str, Any],
    host: str = "127.0.0.1",
    port: int = 8189,
) -> list[str]:
    """Build deterministic `llama-server` CLI flags (including Qwen4 engram offload)."""
    cmd = [
        str(binary_path),
        "--model",
        str(model_path),
        "--host",
        host,
        "--port",
        str(port),
        "-ngl",
        str(runtime_args.get("n_gpu_layers", 99)),
        "--ctx-size",
        str(runtime_args.get("ctx_size", 32768)),
        "--load-mode",
        str(runtime_args.get("load_mode", "mmap")),
        "--lazy-mode",
        str(runtime_args.get("lazy_mode", "on")),
        "--flash-attn",
        str(runtime_args.get("flash_attn", "on")),
        "--threads",
        str(runtime_args.get("threads", 8)),
    ]
    override_tensor = runtime_args.get("override_tensor")
    if override_tensor:
        cmd.extend(["-ot", str(override_tensor)])
    if mmproj_path is not None:
        cmd.extend(["--mmproj", str(mmproj_path)])
    return cmd


class LlamaServerAdapter(BaseModelAdapter):
    adapter_id = "llama_server"

    def __init__(self, *, server_port: int = 8189) -> None:
        self.server_port = server_port
        self._bin_path: Path | None = None
        self._proc: asyncio.subprocess.Process | None = None
        self._model_id: str | None = None
        self._cancelled = False

    def system_requirements(self, model_cfg: dict[str, Any]) -> SystemRequirements:
        return SystemRequirements(
            python_packages=["httpx>=0.27.0"],
            needs_llama_server_bin=True,
            wheelhouse_key="llama_server",
        )

    async def stage_assets(
        self,
        model_cfg: dict[str, Any],
        cache_mgr: Any,
        progress_cb: ProgressCallback,
        *,
        use_drive_cache: bool = True,
        hf_token: str | None = None,
    ) -> Path:
        reqs = self.system_requirements(model_cfg)
        await cache_mgr.ensure_python_deps(
            reqs.wheelhouse_key,
            reqs.python_packages,
            progress_cb,
            use_drive_cache=use_drive_cache,
        )
        self._bin_path = await cache_mgr.ensure_llama_server_binary(
            progress_cb,
            use_drive_cache=use_drive_cache,
            require_video=bool((model_cfg.get("capabilities") or {}).get("supports_video_in")),
        )
        return await cache_mgr.stage_model(
            model_id=model_cfg["id"],
            source_cfg=model_cfg["source"],
            progress_cb=progress_cb,
            use_drive_cache=use_drive_cache,
            estimated_disk_gb=model_cfg.get("estimated_disk_gb"),
            hf_token=hf_token,
        )

    async def load(
        self,
        model_cfg: dict[str, Any],
        staged_dir: Path,
        progress_cb: ProgressCallback,
    ) -> None:
        await self.unload()
        if self._bin_path is None:
            self._bin_path = Path("/content/bin/llama-server/llama-server")
        if not self._bin_path.exists():
            raise FileNotFoundError(f"llama-server binary missing: {self._bin_path}")

        model_path, mmproj_path = resolve_gguf_paths(staged_dir, model_cfg.get("source") or {})
        runtime_args = model_cfg.get("runtime_args") or {}
        cmd = build_llama_server_command(
            binary_path=self._bin_path,
            model_path=model_path,
            mmproj_path=mmproj_path,
            runtime_args=runtime_args,
            host="127.0.0.1",
            port=self.server_port,
        )

        env = os.environ.copy()
        bin_dir = str(self._bin_path.parent)
        env["LD_LIBRARY_PATH"] = f"{bin_dir}:{env.get('LD_LIBRARY_PATH', '')}".strip(":")

        await progress_cb(f"Launching llama-server for {model_path.name}...", 0.5)
        self._proc = await asyncio.create_subprocess_exec(
            *cmd,
            env=env,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )

        health_url = f"http://127.0.0.1:{self.server_port}/health"
        deadline = asyncio.get_running_loop().time() + 240.0
        async with httpx.AsyncClient(timeout=2.0) as client:
            while asyncio.get_running_loop().time() < deadline:
                if self._proc.returncode is not None:
                    out = ""
                    if self._proc.stdout is not None:
                        out = (await self._proc.stdout.read(4096)).decode("utf-8", errors="replace")
                    raise RuntimeError(f"llama-server exited early ({self._proc.returncode}): {out}")
                try:
                    resp = await client.get(health_url)
                    if resp.status_code == 200:
                        self._model_id = model_cfg["id"]
                        await progress_cb("llama-server healthy and ready.", 1.0)
                        return
                except Exception:
                    pass
                await asyncio.sleep(0.5)

        await self.unload()
        raise TimeoutError("Timed out waiting for llama-server /health")

    async def infer(self, payload: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
        if self._proc is None or self._proc.returncode is not None:
            yield {"type": "error", "code": "NOT_LOADED", "message": "llama-server is not running.", "recoverable": True}
            return

        self._cancelled = False
        params = payload.get("params") or {}
        req_body: dict[str, Any] = {
            "messages": payload.get("messages") or [],
            "stream": True,
            "temperature": float(params.get("temperature", 0.7)),
            "top_p": float(params.get("top_p", 0.9)),
            "top_k": int(params.get("top_k", 40)),
            "repeat_penalty": float(params.get("repeat_penalty", 1.05)),
            "max_tokens": int(params.get("max_tokens", 2048)),
        }

        url = f"http://127.0.0.1:{self.server_port}/v1/chat/completions"
        full_text: list[str] = []
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=10.0)) as client:
                async with client.stream("POST", url, json=req_body) as resp:
                    if resp.status_code >= 400:
                        body = await resp.aread()
                        yield {
                            "type": "error",
                            "code": "LLAMA_SERVER_ERROR",
                            "message": body.decode("utf-8", errors="replace"),
                            "recoverable": True,
                        }
                        return
                    async for line in resp.aiter_lines():
                        if self._cancelled:
                            break
                        if not line or not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        chunk = json.loads(data_str)
                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        delta = (choices[0].get("delta") or {}).get("content")
                        if delta:
                            full_text.append(delta)
                            yield {"type": "token", "text": delta}
            yield {"type": "done", "text": "".join(full_text)}
        except Exception as exc:
            yield {
                "type": "error",
                "code": "LLAMA_STREAM_ERROR",
                "message": str(exc),
                "recoverable": True,
            }

    async def cancel(self) -> None:
        self._cancelled = True

    async def unload(self) -> None:
        if self._proc is not None:
            if self._proc.returncode is None:
                self._proc.terminate()
                try:
                    await asyncio.wait_for(self._proc.wait(), timeout=5.0)
                except asyncio.TimeoutError:
                    self._proc.kill()
                    await self._proc.wait()
            self._proc = None
        self._model_id = None

    def vram_usage(self) -> AdapterVRAMInfo:
        running = self._proc is not None and self._proc.returncode is None
        return AdapterVRAMInfo(
            loaded=running,
            vram_allocated_mb=0.0,
            vram_reserved_mb=0.0,
            process_pid=self._proc.pid if running and self._proc else None,
        )
