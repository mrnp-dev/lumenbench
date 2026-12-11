"""Two-Tier Google Drive (Cold Store) <-> Colab VM NVMe (Hot Cache) Manager."""

from __future__ import annotations

import asyncio
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from worker.base import ProgressCallback
from worker.package_flags import refresh_optional_package_flags


def source_fingerprint(source_cfg: dict[str, Any]) -> str:
    """Stable hash of everything that decides which weights get staged.

    Caches are keyed by model id, so without this a registry change of `repo_id`,
    `revision`, `allow_patterns` or LoRAs would silently keep serving the old weights.
    """
    loras = [
        {k: lora.get(k) for k in ("id", "repo_id", "revision", "weight_name")}
        for lora in (source_cfg.get("loras") or [])
    ]
    payload: dict[str, Any] = {
        "repo_id": source_cfg.get("repo_id"),
        "revision": source_cfg.get("revision", "main"),
        "allow_patterns": source_cfg.get("allow_patterns"),
        "loras": loras,
    }
    components = [
        {k: comp.get(k) for k in ("id", "repo_id", "revision", "allow_patterns")}
        for comp in (source_cfg.get("components") or [])
    ]
    if components:  # omitted when empty so existing fingerprints stay valid
        payload["components"] = components
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


# Bumped when the NVMe marker's guarantee changes. v2 = written only after a complete,
# atomically swapped-in copy (v1 markers could be copied in from Drive before the weights).
NVME_MARKER_VERSION = 2
_MARKER_FILES = (".staged_ok", ".cached_ok")


def _marker_matches(marker: Path, fingerprint: str, *, min_version: int = 0) -> bool:
    """True only for markers written with the same source fingerprint (legacy markers are stale)."""
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (
        isinstance(data, dict)
        and data.get("fingerprint") == fingerprint
        and int(data.get("v", 1)) >= min_version
    )


def _copy_tree_atomic(src: Path, dst: Path, marker_name: str, marker_text: str) -> None:
    """Copy `src` to `dst` via a private temp dir, then swap it in and write the marker last.

    Marker files inside `src` are never copied, so `dst` cannot look complete mid-copy, and
    concurrent copies never share a temp dir.
    """
    partial = dst.with_name(f"{dst.name}.partial-{uuid.uuid4().hex[:8]}")
    try:
        shutil.copytree(src, partial, ignore=shutil.ignore_patterns(*_MARKER_FILES))
        if dst.exists():
            shutil.rmtree(dst)
        partial.rename(dst)
    finally:
        if partial.exists():
            shutil.rmtree(partial, ignore_errors=True)
    (dst / marker_name).write_text(marker_text, encoding="utf-8")


async def _run_copy_with_progress(
    src: Path,
    dst: Path,
    marker_name: str,
    marker_text: str,
    progress_cb: ProgressCallback,
    label: str,
    *,
    start: float,
    end: float,
    interval_sec: float = 10.0,
) -> None:
    """Run `_copy_tree_atomic` in a thread, reporting copied GB every `interval_sec`."""
    total = max(1, await asyncio.to_thread(_dir_size_bytes, src))
    task = asyncio.create_task(asyncio.to_thread(_copy_tree_atomic, src, dst, marker_name, marker_text))
    parent = dst.parent
    while True:
        done, _ = await asyncio.wait({task}, timeout=interval_sec)
        if done:
            break
        copied = 0
        for partial in parent.glob(f"{dst.name}.partial-*"):
            copied = max(copied, await asyncio.to_thread(_dir_size_bytes, partial))
        frac = min(1.0, copied / total)
        await progress_cb(
            f"{label} {copied / 1e9:.1f} / {total / 1e9:.1f} GB ({frac:.0%})",
            start + (end - start) * frac,
        )
    task.result()


async def _run_with_size_progress(
    func: Callable[[], None],
    watch_dir: Path,
    expected_bytes: int | None,
    progress_cb: ProgressCallback,
    label: str,
    *,
    start: float,
    end: float,
    interval_sec: float = 10.0,
) -> None:
    """Run `func` in a thread, reporting how much has landed in `watch_dir` every `interval_sec`."""
    task = asyncio.create_task(asyncio.to_thread(func))
    while True:
        done, _ = await asyncio.wait({task}, timeout=interval_sec)
        if done:
            break
        got = await asyncio.to_thread(_dir_size_bytes, watch_dir)
        if expected_bytes:
            frac = min(0.99, got / expected_bytes)
            await progress_cb(
                f"{label} {got / 1e9:.1f} / ~{expected_bytes / 1e9:.1f} GB ({frac:.0%})",
                start + (end - start) * frac,
            )
        else:
            await progress_cb(f"{label} {got / 1e9:.1f} GB", start)
    task.result()


class CacheSecurityError(ValueError):
    """Raised on invalid model ID or path traversal outside allowed cache roots."""


def safe_subpath(root: Path, *parts: str) -> Path:
    """Resolve child path strictly inside `root`."""
    resolved_root = root.resolve()
    candidate = resolved_root
    for part in parts:
        if not part or part in (".", "..") or "/" in part or "\\" in part:
            raise CacheSecurityError(f"Invalid path segment: {part!r}")
        candidate = candidate / part
    resolved_target = candidate.resolve()
    try:
        resolved_target.relative_to(resolved_root)
    except ValueError as exc:
        raise CacheSecurityError(
            f"Path {resolved_target} escapes root {resolved_root}"
        ) from exc
    return resolved_target


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for item in path.rglob("*"):
        try:
            if item.is_file() and not item.is_symlink():
                total += item.stat().st_size
        except OSError:
            continue  # renamed/removed mid-scan (e.g. a `.incomplete` download finishing)
    return total


def _default_hf_download(
    repo_id: str,
    local_dir: Path,
    revision: str = "main",
    allow_patterns: list[str] | None = None,
    hf_token: str | None = None,
) -> Path:
    from huggingface_hub import snapshot_download

    local_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        revision=revision,
        allow_patterns=allow_patterns,
        local_dir=str(local_dir),
        token=hf_token or None,
    )
    return local_dir


class CacheManager:
    """Manages persistent Drive caching and fast VM NVMe staging."""

    def __init__(
        self,
        *,
        drive_cache_root: Path | None = None,
        nvme_cache_root: Path | None = None,
        drive_mount_probe: Path | None = None,
        bin_nvme_root: Path | None = None,
        hf_download_fn: Callable[..., Path] | None = None,
    ) -> None:
        self.drive_cache_root = (
            drive_cache_root
            or Path(os.environ.get("DRIVE_CACHE_ROOT", "/content/drive/MyDrive/LumenBench"))
        )
        self.nvme_cache_root = (
            nvme_cache_root
            or Path(os.environ.get("NVME_CACHE_ROOT", "/content/active_models"))
        )
        self.drive_mount_probe = drive_mount_probe or Path("/content/drive/MyDrive")
        self.bin_nvme_root = bin_nvme_root or Path("/content/bin")
        self._hf_download = hf_download_fn or _default_hf_download
        self._stage_locks: dict[str, asyncio.Lock] = {}

    def _ensure_nvme_dirs(self) -> None:
        self.nvme_cache_root.mkdir(parents=True, exist_ok=True)
        self.bin_nvme_root.mkdir(parents=True, exist_ok=True)

    def is_drive_mounted(self) -> bool:
        return self.drive_mount_probe.exists() and self.drive_mount_probe.is_dir()

    def _drive_models_dir(self) -> Path:
        return self.drive_cache_root / "models"

    def _drive_wheels_dir(self, wheelhouse_key: str) -> Path:
        py_tag = f"py{sys.version_info.major}{sys.version_info.minor}"
        return self.drive_cache_root / "wheels" / py_tag / wheelhouse_key

    def _drive_bin_dir(self, key: str = "llama-server-cu12x-qwen4") -> Path:
        return self.drive_cache_root / "bin" / key

    def model_nvme_dir(self, model_id: str) -> Path:
        return safe_subpath(self.nvme_cache_root, model_id)

    def model_drive_dir(self, model_id: str) -> Path:
        return safe_subpath(self._drive_models_dir(), model_id)

    @staticmethod
    def _version_at_least(installed: str, required: str) -> bool:
        try:
            from packaging.version import Version

            return Version(installed) >= Version(required)
        except Exception:
            def _num_parts(v: str) -> tuple[int, ...]:
                parts: list[int] = []
                for chunk in v.split("."):
                    digits = ""
                    for ch in chunk:
                        if ch.isdigit():
                            digits += ch
                        else:
                            break
                    if not digits:
                        break
                    parts.append(int(digits))
                return tuple(parts)

            return _num_parts(installed) >= _num_parts(required)

    @classmethod
    def _packages_satisfied(cls, packages: list[str]) -> bool:
        mod_map = {
            "pillow": "PIL",
            "huggingface_hub": "huggingface_hub",
            "python-multipart": "multipart",
        }
        for spec in packages:
            min_ver: str | None = None
            if ">=" in spec:
                pkg_name, min_ver = [s.strip() for s in spec.split(">=", 1)]
            else:
                pkg_name = spec.split("==")[0].split("<")[0].strip()

            mod_name = mod_map.get(pkg_name.lower(), pkg_name.replace("-", "_"))
            if importlib.util.find_spec(mod_name) is None:
                return False

            if min_ver is not None:
                try:
                    installed_ver = importlib.metadata.version(pkg_name)
                except importlib.metadata.PackageNotFoundError:
                    return False
                if not cls._version_at_least(installed_ver, min_ver):
                    return False
        return True

    async def ensure_python_deps(
        self,
        wheelhouse_key: str,
        packages: list[str],
        progress_cb: ProgressCallback,
        *,
        use_drive_cache: bool = True,
    ) -> None:
        if not packages or self._packages_satisfied(packages):
            return

        def _install_sync() -> str:
            wheel_dir = self._drive_wheels_dir(wheelhouse_key)
            has_uv = shutil.which("uv") is not None
            installer = ["uv", "pip", "install", "--system", "-q"] if has_uv else [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
            ]

            if use_drive_cache and self.is_drive_mounted() and wheel_dir.exists() and any(wheel_dir.glob("*.whl")):
                try:
                    subprocess.run(
                        [*installer, "--no-index", "--find-links", str(wheel_dir), *packages],
                        check=True,
                    )
                    return f"Restored {wheelhouse_key} wheels from Google Drive."
                except subprocess.CalledProcessError:
                    pass

            if use_drive_cache and self.is_drive_mounted():
                wheel_dir.mkdir(parents=True, exist_ok=True)
                subprocess.run(
                    [sys.executable, "-m", "pip", "download", "-q", "-d", str(wheel_dir), *packages],
                    check=False,
                )

            subprocess.run([*installer, *packages], check=True)
            return f"Installed {wheelhouse_key} Python packages."

        await progress_cb(f"Preparing Python runtime packages ({wheelhouse_key})...", 0.1)
        msg = await asyncio.to_thread(_install_sync)
        refreshed = refresh_optional_package_flags()
        if refreshed:
            msg += f" Enabled in already-imported libraries: {', '.join(sorted(set(refreshed)))}."
        await progress_cb(msg, 0.25)

    async def ensure_llama_server_binary(
        self,
        progress_cb: ProgressCallback,
        *,
        use_drive_cache: bool = True,
        require_video: bool = False,
    ) -> Path:
        """Return a CUDA llama-server, restoring it from Drive or building it.

        With `require_video`, a cached binary that predates llama.cpp video input (no
        `--video-fps` in `--help`) is rebuilt from current llama.cpp and re-cached to Drive.
        """
        self._ensure_nvme_dirs()
        nvme_bin_dir = self.bin_nvme_root / "llama-server"
        nvme_exe = nvme_bin_dir / "llama-server"
        drive_bin_dir = self._drive_bin_dir("llama-server-cu12x-qwen4")
        drive_exe = drive_bin_dir / "llama-server"

        async def _usable(exe: Path, where: str) -> bool:
            if not require_video or await asyncio.to_thread(llama_server_supports_video, exe):
                return True
            await progress_cb(
                f"Cached llama-server ({where}) has no video support; rebuilding from current llama.cpp "
                "(one-time, ~10-20 min, then cached to Google Drive)...",
                0.2,
            )
            return False

        if nvme_exe.exists() and os.access(nvme_exe, os.X_OK):
            if await _usable(nvme_exe, "VM"):
                return nvme_exe
            shutil.rmtree(nvme_bin_dir, ignore_errors=True)
        elif use_drive_cache and self.is_drive_mounted() and drive_exe.exists():
            await progress_cb("Restoring prebuilt llama-server CUDA binary from Google Drive...", 0.2)

            def _restore_bin() -> None:
                if nvme_bin_dir.exists():
                    shutil.rmtree(nvme_bin_dir)
                shutil.copytree(drive_bin_dir, nvme_bin_dir)
                os.chmod(nvme_exe, 0o755)

            await asyncio.to_thread(_restore_bin)
            if await _usable(nvme_exe, "Google Drive"):
                return nvme_exe
            shutil.rmtree(nvme_bin_dir, ignore_errors=True)
        else:
            await progress_cb(
                "First-time setup: building llama-server with CUDA (will be cached to Google Drive)...",
                0.2,
            )

        persist = use_drive_cache and self.is_drive_mounted()
        await asyncio.to_thread(
            _build_llama_server_binary, nvme_bin_dir, nvme_exe, drive_bin_dir if persist else None
        )
        await progress_cb("llama-server CUDA binary ready and cached.", 0.45)
        return nvme_exe

    async def stage_model(
        self,
        model_id: str,
        source_cfg: dict[str, Any],
        progress_cb: ProgressCallback,
        *,
        use_drive_cache: bool = True,
        estimated_disk_gb: float | None = None,
        hf_token: str | None = None,
    ) -> Path:
        lock = self._stage_locks.setdefault(model_id, asyncio.Lock())
        if lock.locked():
            await progress_cb(f"{model_id} is already being staged; waiting for it to finish...", 0.35)
        async with lock:
            return await self._stage_model_locked(
                model_id,
                source_cfg,
                progress_cb,
                use_drive_cache=use_drive_cache,
                estimated_disk_gb=estimated_disk_gb,
                hf_token=hf_token,
            )

    async def _stage_model_locked(
        self,
        model_id: str,
        source_cfg: dict[str, Any],
        progress_cb: ProgressCallback,
        *,
        use_drive_cache: bool,
        estimated_disk_gb: float | None,
        hf_token: str | None,
    ) -> Path:
        self._ensure_nvme_dirs()
        nvme_dir = self.model_nvme_dir(model_id)
        nvme_marker = nvme_dir / ".staged_ok"
        fingerprint = source_fingerprint(source_cfg)
        marker_text = json.dumps({"repo_id": source_cfg.get("repo_id"), "fingerprint": fingerprint}) + "\n"
        nvme_marker_text = (
            json.dumps(
                {
                    "repo_id": source_cfg.get("repo_id"),
                    "fingerprint": fingerprint,
                    "v": NVME_MARKER_VERSION,
                }
            )
            + "\n"
        )
        if _marker_matches(nvme_marker, fingerprint, min_version=NVME_MARKER_VERSION):
            await progress_cb(f"{model_id} already staged on VM NVMe (0 downloads).", 0.95)
            return nvme_dir

        drive_dir = self.model_drive_dir(model_id)
        drive_marker = drive_dir / ".cached_ok"

        if nvme_marker.exists():
            await progress_cb(
                f"{model_id} NVMe copy is incomplete or from a different source; re-staging.", 0.35
            )
        drive_usable = use_drive_cache and self.is_drive_mounted()
        drive_stale = drive_marker.exists() and not _marker_matches(drive_marker, fingerprint)
        drive_fresh = drive_usable and _marker_matches(drive_marker, fingerprint)
        if drive_usable and drive_stale:
            await progress_cb(
                f"{model_id} Google Drive cache is from a different source; refreshing from Hugging Face.",
                0.35,
            )

        # Hugging Face first: on a Colab L4 it measured ~4x faster than copying the same
        # weights off the Drive mount (~200 vs ~50 MB/s). The Drive cache is the fallback
        # for when Hugging Face fails (outage, rate limit, repo removed or made private).
        repo_id = source_cfg["repo_id"]
        await progress_cb(f"Downloading {model_id} from Hugging Face to VM NVMe...", 0.4)
        try:
            await _run_with_size_progress(
                lambda: self._fetch_from_hf(source_cfg, nvme_dir, nvme_marker, nvme_marker_text, hf_token),
                nvme_dir,
                int(estimated_disk_gb * 1e9) if estimated_disk_gb else None,
                progress_cb,
                f"Downloading {model_id} from Hugging Face:",
                start=0.4,
                end=0.84,
            )
        except Exception as exc:
            if not drive_fresh:
                raise
            await progress_cb(
                f"Hugging Face download of {repo_id} failed ({exc}); "
                f"copying {model_id} from Google Drive cache instead...",
                0.4,
            )
            await _run_copy_with_progress(
                drive_dir,
                nvme_dir,
                ".staged_ok",
                nvme_marker_text,
                progress_cb,
                f"Copying {model_id} from Google Drive:",
                start=0.4,
                end=0.94,
            )
            await progress_cb(f"Staged {model_id} from Google Drive to VM NVMe.", 0.95)
            return nvme_dir

        # Keep the Drive copy as a fallback, but only write it when it is missing or stale:
        # re-saving tens of GB on every load would cost far more than the download saved.
        if drive_usable and not drive_fresh:
            needed_bytes = _dir_size_bytes(nvme_dir)
            if estimated_disk_gb:
                needed_bytes = max(needed_bytes, int(estimated_disk_gb * (1024**3) * 0.25))
            usage = shutil.disk_usage(self.drive_mount_probe)
            if usage.free > needed_bytes + 1_000_000_000:
                await progress_cb(f"Saving {model_id} to Google Drive as a fallback copy...", 0.85)
                drive_dir.parent.mkdir(parents=True, exist_ok=True)
                await _run_copy_with_progress(
                    nvme_dir,
                    drive_dir,
                    ".cached_ok",
                    marker_text,
                    progress_cb,
                    f"Saving {model_id} to Google Drive:",
                    start=0.85,
                    end=0.94,
                    interval_sec=30.0,
                )
            else:
                await progress_cb(
                    "Warning: Google Drive free space is low; keeping model on ephemeral VM NVMe only.",
                    0.9,
                )

        await progress_cb(f"Staged {model_id} on VM NVMe.", 0.95)
        return nvme_dir

    def _fetch_from_hf(
        self,
        source_cfg: dict[str, Any],
        nvme_dir: Path,
        nvme_marker: Path,
        nvme_marker_text: str,
        hf_token: str | None,
    ) -> None:
        """Download base repo, LoRAs and components into `nvme_dir`; write the marker last."""
        if nvme_dir.exists():
            shutil.rmtree(nvme_dir)
        self._hf_download(
            repo_id=source_cfg["repo_id"],
            local_dir=nvme_dir / "base",
            revision=source_cfg.get("revision", "main"),
            allow_patterns=source_cfg.get("allow_patterns"),
            hf_token=hf_token,
        )
        for idx, lora in enumerate(source_cfg.get("loras") or []):
            lora_id = lora.get("id") or f"lora_{idx}"
            lora_dir = safe_subpath(nvme_dir / "loras", lora_id)
            patterns = [lora["weight_name"]] if lora.get("weight_name") else None
            self._hf_download(
                repo_id=lora["repo_id"],
                local_dir=lora_dir,
                revision=lora.get("revision", "main"),
                allow_patterns=patterns,
                hf_token=hf_token,
            )
        for comp in source_cfg.get("components") or []:
            comp_dir = safe_subpath(nvme_dir / "components", comp["id"])
            self._hf_download(
                repo_id=comp["repo_id"],
                local_dir=comp_dir,
                revision=comp.get("revision", "main"),
                allow_patterns=comp.get("allow_patterns"),
                hf_token=hf_token,
            )
        nvme_marker.write_text(nvme_marker_text, encoding="utf-8")

    def get_cache_status(self) -> dict[str, Any]:
        drive_mounted = self.is_drive_mounted()
        drive_free_gb = None
        drive_total_gb = None
        if drive_mounted:
            du = shutil.disk_usage(self.drive_mount_probe)
            drive_free_gb = round(du.free / (1024**3), 2)
            drive_total_gb = round(du.total / (1024**3), 2)

        nvme_free_gb = None
        if self.nvme_cache_root.exists():
            nvme_du = shutil.disk_usage(self.nvme_cache_root)
            nvme_free_gb = round(nvme_du.free / (1024**3), 2)

        model_ids: set[str] = set()
        if self.nvme_cache_root.exists():
            model_ids.update(p.name for p in self.nvme_cache_root.iterdir() if p.is_dir())
        if drive_mounted and self._drive_models_dir().exists():
            model_ids.update(p.name for p in self._drive_models_dir().iterdir() if p.is_dir())

        models = []
        for mid in sorted(model_ids):
            ndir = self.nvme_cache_root / mid
            ddir = self._drive_models_dir() / mid
            models.append(
                {
                    "model_id": mid,
                    "drive_bytes": _dir_size_bytes(ddir) if drive_mounted and ddir.exists() else 0,
                    "nvme_bytes": _dir_size_bytes(ndir) if ndir.exists() else 0,
                    "drive_cached": bool(drive_mounted and (ddir / ".cached_ok").exists()),
                    "nvme_staged": bool((ndir / ".staged_ok").exists()),
                }
            )

        wheelhouses: list[str] = []
        wheels_root = self.drive_cache_root / "wheels"
        if drive_mounted and wheels_root.exists():
            wheelhouses = [str(p.relative_to(wheels_root)) for p in wheels_root.glob("*/*") if p.is_dir()]

        binaries: list[str] = []
        bin_root = self.drive_cache_root / "bin"
        if drive_mounted and bin_root.exists():
            binaries = [p.name for p in bin_root.iterdir() if p.is_dir()]

        return {
            "available": True,
            "drive_mounted": drive_mounted,
            "drive_free_gb": drive_free_gb,
            "drive_total_gb": drive_total_gb,
            "nvme_free_gb": nvme_free_gb,
            "models": models,
            "wheelhouses": sorted(wheelhouses),
            "binaries": sorted(binaries),
        }

    def delete_drive_model(self, model_id: str) -> bool:
        if not self.is_drive_mounted():
            return False
        ddir = self.model_drive_dir(model_id)
        if ddir.exists():
            shutil.rmtree(ddir)
            return True
        return False


def llama_server_supports_video(exe: Path) -> bool:
    """True when this llama-server build accepts video input (it then lists `--video-fps`)."""
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{exe.parent}:{env.get('LD_LIBRARY_PATH', '')}".strip(":")
    try:
        out = subprocess.run([str(exe), "--help"], capture_output=True, text=True, timeout=60, env=env)
    except (OSError, subprocess.SubprocessError):
        return False
    return "--video-fps" in (out.stdout + out.stderr)


def _build_llama_server_binary(nvme_bin_dir: Path, nvme_exe: Path, drive_bin_dir: Path | None) -> None:
    """Clone current llama.cpp and build llama-server with CUDA and video input enabled."""
    build_src = Path("/tmp/llama_cpp_src")
    if build_src.exists():
        shutil.rmtree(build_src)
    subprocess.run(
        ["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(build_src)],
        check=True,
    )
    build_dir = build_src / "build"
    subprocess.run(
        [
            "cmake",
            "-B",
            str(build_dir),
            "-S",
            str(build_src),
            "-DGGML_CUDA=ON",
            "-DLLAMA_CURL=OFF",
            # Video input decodes with the ffmpeg binary at runtime; both flags must be on.
            "-DMTMD_VIDEO=ON",
            "-DLLAMA_SUBPROCESS=ON",
        ],
        check=True,
    )
    subprocess.run(
        ["cmake", "--build", str(build_dir), "--target", "llama-server", "-j", str(max(2, os.cpu_count() or 2))],
        check=True,
    )
    if nvme_bin_dir.exists():
        shutil.rmtree(nvme_bin_dir)
    nvme_bin_dir.mkdir(parents=True, exist_ok=True)
    built_bin = build_dir / "bin" / "llama-server"
    if not built_bin.exists():
        raise FileNotFoundError("Compiled llama-server binary not found under build/bin")
    shutil.copy2(built_bin, nvme_exe)
    os.chmod(nvme_exe, 0o755)
    for so_file in (build_dir / "bin").glob("*.so*"):
        shutil.copy2(so_file, nvme_bin_dir / so_file.name)
    if drive_bin_dir is not None:
        if drive_bin_dir.exists():
            shutil.rmtree(drive_bin_dir)
        drive_bin_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(nvme_bin_dir, drive_bin_dir)
    shutil.rmtree(build_src, ignore_errors=True)
