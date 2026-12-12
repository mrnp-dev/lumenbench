"""Read-only Hugging Face lookups: suggest a model config from a repo, and validate a config.

Only public metadata endpoints are used (no downloads of weights, no GPU, no compute units).
Matching mirrors the worker: `allow_patterns` are fnmatch'ed against repo paths (like
`snapshot_download`), GGUF/mmproj globs against file names (like `Path.rglob`).
"""

from __future__ import annotations

import fnmatch
import json
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx
from pydantic import ValidationError

from app.adapter_schemas import ADAPTERS
from app.hf_tasks import (
    DOMAIN_LABELS,
    PIPELINE_TASKS,
    RUNNERS,
    TASKS,
    default_task_for_modality,
    can_run_with,
    domain_of,
    suggest_tags,
    task_label,
)
from app.model_registry import ModelRegistry, RegistryValidationError, validate_gpu_policy
from app.schemas import ModelCreateRequest

HF = "https://huggingface.co"
GPU_VRAM_GB = {"T4": 15.0, "L4": 22.5}  # usable VRAM; G4 omitted (varies by shape)
GGUF_QUANT_RE = re.compile(r"(UD-)?(IQ\d_[A-Z]+|Q\d_K_[A-Z]+|Q\d_K|Q\d_\d|BF16|F16|F32)", re.IGNORECASE)
PREFERRED_QUANTS = ["Q4_K_M", "UD-Q4_K_XL", "Q4_K_S", "Q5_K_M", "IQ4_XS", "Q8_0"]


@dataclass
class RepoInfo:
    repo_id: str
    exists: bool
    gated: bool = False
    private: bool = False
    files: dict[str, int] = field(default_factory=dict)  # path -> bytes
    pipeline_tag: str | None = None
    library: str | None = None
    tags: list[str] = field(default_factory=list)
    error: str | None = None


class HFClient(Protocol):
    async def repo(self, repo_id: str, revision: str = "main") -> RepoInfo: ...
    async def json_file(self, repo_id: str, path: str, revision: str = "main") -> dict[str, Any] | None: ...


class HttpHFClient:
    """Hugging Face Hub metadata over HTTPS (token only used if configured)."""

    def __init__(self, token: str | None = None, timeout: float = 20.0) -> None:
        self._headers = {"Authorization": f"Bearer {token}"} if token else {}
        self._timeout = timeout

    async def repo(self, repo_id: str, revision: str = "main") -> RepoInfo:
        async with httpx.AsyncClient(timeout=self._timeout, headers=self._headers, follow_redirects=True) as c:
            meta = await c.get(f"{HF}/api/models/{repo_id}")
            if meta.status_code in (401, 404):
                return RepoInfo(repo_id, exists=False, error="Repository not found (or private).")
            if meta.status_code >= 400:
                return RepoInfo(repo_id, exists=False, error=f"Hugging Face returned HTTP {meta.status_code}.")
            m = meta.json()
            info = RepoInfo(
                repo_id,
                exists=True,
                gated=bool(m.get("gated")),
                private=bool(m.get("private")),
                pipeline_tag=m.get("pipeline_tag"),
                library=m.get("library_name"),
                tags=list(m.get("tags") or []),
            )
            url: str | None = f"{HF}/api/models/{repo_id}/tree/{revision}?recursive=true"
            while url:
                r = await c.get(url)
                if r.status_code >= 400:
                    info.error = f"Could not list files (HTTP {r.status_code})."
                    break
                for item in r.json():
                    if item.get("type") == "file":
                        size = item.get("size") or 0
                        lfs = item.get("lfs") or {}
                        info.files[item["path"]] = int(lfs.get("size") or size)
                url = r.links.get("next", {}).get("url")
            return info

    async def json_file(self, repo_id: str, path: str, revision: str = "main") -> dict[str, Any] | None:
        async with httpx.AsyncClient(timeout=self._timeout, headers=self._headers, follow_redirects=True) as c:
            r = await c.get(f"{HF}/{repo_id}/resolve/{revision}/{path}")
            if r.status_code >= 400:
                return None
            try:
                data = r.json()
            except json.JSONDecodeError:
                return None
            return data if isinstance(data, dict) else None


def _gb(n: int | float) -> float:
    return round(n / 1e9, 2)


def _match_paths(files: dict[str, int], patterns: list[str] | None) -> dict[str, int]:
    if not patterns:
        return dict(files)
    return {p: s for p, s in files.items() if any(fnmatch.fnmatch(p, pat) for pat in patterns)}


def _match_names(files: dict[str, int], glob: str, *, skip_mmproj: bool = False) -> list[str]:
    out = []
    for p in files:
        name = p.rsplit("/", 1)[-1]
        if skip_mmproj and "mmproj" in name.lower():
            continue
        if fnmatch.fnmatch(name, glob) or fnmatch.fnmatch(p, glob):
            out.append(p)
    return sorted(out)


def _slug(repo_id: str) -> str:
    base = repo_id.split("/")[-1].lower()
    return re.sub(r"[^a-z0-9]+", "-", base).strip("-")[:48] or "my-model"


# ── Categories ───────────────────────────────────────────────────────────────


def _category_info(info: RepoInfo) -> dict[str, Any]:
    """What Hugging Face says this repo is, and whether Lumen Bench has a runner for it."""
    task = info.pipeline_tag
    out: dict[str, Any] = {"library": info.library, "hf_tags": info.tags[:30]}
    if task:
        out.update(
            hf_task=task,
            hf_task_label=task_label(task),
            hf_domain=domain_of(task),
            hf_domain_label=DOMAIN_LABELS.get(domain_of(task) or "", None),
            runnable=task in RUNNERS,
        )
    return out


def _pick_task(info: RepoInfo, modality: str) -> str | None:
    """The Hub's category when this runner handles it, otherwise the runner's default."""
    if any(m == modality for _, m in RUNNERS.get(info.pipeline_tag or "", [])):
        return info.pipeline_tag
    return default_task_for_modality(modality)


def _tags_for(info: RepoInfo, task: str | None, *extra: str) -> list[str]:
    return suggest_tags(info.tags, info.library, task, list(extra))


def _runnable_labels() -> str:
    return ", ".join(task_label(t) for t in RUNNERS)


def _category_note(info: RepoInfo, reason: str) -> str:
    """Explain an unsupported repo in terms of its Hub category."""
    task = info.pipeline_tag
    if task in RUNNERS:
        return f"Hugging Face lists this as {task_label(task)}, which Lumen Bench runs, but {reason}"
    if task:
        dom = DOMAIN_LABELS.get(domain_of(task) or "", "")
        where = f" ({dom})" if dom else ""
        known = "" if task in TASKS else " (a category newer than this Lumen Bench release)"
        return (
            f"Hugging Face lists this as {task_label(task)}{where}{known}. Lumen Bench has no runner for that "
            f"category yet; it can run: {_runnable_labels()}."
        )
    return f"{reason[0].upper()}{reason[1:]}"


# ── Suggest a config from a repo ─────────────────────────────────────────────


async def inspect_repo(client: HFClient, repo_id: str, revision: str = "main") -> dict[str, Any]:
    repo_id = repo_id.strip().removeprefix(f"{HF}/").strip("/")
    info = await client.repo(repo_id, revision)
    result: dict[str, Any] = {"repo_id": repo_id, "exists": info.exists, "gated": info.gated, "notes": []}
    if not info.exists:
        result.update(kind="missing", notes=[info.error or "Repository not found."])
        return result
    if info.gated:
        result["notes"].append("This repo is gated: accept its terms on Hugging Face and set HF_TOKEN in .env.")
    result.update(_category_info(info))
    files = info.files
    total = sum(files.values())
    result["total_gb"] = _gb(total)
    ggufs = [p for p in files if p.lower().endswith(".gguf")]

    if "model_index.json" in files:
        index = await client.json_file(repo_id, "model_index.json", revision) or {}
        pipeline = str(index.get("_class_name") or "")
        result["pipeline"] = pipeline
        if pipeline.startswith("QwenImageEdit"):
            tcfg = await client.json_file(repo_id, "transformer/config.json", revision) or {}
            q = tcfg.get("quantization_config") or {}
            if (q.get("load_in_4bit") or q.get("_load_in_4bit")) and not q.get("llm_int8_skip_modules"):
                result["notes"].append(
                    "Warning: this checkpoint 4-bit-quantizes every layer; outputs are usually noisy. "
                    "Prefer a 4-bit repo that keeps sensitive layers in BF16 (llm_int8_skip_modules)."
                )
            result.update(kind="model", suggestion={
                "id": _slug(repo_id), "name": repo_id.split("/")[-1], "adapter": "qwen_image_edit",
                "modality": "image_edit", "gpu": "L4", "fallback_gpus": ["T4"],
                "task": _pick_task(info, "image_edit"),
                "tags": _tags_for(info, _pick_task(info, "image_edit"), "image-editing"),
                "quantization": "nf4" if q else None,
                "estimated_disk_gb": _gb(total), "estimated_vram_gb": round(min(_gb(total) * 1.1, 22.0), 1),
                "source": {"repo_id": repo_id, "revision": revision, "loras": []},
                "runtime_args": {"torch_dtype": "bfloat16", "enable_cpu_offload": False, "enable_vae_tiling": True},
                "defaults": dict(ADAPTERS["qwen_image_edit"]["default_params"]),
            })
            return result
        if pipeline.startswith("WanImageToVideo"):
            keep = ["model_index.json", "scheduler/*", "text_encoder/*", "tokenizer/*", "vae/*",
                    "transformer/config.json", "transformer_2/config.json"]
            result["notes"].append(
                "Wan 2.2's BF16 experts are too large for a 24 GB GPU: add a GGUF experts component "
                "(id `gguf`, e.g. QuantStack/Wan2.2-I2V-A14B-GGUF with one Q4/Q5 high+low pair). "
                "The Wan 2.2 I2V template sets this up."
            )
            result.update(kind="model", suggestion={
                "id": _slug(repo_id), "name": repo_id.split("/")[-1], "adapter": "wan_i2v",
                "modality": "image_to_video", "gpu": "L4", "fallback_gpus": [],
                "task": _pick_task(info, "image_to_video"),
                "tags": _tags_for(info, _pick_task(info, "image_to_video"), "video"),
                "estimated_disk_gb": _gb(sum(_match_paths(files, keep).values())),
                "source": {"repo_id": repo_id, "revision": revision, "allow_patterns": keep, "loras": [],
                           "components": []},
                "runtime_args": {"torch_dtype": "bfloat16", "enable_cpu_offload": True},
                "defaults": dict(ADAPTERS["wan_i2v"]["default_params"]),
            })
            return result
        result.update(kind="unsupported", notes=result["notes"] + [
            f"Diffusers pipeline `{pipeline or 'unknown'}` has no Lumen Bench adapter yet.",
            _category_note(info, f"its pipeline `{pipeline or 'unknown'}` has no adapter yet."),
        ])
        return result

    if ggufs:
        quants: dict[str, int] = {}
        for p in ggufs:
            name = p.rsplit("/", 1)[-1]
            if "mmproj" in name.lower():
                continue
            m = GGUF_QUANT_RE.search(name)
            if m:
                quants[m.group(0).upper()] = quants.get(m.group(0).upper(), 0) + files[p]
        chosen = next((q for q in PREFERRED_QUANTS if q in quants), None) or (min(quants, key=quants.get) if quants else None)
        entry_files = sorted(p for p in ggufs if chosen and chosen.lower() in p.lower() and "mmproj" not in p.lower())
        sharded = any(re.search(r"-0*1-of-\d+\.gguf$", p) for p in entry_files)
        entry_glob = (f"*{chosen}*-00001-of-*.gguf" if sharded else f"*{chosen}*.gguf") if chosen else "*.gguf"
        mmprojs = sorted(p for p in ggufs if "mmproj" in p.lower())
        mmproj = next((p for p in mmprojs if "bf16" in p.lower()), None) or next(
            (p for p in mmprojs if "f16" in p.lower()), None) or (mmprojs[0] if mmprojs else None)
        allow = [f"*{chosen}*.gguf"] if chosen else ["*.gguf"]
        if mmproj:
            allow.append(mmproj.rsplit("/", 1)[-1])
        size = sum(_match_paths(files, allow).values())
        result.update(kind="model", quantizations=sorted(quants), suggestion={
            "id": _slug(repo_id), "name": repo_id.split("/")[-1], "adapter": "llama_server",
            "modality": "multimodal_chat" if mmproj else "text_chat", "gpu": "L4", "fallback_gpus": ["T4"],
            "task": _pick_task(info, "multimodal_chat" if mmproj else "text_chat"),
            "tags": _tags_for(info, _pick_task(info, "multimodal_chat" if mmproj else "text_chat"), "gguf", *(["vision"] if mmproj else [])),
            "quantization": chosen, "estimated_disk_gb": _gb(size),
            "estimated_vram_gb": round(_gb(size) * 1.15 + 1.0, 1),
            "source": {"repo_id": repo_id, "revision": revision, "allow_patterns": allow,
                       "entry_model_glob": entry_glob, **({"mmproj_glob": "*mmproj*.gguf"} if mmproj else {})},
            "runtime_args": {"ctx_size": 32768, "n_gpu_layers": 99, "flash_attn": "on", "threads": 8},
            "defaults": dict(ADAPTERS["llama_server"]["default_params"]),
        })
        if len(quants) > 1:
            result["notes"].append(f"Picked {chosen}; other quantizations: {', '.join(sorted(q for q in quants if q != chosen))}.")
        return result

    safetensors = sorted(p for p in files if p.endswith(".safetensors"))
    is_lora = any("lora" in t.lower() for t in info.tags)
    if (
        "config.json" in files
        and info.pipeline_tag in PIPELINE_TASKS
        and not is_lora
        and (safetensors or any(p.endswith(".bin") for p in files))
    ):
        return await _suggest_pipeline(client, info, revision, result, total)
    # A small .safetensors repo is only assumed to be a LoRA when the Hub says so, or when it has no
    # category of its own that we'd otherwise explain (a 150 MB speech model is not a LoRA).
    looks_small = total < 3e9 and (info.pipeline_tag is None or info.pipeline_tag in RUNNERS)
    if safetensors and (any("lora" in t.lower() for t in info.tags) or looks_small):
        result.update(kind="lora", lora_files=safetensors, notes=result["notes"] + [
            "This looks like a LoRA: add it to an existing model's LoRAs (set the file if there are several)."
        ])
        return result

    note = _category_note(
        info,
        "this repo has no GGUF files or model_index.json (diffusers), so Lumen Bench can't run it directly."
        + (" Look for a '-GGUF' conversion of it." if info.pipeline_tag in RUNNERS else ""),
    )
    result.update(kind="unsupported", notes=result["notes"] + [
        "No model_index.json (diffusers) or GGUF files found; Lumen Bench can't run this repo directly.",
        *([note] if info.pipeline_tag else []),
    ])
    return result


async def _suggest_pipeline(
    client: HFClient, info: RepoInfo, revision: str, result: dict[str, Any], total: int
) -> dict[str, Any]:
    """A plain transformers repo in a category the generic pipeline runner handles."""
    files = info.files
    task = info.pipeline_tag or ""
    weights = "*.safetensors" if any(p.endswith(".safetensors") for p in files) else "*.bin"
    # Only patterns that match something: validation rejects a pattern that matches no file.
    allow = [pat for pat in ("*.json", "*.txt", "*.model", "*.tiktoken", weights)
             if any(fnmatch.fnmatch(p, pat) for p in files)]
    size = sum(_match_paths(files, allow).values())
    cfg = await client.json_file(info.repo_id, "config.json", revision) or {}
    if cfg.get("auto_map"):
        result["notes"].append(
            "This model ships its own Python code (auto_map). It won't load unless you turn on Trust remote code, "
            "which runs that code on your Colab VM; read the repo first."
        )
    if size > 14e9:
        result["notes"].append(
            f"At about {_gb(size)} GB this won't fit a 24 GB GPU in full precision. Turn on device_map (offloads "
            "to CPU, slower) or look for a GGUF or smaller version."
        )
    elif task == "text-generation" and size > 3e9:
        result["notes"].append("A GGUF conversion of this model (a '-GGUF' repo) usually loads faster and uses less memory.")
    spec = PIPELINE_TASKS[task]
    gen = task in {"text-generation", "summarization", "translation", "image-to-text", "image-text-to-text", "text-to-audio"}
    vram = round(_gb(size) * 1.2 + 1.0, 1)
    result.update(kind="model", suggestion={
        "id": _slug(info.repo_id), "name": info.repo_id.split("/")[-1], "adapter": "transformers_pipeline",
        "modality": "task_pipeline", "task": task,
        "tags": _tags_for(info, task, *(["transformers"] if not info.library else [])),
        "gpu": "T4" if vram <= 13 else "L4", "fallback_gpus": ["L4"] if vram <= 13 else ["T4"],
        "estimated_disk_gb": _gb(size), "estimated_vram_gb": vram,
        "source": {"repo_id": info.repo_id, "revision": revision, "allow_patterns": allow},
        "runtime_args": {"torch_dtype": "auto", "trust_remote_code": False, "device_map": size > 14e9},
        "defaults": {"max_new_tokens": 256} if gen else {},
    })
    if spec["inputs"]:
        result["notes"].append(f"Needs an attached {' and '.join(spec['inputs'])} file in each message.")
    return result


# ── Validate a config ────────────────────────────────────────────────────────


async def validate_config(
    config: dict[str, Any],
    registry: ModelRegistry,
    client: HFClient | None,
    *,
    editing_id: str | None = None,
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    files_report: list[dict[str, Any]] = []
    try:
        req = ModelCreateRequest.model_validate(config)
    except ValidationError as exc:
        for e in exc.errors():
            loc = ".".join(str(x) for x in e.get("loc", ()))
            errors.append(f"{loc}: {e.get('msg')}" if loc else str(e.get("msg")))
        return {"ok": False, "errors": errors, "warnings": warnings, "files": files_report}

    spec = ADAPTERS.get(req.adapter)
    if spec is None:
        errors.append(f"Unknown adapter '{req.adapter}'. Known: {', '.join(ADAPTERS)}.")
    elif req.modality not in spec["modalities"]:
        errors.append(f"Adapter {req.adapter} supports {', '.join(spec['modalities'])}, not {req.modality}.")
    if req.task:
        if req.task not in TASKS:
            warnings.append(f"Category '{req.task}' isn't one of Hugging Face's known categories (see /api/categories).")
        elif req.task not in RUNNERS:
            warnings.append(
                f"Lumen Bench has no runner for {task_label(req.task)} models yet; this model will use the "
                f"{req.adapter} runner, which is built for other tasks. Keep it as a tag instead."
            )
        elif not can_run_with(req.task, req.adapter):
            warnings.append(
                f"{task_label(req.task)} is normally run with the {' or '.join(a for a, _ in RUNNERS[req.task])} "
                f"model type, not {req.adapter}."
            )
    for g in [req.gpu, *req.fallback_gpus]:
        try:
            validate_gpu_policy(g, registry.policy)
        except RegistryValidationError as exc:
            errors.append(str(exc))
    if editing_id is None and registry.get_model(req.id) is not None:
        errors.append(f"A model with id '{req.id}' already exists.")
    if req.adapter == "llama_server" and not req.source.entry_model_glob:
        errors.append("Chat (llama.cpp) models need a model file glob (entry_model_glob).")
    vram = GPU_VRAM_GB.get(req.gpu)
    if vram and req.estimated_vram_gb and req.estimated_vram_gb > vram:
        warnings.append(f"Estimated {req.estimated_vram_gb} GB VRAM exceeds a {req.gpu} (~{vram} GB); enable CPU offload or pick a smaller quantization.")

    download = 0
    if client is not None and not errors:
        async def check(repo_id: str, revision: str, patterns: list[str] | None, what: str) -> dict[str, int]:
            info = await client.repo(repo_id, revision)
            if not info.exists:
                errors.append(f"{what}: {repo_id} not found ({info.error or 'check the name'}).")
                return {}
            if info.gated:
                warnings.append(f"{what}: {repo_id} is gated; accept its terms and set HF_TOKEN.")
            matched = _match_paths(info.files, patterns)
            for pat in patterns or []:
                if not any(fnmatch.fnmatch(p, pat) for p in info.files):
                    errors.append(f"{what}: pattern '{pat}' matches no file in {repo_id}.")
            files_report.append({"what": what, "repo_id": repo_id, "files": len(matched), "gb": _gb(sum(matched.values()))})
            return matched

        base = await check(req.source.repo_id, req.source.revision, req.source.allow_patterns, "Model")
        download += sum(base.values())
        if req.adapter == "llama_server" and base:
            if not _match_names(base, req.source.entry_model_glob or "*.gguf", skip_mmproj=True):
                errors.append(f"Model file glob '{req.source.entry_model_glob}' matches no downloaded GGUF.")
            if req.source.mmproj_glob and not _match_names(base, req.source.mmproj_glob):
                errors.append(f"mmproj glob '{req.source.mmproj_glob}' matches no downloaded file.")
        for lora in req.source.loras:
            files = await check(lora.repo_id, "main", [lora.weight_name] if lora.weight_name else None, f"LoRA {lora.id}")
            if files and not lora.weight_name and sum(p.endswith(".safetensors") for p in files) > 1:
                warnings.append(f"LoRA {lora.id}: several .safetensors files; set the file to load.")
            download += sum(v for p, v in files.items() if not lora.weight_name or p == lora.weight_name)
        for comp in req.source.components:
            download += sum((await check(comp.repo_id, comp.revision, comp.allow_patterns, f"Component {comp.id}")).values())
        if download and req.estimated_disk_gb and abs(_gb(download) - req.estimated_disk_gb) > max(2.0, 0.25 * _gb(download)):
            warnings.append(f"Download is about {_gb(download)} GB (estimate says {req.estimated_disk_gb} GB).")

    return {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "files": files_report,
        "download_gb": _gb(download) if download else None,
    }
