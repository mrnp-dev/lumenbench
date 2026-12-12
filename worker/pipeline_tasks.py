"""Task handlers for the generic `transformers_pipeline` adapter.

Each supported Hugging Face category knows (a) what it needs as input, (b) how to call a
`transformers.pipeline(...)` for it, and (c) how to turn the pipeline's output into what Lumen Bench shows:
Markdown text, plus images (annotated detections, depth maps) and audio (speech, music).

This module has no torch/transformers imports so it can be unit-tested with fake pipelines. Keep
`TASKS` in step with `RUNNERS` in `backend/app/hf_tasks.py` (a backend test checks that they agree).
"""

from __future__ import annotations

import io
import wave
from dataclasses import dataclass, field
from typing import Any


class TaskInputError(ValueError):
    """The request is missing something this task needs (an image, labels, ...)."""


@dataclass(frozen=True)
class TaskSpec:
    pipeline: str  # transformers.pipeline() task name
    inputs: tuple[str, ...] = ()  # attachments required: "image" and/or "audio"
    needs_prompt: bool = True  # False when the attachment alone is enough (e.g. speech recognition)
    outputs: tuple[str, ...] = ("text",)
    generation: bool = False  # accepts generate() options such as max_new_tokens
    hint: str = ""  # shown to the user as the message box placeholder


TASKS: dict[str, TaskSpec] = {
    "text-generation": TaskSpec("text-generation", generation=True, hint="Write a prompt"),
    "summarization": TaskSpec("summarization", generation=True, hint="Paste the text to summarize"),
    "translation": TaskSpec("translation", generation=True, hint="Text to translate"),
    "fill-mask": TaskSpec("fill-mask", hint="Text containing the model's mask token, e.g. Paris is the [MASK] of France"),
    "text-classification": TaskSpec("text-classification", hint="Text to classify"),
    "token-classification": TaskSpec("token-classification", hint="Text to tag (names, places, ...)"),
    "zero-shot-classification": TaskSpec(
        "zero-shot-classification", hint='Text to classify; set candidate_labels in Pipeline options, e.g. ["sports", "politics"]'
    ),
    "question-answering": TaskSpec("question-answering", hint='The question; set "context" in Pipeline options'),
    "feature-extraction": TaskSpec("feature-extraction", hint="Text to embed"),
    "sentence-similarity": TaskSpec(
        "feature-extraction", hint="One sentence per line: the first is compared with each of the others"
    ),
    "text-to-speech": TaskSpec("text-to-speech", outputs=("audio",), hint="Text to speak"),
    "text-to-audio": TaskSpec("text-to-audio", outputs=("audio",), generation=True, hint="Describe the audio, or give the text to speak"),
    "automatic-speech-recognition": TaskSpec(
        "automatic-speech-recognition", inputs=("audio",), needs_prompt=False, hint="Attach an audio file to transcribe"
    ),
    "audio-classification": TaskSpec("audio-classification", inputs=("audio",), needs_prompt=False, hint="Attach an audio file"),
    "image-classification": TaskSpec("image-classification", inputs=("image",), needs_prompt=False, hint="Attach an image"),
    "object-detection": TaskSpec("object-detection", inputs=("image",), needs_prompt=False, outputs=("text", "image"), hint="Attach an image"),
    "image-segmentation": TaskSpec("image-segmentation", inputs=("image",), needs_prompt=False, outputs=("text", "image"), hint="Attach an image"),
    "depth-estimation": TaskSpec("depth-estimation", inputs=("image",), needs_prompt=False, outputs=("image",), hint="Attach an image"),
    "image-to-text": TaskSpec("image-to-text", inputs=("image",), needs_prompt=False, generation=True, hint="Attach an image to caption"),
    "zero-shot-image-classification": TaskSpec(
        "zero-shot-image-classification", inputs=("image",), needs_prompt=False, hint='Attach an image; set candidate_labels in Pipeline options'
    ),
    "zero-shot-object-detection": TaskSpec(
        "zero-shot-object-detection", inputs=("image",), needs_prompt=False, outputs=("text", "image"),
        hint='Attach an image; set candidate_labels in Pipeline options',
    ),
    "visual-question-answering": TaskSpec("visual-question-answering", inputs=("image",), hint="Attach an image and ask a question"),
    "document-question-answering": TaskSpec("document-question-answering", inputs=("image",), hint="Attach a document image and ask a question"),
    "image-feature-extraction": TaskSpec("image-feature-extraction", inputs=("image",), needs_prompt=False, hint="Attach an image to embed"),
    "image-text-to-text": TaskSpec("image-text-to-text", inputs=("image",), generation=True, hint="Attach an image and ask about it"),
}

# Options every generate()-based task accepts straight from the request params.
_GENERATION_KEYS = ("max_new_tokens", "temperature", "top_p", "top_k", "do_sample", "repetition_penalty", "num_beams")


@dataclass
class Formatted:
    text: str = ""
    images: list[Any] = field(default_factory=list)  # PIL images
    audio: list[tuple[Any, int]] = field(default_factory=list)  # (samples, sampling_rate)


def parse_labels(value: Any) -> list[str]:
    if isinstance(value, str):
        value = value.split(",")
    labels = [str(v).strip() for v in (value or []) if str(v).strip()]
    return labels


def _need_labels(params: dict[str, Any]) -> list[str]:
    labels = parse_labels(params.get("candidate_labels"))
    if not labels:
        raise TaskInputError(
            'This task needs candidate_labels. Add them in Pipeline options, e.g. {"candidate_labels": ["cat", "dog"]}.'
        )
    return labels


def _gen_kwargs(spec: TaskSpec, params: dict[str, Any]) -> dict[str, Any]:
    if not spec.generation:
        return {}
    return {k: params[k] for k in _GENERATION_KEYS if params.get(k) is not None}


def build_call(
    task: str,
    prompt: str,
    images: list[Any],
    audio: list[bytes],
    params: dict[str, Any],
    history: list[dict[str, str]] | None = None,
    has_chat_template: bool = False,
) -> tuple[list[Any], dict[str, Any]]:
    """Positional and keyword arguments for `pipe(*args, **kwargs)`."""
    spec = TASKS[task]
    if "audio" in spec.inputs and not audio:
        raise TaskInputError("Attach an audio file for this model.")
    if "image" in spec.inputs and not images:
        raise TaskInputError("Attach an image for this model.")
    if spec.needs_prompt and not prompt.strip():
        raise TaskInputError("Type something for this model to work on.")
    kw: dict[str, Any] = _gen_kwargs(spec, params)
    extra = params.get("pipeline_kwargs")
    if isinstance(extra, dict):
        kw.update(extra)

    if task == "text-generation":
        kw.setdefault("return_full_text", False)
        if has_chat_template and history:
            return [history], kw
        return [prompt], kw
    if task in ("summarization", "translation"):
        for k in ("src_lang", "tgt_lang"):
            if params.get(k):
                kw[k] = params[k]
        return [prompt], kw
    if task == "fill-mask":
        if params.get("top_k") is not None:
            kw["top_k"] = params["top_k"]
        return [prompt], kw
    if task == "text-classification":
        kw["top_k"] = params.get("top_k") or 5
        return [prompt], kw
    if task == "token-classification":
        kw.setdefault("aggregation_strategy", "simple")
        return [prompt], kw
    if task == "zero-shot-classification":
        kw["candidate_labels"] = _need_labels(params)
        if params.get("multi_label") is not None:
            kw["multi_label"] = bool(params["multi_label"])
        return [prompt], kw
    if task == "question-answering":
        context = str(params.get("context") or "").strip()
        if not context:
            raise TaskInputError('Question answering needs a context passage. Add {"context": "..."} in Pipeline options.')
        return [], {"question": prompt, "context": context, **kw}
    if task == "feature-extraction":
        return [prompt], kw
    if task == "sentence-similarity":
        lines = [ln.strip() for ln in prompt.splitlines() if ln.strip()]
        return [lines], kw
    if task in ("text-to-speech", "text-to-audio"):
        if isinstance(params.get("forward_params"), dict):
            kw["forward_params"] = params["forward_params"]
        return [prompt], kw
    if task == "automatic-speech-recognition":
        if params.get("return_timestamps"):
            kw["return_timestamps"] = params["return_timestamps"]
        gen: dict[str, Any] = {}
        if params.get("language"):
            gen["language"] = params["language"]
        if params.get("task_mode"):  # "transcribe" or "translate" (Whisper)
            gen["task"] = params["task_mode"]
        if gen:
            kw["generate_kwargs"] = gen
        return [audio[0]], kw
    if task == "audio-classification":
        kw["top_k"] = params.get("top_k") or 5
        return [audio[0]], kw
    if task == "image-classification":
        kw["top_k"] = params.get("top_k") or 5
        return [images[0]], kw
    if task in ("object-detection", "image-segmentation"):
        if params.get("threshold") is not None:
            kw["threshold"] = params["threshold"]
        return [images[0]], kw
    if task == "depth-estimation":
        return [images[0]], kw
    if task == "image-to-text":
        return [images[0]], kw
    if task == "zero-shot-image-classification":
        kw["candidate_labels"] = _need_labels(params)
        return [images[0]], kw
    if task == "zero-shot-object-detection":
        kw["candidate_labels"] = _need_labels(params)
        if params.get("threshold") is not None:
            kw["threshold"] = params["threshold"]
        return [images[0]], kw
    if task in ("visual-question-answering", "document-question-answering"):
        return [], {"image": images[0], "question": prompt, **kw}
    if task == "image-feature-extraction":
        return [images[0]], kw
    if task == "image-text-to-text":
        kw.setdefault("return_full_text", False)
        content = [{"type": "image", "image": img} for img in images] + [{"type": "text", "text": prompt}]
        return [], {"text": [{"role": "user", "content": content}], **kw}
    raise KeyError(task)  # pragma: no cover  (guarded by TASKS)


# ── Formatting results ───────────────────────────────────────────────────────


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    if not rows:
        return "_No results._"
    head = "| " + " | ".join(headers) + " |\n| " + " | ".join("---" for _ in headers) + " |\n"
    return head + "\n".join("| " + " | ".join(str(c).replace("|", "\\|") for c in row) + " |" for row in rows)


def _pct(score: Any) -> str:
    try:
        return f"{float(score) * 100:.1f}%"
    except (TypeError, ValueError):
        return str(score)


def _first(raw: Any) -> Any:
    return raw[0] if isinstance(raw, list) and raw else raw


def _label_table(items: list[dict[str, Any]]) -> str:
    return _table(["Label", "Score"], [[i.get("label"), _pct(i.get("score"))] for i in items])


def _shape(value: Any) -> list[int]:
    shape: list[int] = []
    while isinstance(value, list):
        shape.append(len(value))
        value = value[0] if value else None
    return shape


def _flat_vector(value: Any) -> list[float]:
    """Mean-pool token vectors to one embedding (works for [D], [T, D] and [1, T, D])."""
    if hasattr(value, "tolist"):
        value = value.tolist()
    while isinstance(value, list) and value and isinstance(value[0], list) and len(value) == 1:
        value = value[0]
    if value and isinstance(value[0], list):
        cols = len(value[0])
        return [sum(row[i] for row in value) / len(value) for i in range(cols)]
    return [float(v) for v in value]


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    return dot / (na * nb) if na and nb else 0.0


def _embedding_text(raw: Any) -> str:
    if hasattr(raw, "tolist"):
        raw = raw.tolist()
    shape = _shape(raw)
    vec = _flat_vector(raw)
    norm = sum(v * v for v in vec) ** 0.5
    head = ", ".join(f"{v:.4f}" for v in vec[:8])
    return (
        f"Embedding computed (raw shape {shape}, pooled to **{len(vec)}** dimensions, L2 norm {norm:.3f}).\n\n"
        f"First values: `[{head}, ...]`"
    )


def _box(item: dict[str, Any]) -> tuple[float, float, float, float]:
    b = item.get("box") or {}
    return b.get("xmin", 0), b.get("ymin", 0), b.get("xmax", 0), b.get("ymax", 0)


def _annotate_boxes(image: Any, items: list[dict[str, Any]]) -> Any:
    from PIL import ImageDraw  # local: keeps the module importable without Pillow in tests of pure helpers

    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    for i, item in enumerate(items):
        colour = _PALETTE[i % len(_PALETTE)]
        x0, y0, x1, y1 = _box(item)
        draw.rectangle([x0, y0, x1, y1], outline=colour, width=3)
        draw.text((x0 + 3, y0 + 2), f"{item.get('label')} {_pct(item.get('score'))}", fill=colour)
    return canvas


_PALETTE = [(230, 57, 70), (42, 157, 143), (244, 162, 97), (69, 123, 157), (131, 56, 236), (255, 190, 11)]


def _overlay_masks(image: Any, items: list[dict[str, Any]]) -> Any:
    from PIL import Image

    base = image.convert("RGBA")
    for i, item in enumerate(items):
        mask = item.get("mask")
        if mask is None:
            continue
        colour = _PALETTE[i % len(_PALETTE)]
        tint = Image.new("RGBA", base.size, (*colour, 0))
        alpha = mask.convert("L").resize(base.size).point(lambda v: 110 if v > 127 else 0)
        tint.putalpha(alpha)
        base = Image.alpha_composite(base, tint)
    return base.convert("RGB")


def _text_of_generation(raw: Any) -> str:
    item = _first(raw)
    if isinstance(item, dict):
        for key in ("generated_text", "summary_text", "translation_text", "text"):
            if key in item:
                value = item[key]
                if isinstance(value, list):  # chat-style output: messages; take the assistant reply
                    last = value[-1] if value else {}
                    return str(last.get("content", last) if isinstance(last, dict) else last)
                return str(value)
    return str(item)


def format_result(task: str, raw: Any, images: list[Any] | None = None) -> Formatted:
    images = images or []
    if task in ("text-generation", "summarization", "translation", "image-to-text", "image-text-to-text"):
        return Formatted(text=_text_of_generation(raw).strip())
    if task == "fill-mask":
        rows = [[i.get("token_str", "").strip(), _pct(i.get("score")), i.get("sequence", "")] for i in raw]
        return Formatted(text=_table(["Token", "Score", "Completed text"], rows))
    if task in ("text-classification", "image-classification", "audio-classification", "zero-shot-image-classification"):
        items = raw[0] if raw and isinstance(raw[0], list) else raw
        return Formatted(text=_label_table(items))
    if task == "zero-shot-classification":
        res = _first(raw)
        return Formatted(text=_label_table([{"label": lab, "score": sc} for lab, sc in zip(res["labels"], res["scores"])]))
    if task == "token-classification":
        rows = [[i.get("word"), i.get("entity_group") or i.get("entity"), _pct(i.get("score"))] for i in raw]
        return Formatted(text=_table(["Text", "Type", "Score"], rows))
    if task == "question-answering":
        res = _first(raw)
        return Formatted(text=f"**{res.get('answer')}**\n\nConfidence {_pct(res.get('score'))}")
    if task in ("visual-question-answering", "document-question-answering"):
        items = raw if isinstance(raw, list) else [raw]
        top = items[0] if items else {}
        rest = items[1:4]
        text = f"**{top.get('answer')}**" + (f" ({_pct(top.get('score'))})" if top.get("score") is not None else "")
        if rest:
            text += "\n\nOther candidates: " + ", ".join(f"{r.get('answer')} ({_pct(r.get('score'))})" for r in rest)
        return Formatted(text=text)
    if task in ("object-detection", "zero-shot-object-detection"):
        rows = [[i.get("label"), _pct(i.get("score")), [round(v) for v in _box(i)]] for i in raw]
        out = Formatted(text=_table(["Label", "Score", "Box (x0, y0, x1, y1)"], rows))
        if images and raw:
            out.images.append(_annotate_boxes(images[0], raw))
        return out
    if task == "image-segmentation":
        rows = [[i.get("label"), _pct(i.get("score")) if i.get("score") is not None else "-"] for i in raw]
        out = Formatted(text=_table(["Segment", "Score"], rows))
        if images and raw:
            out.images.append(_overlay_masks(images[0], raw))
        return out
    if task == "depth-estimation":
        res = _first(raw)
        return Formatted(text="Estimated depth map (lighter is closer).", images=[res["depth"]])
    if task in ("feature-extraction", "image-feature-extraction"):
        return Formatted(text=_embedding_text(raw))
    if task == "sentence-similarity":
        vectors = [_flat_vector(item) for item in raw]
        if len(vectors) < 2:
            return Formatted(text="Add at least two lines: the first sentence is compared with each of the others.\n\n" + _embedding_text(raw[0] if raw else []))
        rows = [[i, f"{_cosine(vectors[0], v):.3f}"] for i, v in enumerate(vectors[1:], start=2)]
        return Formatted(text="Cosine similarity to line 1 (plain mean-pooled embeddings; a sentence-transformers model scores slightly differently):\n\n" + _table(["Line", "Similarity"], rows))
    if task == "automatic-speech-recognition":
        res = _first(raw)
        text = str(res.get("text", "")).strip()
        chunks = res.get("chunks") or []
        if chunks:
            rows = [[c.get("timestamp"), c.get("text", "").strip()] for c in chunks]
            text += "\n\n" + _table(["Time", "Text"], rows)
        return Formatted(text=text)
    if task in ("text-to-speech", "text-to-audio"):
        res = _first(raw)
        return Formatted(text="Generated audio.", audio=[(res["audio"], int(res["sampling_rate"]))])
    raise KeyError(task)  # pragma: no cover


# ── Audio encoding ───────────────────────────────────────────────────────────


def encode_wav(samples: Any, sampling_rate: int) -> bytes:
    """16-bit PCM mono WAV from float samples in [-1, 1] (numpy array, tensor or plain list)."""
    if hasattr(samples, "detach"):
        samples = samples.detach().cpu().numpy()
    try:
        import numpy as np

        arr = np.asarray(samples, dtype="float32")
        if arr.ndim > 1:  # (channels, n) or (n, channels) or (1, 1, n): average to mono
            arr = arr.squeeze()
            if arr.ndim > 1:
                arr = arr.mean(axis=0 if arr.shape[0] < arr.shape[-1] else 1)
        pcm = (np.clip(arr, -1.0, 1.0) * 32767).astype("<i2").tobytes()
    except ImportError:  # worker VMs always have numpy; this keeps the helper testable without it
        flat = list(samples)
        while flat and isinstance(flat[0], list):
            flat = flat[0]
        import struct

        pcm = struct.pack(f"<{len(flat)}h", *[int(max(-1.0, min(1.0, float(v))) * 32767) for v in flat])
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sampling_rate))
        w.writeframes(pcm)
    return buf.getvalue()
