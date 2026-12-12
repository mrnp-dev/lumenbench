"""Hugging Face model categories ("tasks") and which of them Lumen Bench can run.

The task list mirrors the Hub's `pipeline_tag` filter (https://huggingface.co/api/models-tags-by-type),
grouped into the same seven domains the Hub shows. Every model in Lumen Bench carries one task plus any
free-form tags, so models can be found, filtered and understood the same way they are on Hugging Face.

`RUNNERS` is the single place that says which tasks have a worker adapter today. Adding a runner for a
new category means adding an adapter and one line here; the UI, validation, Hugging Face inspection
and the MCP tools pick it up from this table.
"""

from __future__ import annotations

import re
from typing import Any

DOMAINS: list[dict[str, str]] = [
    {"id": "multimodal", "label": "Multimodal"},
    {"id": "cv", "label": "Computer vision"},
    {"id": "nlp", "label": "Natural language"},
    {"id": "audio", "label": "Audio"},
    {"id": "tabular", "label": "Tabular"},
    {"id": "rl", "label": "Reinforcement learning"},
    {"id": "other", "label": "Other"},
]

# (hub id, label, domain). Order within a domain follows how the Hub lists them.
_TASKS: list[tuple[str, str, str]] = [
    ("any-to-any", "Any-to-Any", "multimodal"),
    ("image-text-to-text", "Image-Text-to-Text", "multimodal"),
    ("video-text-to-text", "Video-Text-to-Text", "multimodal"),
    ("audio-text-to-text", "Audio-Text-to-Text", "multimodal"),
    ("image-text-to-image", "Image-Text-to-Image", "multimodal"),
    ("image-text-to-video", "Image-Text-to-Video", "multimodal"),
    ("visual-question-answering", "Visual Question Answering", "multimodal"),
    ("document-question-answering", "Document Question Answering", "multimodal"),
    ("visual-document-retrieval", "Visual Document Retrieval", "multimodal"),
    ("text-to-image", "Text-to-Image", "cv"),
    ("image-to-image", "Image-to-Image", "cv"),
    ("image-to-video", "Image-to-Video", "cv"),
    ("text-to-video", "Text-to-Video", "cv"),
    ("video-to-video", "Video-to-Video", "cv"),
    ("text-to-3d", "Text-to-3D", "cv"),
    ("image-to-3d", "Image-to-3D", "cv"),
    ("image-to-text", "Image-to-Text", "cv"),
    ("image-classification", "Image Classification", "cv"),
    ("object-detection", "Object Detection", "cv"),
    ("image-segmentation", "Image Segmentation", "cv"),
    ("depth-estimation", "Depth Estimation", "cv"),
    ("video-classification", "Video Classification", "cv"),
    ("unconditional-image-generation", "Unconditional Image Generation", "cv"),
    ("zero-shot-image-classification", "Zero-Shot Image Classification", "cv"),
    ("zero-shot-object-detection", "Zero-Shot Object Detection", "cv"),
    ("mask-generation", "Mask Generation", "cv"),
    ("keypoint-detection", "Keypoint Detection", "cv"),
    ("image-feature-extraction", "Image Feature Extraction", "cv"),
    ("text-generation", "Text Generation", "nlp"),
    ("text-classification", "Text Classification", "nlp"),
    ("token-classification", "Token Classification", "nlp"),
    ("question-answering", "Question Answering", "nlp"),
    ("table-question-answering", "Table Question Answering", "nlp"),
    ("zero-shot-classification", "Zero-Shot Classification", "nlp"),
    ("translation", "Translation", "nlp"),
    ("summarization", "Summarization", "nlp"),
    ("feature-extraction", "Feature Extraction", "nlp"),
    ("fill-mask", "Fill-Mask", "nlp"),
    ("sentence-similarity", "Sentence Similarity", "nlp"),
    ("text-ranking", "Text Ranking", "nlp"),
    ("text-to-speech", "Text-to-Speech", "audio"),
    ("text-to-audio", "Text-to-Audio", "audio"),
    ("automatic-speech-recognition", "Automatic Speech Recognition", "audio"),
    ("audio-to-audio", "Audio-to-Audio", "audio"),
    ("audio-classification", "Audio Classification", "audio"),
    ("voice-activity-detection", "Voice Activity Detection", "audio"),
    ("tabular-classification", "Tabular Classification", "tabular"),
    ("tabular-regression", "Tabular Regression", "tabular"),
    ("time-series-forecasting", "Time Series Forecasting", "tabular"),
    ("reinforcement-learning", "Reinforcement Learning", "rl"),
    ("robotics", "Robotics", "rl"),
    ("graph-ml", "Graph Machine Learning", "other"),
]

TASKS: dict[str, dict[str, str]] = {tid: {"id": tid, "label": label, "domain": dom} for tid, label, dom in _TASKS}
DOMAIN_LABELS: dict[str, str] = {d["id"]: d["label"] for d in DOMAINS}

# What the generic `transformers_pipeline` runner needs and produces per category. Keep in step with
# `worker/pipeline_tasks.py` (a test compares the two): inputs are attachments, needs_prompt says whether
# text is required on top of them.
PIPELINE_TASKS: dict[str, dict[str, Any]] = {
    "text-generation": {"inputs": [], "needs_prompt": True, "outputs": ["text"], "hint": "Write a prompt"},
    "summarization": {"inputs": [], "needs_prompt": True, "outputs": ["text"], "hint": "Paste the text to summarize"},
    "translation": {"inputs": [], "needs_prompt": True, "outputs": ["text"], "hint": "Text to translate"},
    "fill-mask": {"inputs": [], "needs_prompt": True, "outputs": ["text"],
                  "hint": "Text containing the model's mask token, e.g. Paris is the [MASK] of France"},
    "text-classification": {"inputs": [], "needs_prompt": True, "outputs": ["text"], "hint": "Text to classify"},
    "token-classification": {"inputs": [], "needs_prompt": True, "outputs": ["text"], "hint": "Text to tag (names, places, ...)"},
    "zero-shot-classification": {"inputs": [], "needs_prompt": True, "outputs": ["text"],
                                 "hint": 'Text to classify; set candidate_labels in Pipeline options, e.g. ["sports", "politics"]'},
    "question-answering": {"inputs": [], "needs_prompt": True, "outputs": ["text"],
                           "hint": 'The question; set "context" in Pipeline options'},
    "feature-extraction": {"inputs": [], "needs_prompt": True, "outputs": ["text"], "hint": "Text to embed"},
    "sentence-similarity": {"inputs": [], "needs_prompt": True, "outputs": ["text"],
                            "hint": "One sentence per line: the first is compared with each of the others"},
    "text-to-speech": {"inputs": [], "needs_prompt": True, "outputs": ["audio"], "hint": "Text to speak"},
    "text-to-audio": {"inputs": [], "needs_prompt": True, "outputs": ["audio"],
                      "hint": "Describe the audio, or give the text to speak"},
    "automatic-speech-recognition": {"inputs": ["audio"], "needs_prompt": False, "outputs": ["text"],
                                     "hint": "Attach an audio file to transcribe"},
    "audio-classification": {"inputs": ["audio"], "needs_prompt": False, "outputs": ["text"], "hint": "Attach an audio file"},
    "image-classification": {"inputs": ["image"], "needs_prompt": False, "outputs": ["text"], "hint": "Attach an image"},
    "object-detection": {"inputs": ["image"], "needs_prompt": False, "outputs": ["text", "image"], "hint": "Attach an image"},
    "image-segmentation": {"inputs": ["image"], "needs_prompt": False, "outputs": ["text", "image"], "hint": "Attach an image"},
    "depth-estimation": {"inputs": ["image"], "needs_prompt": False, "outputs": ["image"], "hint": "Attach an image"},
    "image-to-text": {"inputs": ["image"], "needs_prompt": False, "outputs": ["text"], "hint": "Attach an image to caption"},
    "zero-shot-image-classification": {"inputs": ["image"], "needs_prompt": False, "outputs": ["text"],
                                       "hint": "Attach an image; set candidate_labels in Pipeline options"},
    "zero-shot-object-detection": {"inputs": ["image"], "needs_prompt": False, "outputs": ["text", "image"],
                                   "hint": "Attach an image; set candidate_labels in Pipeline options"},
    "visual-question-answering": {"inputs": ["image"], "needs_prompt": True, "outputs": ["text"],
                                  "hint": "Attach an image and ask a question"},
    "document-question-answering": {"inputs": ["image"], "needs_prompt": True, "outputs": ["text"],
                                    "hint": "Attach a document image and ask a question"},
    "image-feature-extraction": {"inputs": ["image"], "needs_prompt": False, "outputs": ["text"], "hint": "Attach an image to embed"},
    "image-text-to-text": {"inputs": ["image"], "needs_prompt": True, "outputs": ["text"], "hint": "Attach an image and ask about it"},
}

# task -> runners that can run it, best first: (adapter, modality). A category can have several (a GGUF
# chat model via llama.cpp, or a safetensors one via the transformers runner).
RUNNERS: dict[str, list[tuple[str, str]]] = {
    "text-generation": [("llama_server", "text_chat")],
    "image-text-to-text": [("llama_server", "multimodal_chat")],
    "video-text-to-text": [("llama_server", "multimodal_chat")],
    "image-to-image": [("qwen_image_edit", "image_edit")],
    "image-text-to-image": [("qwen_image_edit", "image_edit")],
    "image-to-video": [("wan_i2v", "image_to_video")],
    "image-text-to-video": [("wan_i2v", "image_to_video")],
}
for _task in PIPELINE_TASKS:
    RUNNERS.setdefault(_task, []).append(("transformers_pipeline", "task_pipeline"))

# The task a model gets when none is set, from its modality.
_DEFAULT_TASK_FOR_MODALITY = {
    "text_chat": "text-generation",
    "multimodal_chat": "image-text-to-text",
    "image_edit": "image-to-image",
    "image_to_video": "image-to-video",
}

TASK_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
MAX_TAGS = 20
MAX_TAG_LEN = 40


def default_task_for_modality(modality: str) -> str | None:
    """None for `task_pipeline` models: their category decides what they do, so it must be chosen."""
    return _DEFAULT_TASK_FOR_MODALITY.get(modality)


def task_label(task: str | None) -> str:
    if not task:
        return ""
    info = TASKS.get(task)
    return info["label"] if info else task.replace("-", " ").capitalize()


def domain_of(task: str | None) -> str | None:
    info = TASKS.get(task or "")
    return info["domain"] if info else None


def runners_for(task: str | None) -> list[dict[str, str]]:
    return [{"adapter": a, "modality": m} for a, m in RUNNERS.get(task or "", [])]


def runner_for(task: str | None) -> dict[str, str] | None:
    """The preferred runner for a category, or None when nothing can run it."""
    runs = runners_for(task)
    return runs[0] if runs else None


def can_run_with(task: str | None, adapter: str) -> bool:
    return any(a == adapter for a, _ in RUNNERS.get(task or "", []))


def normalize_tags(tags: list[str] | None) -> list[str]:
    """Lowercase, trim, drop empties/duplicates and anything too long; keeps the user's order."""
    out: list[str] = []
    for raw in tags or []:
        tag = re.sub(r"\s+", "-", str(raw).strip().lower())
        if tag and len(tag) <= MAX_TAG_LEN and tag not in out:
            out.append(tag)
    return out[:MAX_TAGS]


_KEEP_THREE_LETTER = {"vit", "gpt", "llm", "ocr", "asr", "tts", "gan", "vae", "rag"}
# Tags that say how a repo is packaged or evaluated, not what the model is.
_NOISE_TAGS = {
    "transformers", "pytorch", "jax", "tf", "tensorflow", "flax", "tensorboard", "onnx", "safetensors", "openvino",
    "model-index", "custom_code", "4-bit", "8-bit", "has_space", "text-embeddings-inference", "arxiv",
}


def suggest_tags(hub_tags: list[str], library: str | None, task: str | None, extra: list[str] | None = None) -> list[str]:
    """Pick the Hub tags worth keeping: library, format and capabilities; skip metadata like license:/region:."""
    picked: list[str] = []
    for t in [library or "", *(extra or []), *hub_tags]:
        t = t.strip().lower()
        if not t or ":" in t or t == (task or "") or len(t) > MAX_TAG_LEN:
            continue
        if re.fullmatch(r"[a-z]{2}(-[a-z]{2,4})?", t) and t != "rl":
            continue  # two-letter language codes such as "en", "zh", "pt-br"
        if re.fullmatch(r"[a-z]{3}", t) and t not in _KEEP_THREE_LETTER:
            continue  # three-letter language codes such as "haw" (a Whisper repo lists ~100)
        if t in _NOISE_TAGS or t.startswith(("endpoints_compatible", "autotrain", "text-generation-inference", "region", "hf-")):
            continue
        if t not in picked:
            picked.append(t)
    return picked[:8]


def category_catalog() -> dict[str, Any]:
    """Everything the UI and agents need: domains, every Hub task, and which ones can run."""
    tasks = []
    for t in TASKS.values():
        tasks.append({
            **t,
            "runner": runner_for(t["id"]),
            "runners": runners_for(t["id"]),
            "io": PIPELINE_TASKS.get(t["id"]),
        })
    return {
        "domains": DOMAINS,
        "tasks": tasks,
        "runnable": sorted(RUNNERS),
    }
