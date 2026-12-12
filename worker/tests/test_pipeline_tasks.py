"""Unit tests for the generic transformers-pipeline runner. Fake pipelines only: no torch, no GPU, no downloads."""

from __future__ import annotations

import base64
import io
import wave
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from worker.adapters import create_adapter
from worker.adapters.transformers_pipeline import TransformersPipelineAdapter
from worker.pipeline_tasks import TASKS, TaskInputError, build_call, encode_wav, format_result, parse_labels

IMG = Image.new("RGB", (40, 30), (10, 120, 200))


def _b64_png() -> str:
    buf = io.BytesIO()
    IMG.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


# ── build_call ───────────────────────────────────────────────────────────────


def test_every_task_builds_a_call_with_the_inputs_it_declares() -> None:
    for name, spec in TASKS.items():
        images = [IMG] if "image" in spec.inputs else []
        audio = [b"RIFFdata"] if "audio" in spec.inputs else []
        params = {"candidate_labels": "a, b", "context": "ctx"}
        args, kwargs = build_call(name, "hello", images, audio, params)
        assert args or kwargs, name


def test_missing_attachments_prompts_and_labels_are_reported_plainly() -> None:
    with pytest.raises(TaskInputError, match="audio"):
        build_call("automatic-speech-recognition", "", [], [], {})
    with pytest.raises(TaskInputError, match="image"):
        build_call("image-classification", "", [], [], {})
    with pytest.raises(TaskInputError, match="Type something"):
        build_call("summarization", "  ", [], [], {})
    with pytest.raises(TaskInputError, match="candidate_labels"):
        build_call("zero-shot-classification", "x", [], [], {})
    with pytest.raises(TaskInputError, match="context"):
        build_call("question-answering", "who?", [], [], {})
    # prompt is optional when an attachment is enough
    assert build_call("image-classification", "", [IMG], [], {})[0] == [IMG]


def test_call_arguments_match_the_pipeline_signatures() -> None:
    assert parse_labels("cat, dog ,") == ["cat", "dog"] and parse_labels(["x", " "]) == ["x"]
    args, kw = build_call("zero-shot-classification", "great film", [], [], {"candidate_labels": "pos, neg", "multi_label": 1})
    assert args == ["great film"] and kw == {"candidate_labels": ["pos", "neg"], "multi_label": True}
    assert build_call("question-answering", "who?", [], [], {"context": "Ann did."}) == ([], {"question": "who?", "context": "Ann did."})
    args, kw = build_call("visual-question-answering", "what colour?", [IMG], [], {})
    assert args == [] and kw["image"] is IMG and kw["question"] == "what colour?"
    args, kw = build_call("automatic-speech-recognition", "", [], [b"wav"], {"language": "fr", "task_mode": "translate"})
    assert args == [b"wav"] and kw["generate_kwargs"] == {"language": "fr", "task": "translate"}
    # generation options pass through only where generate() exists, and only when set
    _, kw = build_call("summarization", "long text", [], [], {"max_new_tokens": 64, "temperature": None, "bogus": 1})
    assert kw == {"max_new_tokens": 64}
    _, kw = build_call("text-classification", "ok", [], [], {"max_new_tokens": 64})
    assert kw == {"top_k": 5}
    _, kw = build_call("text-generation", "hi", [], [], {"pipeline_kwargs": {"repetition_penalty": 1.2}})
    assert kw == {"return_full_text": False, "repetition_penalty": 1.2}
    # chat models continue the conversation; others get the bare prompt
    hist = [{"role": "user", "content": "hi"}]
    assert build_call("text-generation", "hi", [], [], {}, history=hist, has_chat_template=True)[0] == [hist]
    assert build_call("text-generation", "hi", [], [], {}, history=hist, has_chat_template=False)[0] == ["hi"]
    _, kw = build_call("image-text-to-text", "describe", [IMG], [], {"max_new_tokens": 50})
    content = kw["text"][0]["content"]
    assert content[0] == {"type": "image", "image": IMG} and content[1] == {"type": "text", "text": "describe"}
    assert kw["max_new_tokens"] == 50 and kw["return_full_text"] is False


# ── format_result ────────────────────────────────────────────────────────────


def test_text_results_are_rendered_for_reading() -> None:
    assert format_result("summarization", [{"summary_text": " Short. "}]).text == "Short."
    assert format_result("translation", [{"translation_text": "Bonjour"}]).text == "Bonjour"
    assert format_result("text-generation", [{"generated_text": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}]).text == "a"
    cls = format_result("text-classification", [{"label": "POS", "score": 0.987}, {"label": "NEG", "score": 0.013}]).text
    assert "| POS | 98.7% |" in cls and cls.startswith("| Label | Score |")
    nested = format_result("image-classification", [[{"label": "cat", "score": 0.5}]]).text
    assert "| cat | 50.0% |" in nested
    zs = format_result("zero-shot-classification", {"sequence": "x", "labels": ["a", "b"], "scores": [0.7, 0.3]}).text
    assert "| a | 70.0% |" in zs
    ner = format_result("token-classification", [{"word": "Paris", "entity_group": "LOC", "score": 0.99}]).text
    assert "| Paris | LOC | 99.0% |" in ner
    assert "**Ann**" in format_result("question-answering", {"answer": "Ann", "score": 0.9}).text
    vqa = format_result("visual-question-answering", [{"answer": "blue", "score": 0.8}, {"answer": "green", "score": 0.1}]).text
    assert vqa.startswith("**blue** (80.0%)") and "green (10.0%)" in vqa
    fm = format_result("fill-mask", [{"token_str": " capital", "score": 0.9, "sequence": "Paris is the capital"}]).text
    assert "| capital | 90.0% | Paris is the capital |" in fm
    asr = format_result("automatic-speech-recognition", {"text": " hello there ", "chunks": [{"timestamp": (0.0, 1.0), "text": " hello"}]}).text
    assert asr.startswith("hello there") and "| (0.0, 1.0) | hello |" in asr
    assert format_result("text-classification", []).text == "_No results._"


def test_sentence_similarity_compares_the_first_line_with_the_rest() -> None:
    args, _ = build_call("sentence-similarity", "a cat\n\n a kitten \nstock prices", [], [], {})
    assert args == [["a cat", "a kitten", "stock prices"]]
    # one [1, T, D] embedding per sentence, as feature-extraction returns for a batch
    raw = [[[[1.0, 0.0]]], [[[0.9, 0.1]]], [[[0.0, 1.0]]]]
    text = format_result("sentence-similarity", raw).text
    assert "| 2 | 0.994 |" in text and "| 3 | 0.000 |" in text
    assert "at least two lines" in format_result("sentence-similarity", raw[:1]).text


def test_pipes_in_model_output_do_not_break_tables() -> None:
    text = format_result("text-classification", [{"label": "a|b", "score": 1.0}]).text
    assert "a\\|b" in text


def test_embeddings_are_summarised_not_dumped() -> None:
    out = format_result("feature-extraction", [[[1.0, 3.0], [3.0, 5.0]]]).text  # [1, T=2, D=2]
    assert "pooled to **2** dimensions" in out and "[2.0000, 4.0000" in out and "raw shape [1, 2, 2]" in out
    assert "dimensions" in format_result("image-feature-extraction", [0.5] * 600).text


def test_detection_and_segmentation_return_annotated_images() -> None:
    det = [{"label": "cat", "score": 0.9, "box": {"xmin": 2, "ymin": 3, "xmax": 30, "ymax": 25}}]
    res = format_result("object-detection", det, [IMG])
    assert "| cat | 90.0% | [2, 3, 30, 25] |" in res.text and len(res.images) == 1
    assert res.images[0].size == IMG.size and res.images[0].getpixel((2, 10)) != IMG.getpixel((2, 10))  # box drawn
    assert format_result("object-detection", [], [IMG]).images == []  # nothing found, nothing drawn
    mask = Image.new("L", (40, 30), 0)
    mask.paste(255, (0, 0, 20, 30))
    seg = format_result("image-segmentation", [{"label": "sky", "score": None, "mask": mask}], [IMG])
    assert "| sky | - |" in seg.text and seg.images[0].getpixel((5, 5)) != IMG.getpixel((5, 5))
    assert seg.images[0].getpixel((35, 5)) == IMG.getpixel((35, 5))  # outside the mask: untouched
    depth = format_result("depth-estimation", {"depth": IMG, "predicted_depth": object()})
    assert depth.images == [IMG]


def test_speech_output_becomes_a_wav() -> None:
    res = format_result("text-to-speech", {"audio": [0.0, 0.5, -0.5, 1.5], "sampling_rate": 16000})
    samples, rate = res.audio[0]
    wav = encode_wav(samples, rate)
    with wave.open(io.BytesIO(wav)) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()) == (1, 2, 16000, 4)
        frames = w.readframes(4)
    values = [int.from_bytes(frames[i:i + 2], "little", signed=True) for i in range(0, 8, 2)]
    assert values == [0, 16383, -16383, 32767]  # out-of-range samples are clipped, not wrapped


# ── Adapter with a fake pipeline ─────────────────────────────────────────────


class _Tok:
    chat_template = "{{ messages }}"


class FakePipe:
    def __init__(self, result: Any, tokenizer: Any = None) -> None:
        self.result = result
        self.tokenizer = tokenizer
        self.calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append((args, kwargs))
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


async def _load(adapter: TransformersPipelineAdapter, pipe: FakePipe, task: str, tmp_path: Path, **runtime: Any) -> None:
    seen: dict[str, Any] = {}

    def fake_make(task_: str, model_dir: Path, runtime_args: dict[str, Any]) -> FakePipe:
        seen.update(task=task_, model_dir=model_dir, runtime=runtime_args)
        return pipe

    adapter._make_pipeline = fake_make  # type: ignore[method-assign]

    async def cb(_msg: str, _p: float | None = None) -> None:
        return None

    cfg = {"id": "m", "name": "M", "task": task, "runtime_args": runtime}
    await adapter.load(cfg, tmp_path, cb)
    assert seen["task"] == task and seen["model_dir"] == tmp_path


async def _events(adapter: TransformersPipelineAdapter, payload: dict[str, Any]) -> list[dict[str, Any]]:
    return [e async for e in adapter.infer(payload)]


async def test_adapter_transcribes_audio_and_reports_events(tmp_path: Path) -> None:
    adapter = TransformersPipelineAdapter()
    pipe = FakePipe({"text": "hello world"})
    await _load(adapter, pipe, "automatic-speech-recognition", tmp_path)
    audio = base64.b64encode(b"RIFF....WAVE").decode()
    events = await _events(adapter, {"prompt": "", "inputs": [{"data_b64": audio, "mime_type": "audio/wav"}], "params": {}})
    assert [e["type"] for e in events] == ["progress", "progress", "token", "done"]
    assert events[-1]["text"] == "hello world"
    assert pipe.calls[0][0] == (b"RIFF....WAVE",)  # raw bytes: transformers decodes them with ffmpeg
    assert adapter.vram_usage().loaded is True
    await adapter.unload()
    assert adapter.vram_usage().loaded is False
    assert (await _events(adapter, {"prompt": "x"}))[0]["code"] == "NOT_LOADED"


async def test_adapter_speech_and_vision_outputs_become_media_events(tmp_path: Path) -> None:
    tts = TransformersPipelineAdapter()
    await _load(tts, FakePipe({"audio": [0.0] * 160, "sampling_rate": 16000}), "text-to-speech", tmp_path)
    events = await _events(tts, {"prompt": "hi", "params": {}})
    audio = next(e for e in events if e["type"] == "audio")
    assert audio["mime_type"] == "audio/wav" and base64.b64decode(audio["data_b64"])[:4] == b"RIFF"

    det = TransformersPipelineAdapter()
    box = {"label": "cat", "score": 0.9, "box": {"xmin": 1, "ymin": 1, "xmax": 20, "ymax": 20}}
    await _load(det, FakePipe([box]), "object-detection", tmp_path)
    events = await _events(det, {"prompt": "", "inputs": [{"data_b64": _b64_png(), "mime_type": "image/png"}], "params": {}})
    types = [e["type"] for e in events]
    assert types.index("image") < types.index("token") < types.index("done")
    image = next(e for e in events if e["type"] == "image")
    assert (image["width"], image["height"], image["mime_type"]) == (40, 30, "image/png")


async def test_adapter_turns_bad_input_and_pipeline_failures_into_recoverable_errors(tmp_path: Path) -> None:
    adapter = TransformersPipelineAdapter()
    pipe = FakePipe([{"label": "x", "score": 1.0}])
    await _load(adapter, pipe, "image-classification", tmp_path)
    missing = await _events(adapter, {"prompt": "", "inputs": [], "params": {}})
    assert missing[-1]["code"] == "INVALID_INPUT" and "image" in missing[-1]["message"] and pipe.calls == []
    wrong = await _events(adapter, {"prompt": "", "inputs": [{"data_b64": "AAAA", "mime_type": "video/mp4"}], "params": {}})
    assert wrong[-1]["code"] == "INVALID_INPUT" and "video/mp4" in wrong[-1]["message"]

    boom = TransformersPipelineAdapter()
    await _load(boom, FakePipe(RuntimeError("kaboom")), "summarization", tmp_path)
    err = await _events(boom, {"prompt": "text", "params": {}})
    assert err[-1] == {"type": "error", "code": "INFERENCE_ERROR", "message": "kaboom", "recoverable": True}

    class OutOfMemoryError(RuntimeError):
        pass

    oom = TransformersPipelineAdapter()
    await _load(oom, FakePipe(OutOfMemoryError("CUDA out of memory")), "summarization", tmp_path)
    assert "Out of GPU memory" in (await _events(oom, {"prompt": "text", "params": {}}))[-1]["message"]


async def test_adapter_uses_chat_history_only_for_chat_templated_text_models(tmp_path: Path) -> None:
    adapter = TransformersPipelineAdapter()
    pipe = FakePipe([{"generated_text": "sure"}], tokenizer=_Tok())
    await _load(adapter, pipe, "text-generation", tmp_path)
    history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}, {"role": "user", "content": "more"}]
    events = await _events(adapter, {"prompt": "more", "history": history, "params": {"max_new_tokens": 8}})
    assert events[-1]["text"] == "sure"
    assert pipe.calls[0][0] == (history,) and pipe.calls[0][1] == {"max_new_tokens": 8, "return_full_text": False}


async def test_cancel_drops_the_result(tmp_path: Path) -> None:
    adapter = TransformersPipelineAdapter()

    class CancellingPipe(FakePipe):
        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            adapter._cancelled = True  # the user pressed Stop while the pipeline was running
            return super().__call__(*args, **kwargs)

    await _load(adapter, CancellingPipe({"summary_text": "x"}), "summarization", tmp_path)
    events = await _events(adapter, {"prompt": "text", "params": {}})
    assert events[-1]["code"] == "CANCELLED" and all(e["type"] != "token" for e in events)


def test_unsupported_categories_and_registration() -> None:
    assert TransformersPipelineAdapter.resolve_task({"task": "automatic-speech-recognition"}) == "automatic-speech-recognition"
    assert TransformersPipelineAdapter.resolve_task({"task": "x", "runtime_args": {"pipeline_task": "summarization"}}) == "summarization"
    with pytest.raises(ValueError, match="doesn't support the category 'text-to-3d'"):
        TransformersPipelineAdapter.resolve_task({"task": "text-to-3d"})
    assert isinstance(create_adapter("transformers_pipeline"), TransformersPipelineAdapter)
    reqs = TransformersPipelineAdapter().system_requirements({})
    assert reqs.wheelhouse_key == "transformers_pipeline" and any(p.startswith("transformers") for p in reqs.python_packages)
