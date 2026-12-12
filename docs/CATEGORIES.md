# Categories and tags

Every model in Lumen Bench has a **category** (its Hugging Face task, also called `pipeline_tag`) and any
number of **tags** you choose. They work the way they do on Hugging Face, so a model you add from the Hub
lands in the same category there.

- `task`: one Hugging Face category, e.g. `text-generation`, `image-text-to-text`, `image-to-video`. Defaults
  from the model type when you don't set it.
- `tags`: free-form labels for finding models later: `vision`, `gguf`, `4-bit`, `uncensored`, `my-favourite`.
  Lowercase, spaces become dashes, up to 20 per model.

The model menu can be searched by name, category or tag and filtered by domain (shown once you have four or
more models).

## The categories

Lumen Bench knows all 52 categories on the Hub's task filter, grouped into the same domains:

| Domain | Categories |
| --- | --- |
| Multimodal | any-to-any, image-text-to-text, video-text-to-text, audio-text-to-text, image-text-to-image, image-text-to-video, visual-question-answering, document-question-answering, visual-document-retrieval |
| Computer vision | text-to-image, image-to-image, image-to-video, text-to-video, video-to-video, text-to-3d, image-to-3d, image-to-text, image-classification, object-detection, image-segmentation, depth-estimation, video-classification, unconditional-image-generation, zero-shot-image-classification, zero-shot-object-detection, mask-generation, keypoint-detection, image-feature-extraction |
| Natural language | text-generation, text-classification, token-classification, question-answering, table-question-answering, zero-shot-classification, translation, summarization, feature-extraction, fill-mask, sentence-similarity, text-ranking |
| Audio | text-to-speech, text-to-audio, automatic-speech-recognition, audio-to-audio, audio-classification, voice-activity-detection |
| Tabular | tabular-classification, tabular-regression, time-series-forecasting |
| Reinforcement learning | reinforcement-learning, robotics |
| Other | graph-ml |

`GET /api/categories` (and the `list_categories` MCP tool) returns the live list.

## Which categories can run today

A category is only useful for running a model if a worker adapter can run it. Today:

| Category | Model type (`adapter`) | Needs |
| --- | --- | --- |
| text-generation | `llama_server` | a GGUF repo |
| image-text-to-text, video-text-to-text | `llama_server` | a GGUF repo plus an `mmproj` file |
| image-to-image, image-text-to-image | `qwen_image_edit` | a Qwen-Image-Edit-style diffusers repo |
| image-to-video, image-text-to-video | `wan_i2v` | Wan 2.2 I2V A14B (base repo plus GGUF experts) |

Every other category is shown in the list but greyed out ("no runner yet"). That is deliberate: it tells you
what Lumen Bench is, and isn't, able to run instead of letting you save a model that can't start.

## What happens when you inspect a Hugging Face repo

*Inspect* reads the repo's category and tags from the Hub (no download):

- If the category has a runner and the files match (for example a GGUF repo tagged text-generation), the
  suggested config gets that `task` and sensible tags (library, `gguf`, `vision`).
- If the category has no runner (say, automatic-speech-recognition), you are told so, along with the domain and
  what Lumen Bench can run. No config is suggested.
- If the category has a runner but the repo is in the wrong format (a plain safetensors LLM), you are pointed
  to a `-GGUF` conversion.

Validation only warns, never blocks, when `task` doesn't match the model type (for example `summarization` on a
chat model is fine: it's a label). Anything that isn't a Hugging Face category belongs in `tags`.

## Adding a runner for a new category

1. Write the worker adapter and describe it (see [ADAPTERS.md](ADAPTERS.md)).
2. Add the category to `RUNNERS` in `backend/app/hf_tasks.py`: `"task-id": ("adapter", "modality")`.

The UI, validation, repo inspection and MCP tools read that table, so the category becomes selectable and
inspectable without further changes. Update the table above and the tests in `backend/tests/test_model_setup.py`.
