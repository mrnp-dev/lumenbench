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

29 of the 52 categories can run. Each has one or more **runners** (model types):

| Category | Runner (`adapter`) | Needs |
| --- | --- | --- |
| text-generation | `llama_server` (GGUF) or `transformers_pipeline` (safetensors) | a GGUF repo, or a transformers repo |
| image-text-to-text, video-text-to-text | `llama_server` | a GGUF repo plus an `mmproj` file |
| image-text-to-text | also `transformers_pipeline` | a transformers vision-language repo |
| image-to-image, image-text-to-image | `qwen_image_edit` | a Qwen-Image-Edit-style diffusers repo |
| image-to-video, image-text-to-video | `wan_i2v` | Wan 2.2 I2V A14B (base repo plus GGUF experts) |
| 22 more (see below) | `transformers_pipeline` | a plain transformers repo (`config.json` plus safetensors or `.bin`) |

### The generic transformers runner

`transformers_pipeline` loads any supported repo with `transformers.pipeline(...)`. The category decides what
the model needs and what comes back:

| Category | You provide | You get |
| --- | --- | --- |
| automatic-speech-recognition | an audio file | the transcript (optional timestamps) |
| text-to-speech, text-to-audio | text | playable audio |
| audio-classification | an audio file | a label table |
| image-classification, zero-shot-image-classification | an image (zero-shot: also candidate labels) | a label table |
| object-detection, zero-shot-object-detection | an image | a table plus the image with boxes drawn |
| image-segmentation | an image | a table plus the image with masks overlaid |
| depth-estimation | an image | a depth map image |
| image-to-text | an image | a caption |
| visual-question-answering, document-question-answering | an image and a question | the answer |
| image-text-to-text | an image and a prompt | the reply |
| text-generation | a prompt (continues the conversation if the model has a chat template) | the reply |
| summarization, translation | text | the result |
| text-classification, token-classification, zero-shot-classification | text | a label or entity table |
| fill-mask | text with the mask token | candidate completions |
| question-answering | a question and a context passage | the answer |
| feature-extraction, image-feature-extraction | text or an image | a summary of the embedding |
| sentence-similarity | lines of text | cosine similarity of line 1 to the rest |

Attach files with the **+** button (or drag and drop); categories that need none say what to type. Category-specific
options (candidate labels, context, language, thresholds, generation settings) are in the parameters panel, and
**Advanced pipeline options** passes any JSON straight to the pipeline call.

Limits worth knowing:

- Single turn for everything except text-generation and image-text-to-text; no streaming (the result arrives at once).
- `trust_remote_code` is off. Models that ship their own Python code won't load until you turn it on for that model.
- `device_map` (spread over GPU and CPU) is for models too big for the GPU; it is slower.
- Models without a Hugging Face pipeline (many Bark/Parler/SpeechT5 variants need extra inputs) may not run; tell Lumen Bench
  the right category or use `pipeline_task` in the model's runtime options.
- Results are only as good as the model; Lumen Bench doesn't tune prompts or post-process beyond the formatting above.

The categories not in the table (text-to-image, text-to-video, video classification, reinforcement learning, tabular and
the rest) are listed but greyed out: no runner yet.

## What happens when you inspect a Hugging Face repo

*Inspect* reads the repo's category and tags from the Hub (no download):

- A GGUF repo gets the llama.cpp runner; a diffusers repo for a supported pipeline gets the image or video runner.
- A plain transformers repo in one of the generic categories gets the `transformers_pipeline` runner, with only
  one weight format selected (not every copy), an estimated download and VRAM, and a note if it needs an attachment,
  ships its own code (`trust_remote_code`), or is too big for the GPU.
- If the category has no runner (say, text-to-3d), you are told so, along with the domain and what Lumen Bench
  can run. No config is suggested.

Validation only warns, never blocks, when `task` doesn't match the model type (for example `summarization` on a
chat model is fine: it's a label). Anything that isn't a Hugging Face category belongs in `tags`.

## Adding a runner for a new category

1. For a category the generic runner can serve, add a `TaskSpec` and its call/format handling in
   `worker/pipeline_tasks.py` and the matching entry in `PIPELINE_TASKS` in `backend/app/hf_tasks.py` (a test fails
   if the two disagree).
2. For anything else, write a worker adapter (see [ADAPTERS.md](ADAPTERS.md)) and add the category to `RUNNERS` in
   `backend/app/hf_tasks.py`: `"task-id": [("adapter", "modality")]`.

The UI, validation, repo inspection and MCP tools read that table, so the category becomes selectable and
inspectable without further changes. Update the table above and the tests in `backend/tests/test_model_setup.py`.
