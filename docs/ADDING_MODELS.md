# Adding models

Lumen Bench ships with no models. Your models live in `data/registry.yaml` (created on first run from
`models/registry.example.yaml`, gitignored), so updating Lumen Bench never touches them.

## In the app

*Add a model* (start screen or model menu) offers:

- **From Hugging Face:** paste `org/model-name`. Lumen Bench reads the repo's file list (no download, no
  GPU) and suggests the model type, files to fetch (e.g. a GGUF quantization and its mmproj), size and GPU.
- **Templates:** built-in starting points (Qwen Image Edit 4-bit, Wan 2.2 image-to-video, a small GGUF vision
  chat model, Whisper speech-to-text) and your own. *Save as template* stores one in `data/templates/`.
- **Blank** config for a model type, or **Import YAML** (an exported model or a shared template).

Then **Validate** (checks repos, files, name patterns, GPU policy and download size, without booting a GPU)
and **Add model**. Hover a model in the menu to edit, duplicate, export or delete it. A loaded model must be
switched away from before it can be edited.

## Category and tags

Each model has a `task` (its Hugging Face category, e.g. `text-generation`) and free-form `tags`. *Inspect*
fills both in from the Hub. In the editor, **Category** switches the model type to the one that runs it
(categories without a runner are greyed out) and **Tags** are yours to choose. See [CATEGORIES.md](CATEGORIES.md).

## Model types

| `adapter` | `modality` | Runs |
| --- | --- | --- |
| `llama_server` | `text_chat`, `multimodal_chat` | Any GGUF chat model via llama.cpp; add `mmproj_glob` for images |
| `qwen_image_edit` | `image_edit` | Qwen-Image-Edit-style diffusers pipelines |
| `wan_i2v` | `image_to_video` | Wan 2.2 I2V A14B (base repo + GGUF experts component) |
| `transformers_pipeline` | `task_pipeline` | Speech, vision and text models via `transformers.pipeline`; set `task` to the Hugging Face category (see [CATEGORIES.md](CATEGORIES.md)) |

## By hand: `data/registry.yaml`

Restart `lumenbench` after editing the file by hand (it is read at startup).

```yaml
models:
  - id: my-chat                     # lowercase letters, digits, dashes
    name: "My chat model"
    adapter: llama_server
    modality: multimodal_chat
    task: image-text-to-text        # Hugging Face category; defaults from modality
    tags: [chat, vision, gguf]      # free-form, lowercase
    gpu: L4                         # must be in policy.allowed_gpus; A100/H100 are blocked
    fallback_gpus: ["T4"]
    quantization: Q4_K_M
    estimated_vram_gb: 6
    estimated_disk_gb: 5
    source:
      repo_id: "org/Model-GGUF"
      allow_patterns: ["*Q4_K_M*.gguf", "*mmproj*.gguf"]   # only download these
      entry_model_glob: "*Q4_K_M*.gguf"                    # first shard if split
      mmproj_glob: "*mmproj*.gguf"
    runtime_args: {ctx_size: 32768, n_gpu_layers: 99, flash_attn: "on", threads: 8}
    defaults: {temperature: 0.7, top_p: 0.9, max_tokens: 4096}
```

### LoRAs and toggles (diffusers models)

```yaml
    source:
      repo_id: "org/base-diffusers-repo"
      loras:
        - id: style
          repo_id: "org/some-lora"
          weight_name: "style.safetensors"
          scale: 1.0
          scale_param: lora_scale          # adds a "LoRA strength" slider
        - id: fast
          label: "Fast mode"
          repo_id: "org/speed-lora"
          weight_name: "speed.safetensors"
          toggle_param: fast               # on/off switch in the parameters panel
          preset: {num_inference_steps: 8, true_cfg_scale: 1.0}   # applied while on
```

Two-expert models (Wan 2.2) add `target: transformer` / `transformer_2` per LoRA. Extra repos (GGUF experts,
a replacement transformer) go under `source.components`. See `models/templates/*.yaml` for complete,
working examples, and `GET /api/adapters` for every field each model type reads.

Changing a model's `repo_id`, `allow_patterns`, LoRAs or components makes the next load re-download it
instead of reusing stale files.
