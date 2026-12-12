"""What each model type (adapter) needs, described as data.

The web UI builds its Add/Edit Model form from this, and the MCP server hands it to AI agents, so
both stay in sync with what the worker adapters actually read. Keep the field keys identical to the
`runtime_args` / `defaults` keys used in `worker/adapters/*`.
"""

from __future__ import annotations

from typing import Any

# Field spec: {key, label, type, default?, help?, options?, required?}
# type ∈ string | int | float | bool | select | string_list | json

_GPU_HELP = "Runs on this Colab GPU. L4 (24 GB) suits most models; T4 (15 GB) is cheaper but slower."

ADAPTERS: dict[str, dict[str, Any]] = {
    "qwen_image_edit": {
        "label": "Image edit (Qwen-Image-Edit, diffusers)",
        "description": (
            "Edits images from a text instruction with a diffusers QwenImageEditPlusPipeline. "
            "Use a 4-bit checkpoint that keeps sensitive layers in BF16 on a 24 GB GPU."
        ),
        "modalities": ["image_edit"],
        "default_gpu": "L4",
        "source_fields": [
            {"key": "repo_id", "label": "Hugging Face repo", "type": "string", "required": True,
             "help": "Diffusers repo with model_index.json, e.g. org/Qwen-Image-Edit-2511-4bit."},
            {"key": "revision", "label": "Revision", "type": "string", "default": "main"},
            {"key": "allow_patterns", "label": "Only download files matching", "type": "string_list",
             "help": "Optional glob patterns; leave empty to download the whole repo."},
        ],
        "supports_loras": True,
        "supports_components": True,
        "runtime_fields": [
            {"key": "torch_dtype", "label": "Precision", "type": "select", "options": ["bfloat16", "float16"],
             "default": "bfloat16", "help": "bfloat16 on L4; T4 falls back to float16 automatically."},
            {"key": "enable_cpu_offload", "label": "CPU offload", "type": "bool", "default": False,
             "help": "Keeps parts of the model in system RAM. Needed below ~20 GB VRAM; slower."},
            {"key": "enable_vae_tiling", "label": "VAE tiling", "type": "bool", "default": True,
             "help": "Decodes in tiles to save VRAM."},
            {"key": "quant_skip_modules", "label": "Keep in full precision (NF4 on load)", "type": "string_list",
             "help": "Module names left unquantized when a component transformer is quantized on load."},
            {"key": "transformer_config_overrides", "label": "Transformer config overrides", "type": "json",
             "help": 'e.g. {"zero_cond_t": true} when a converted checkpoint dropped a flag.'},
            {"key": "scheduler_overrides", "label": "Scheduler overrides", "type": "json"},
            {"key": "mode_scheduler_overrides", "label": "Scheduler overrides per toggle", "type": "json",
             "help": 'e.g. {"lightning": {"shift": 1.0}} applied while that toggle is on.'},
        ],
        "default_params": {
            "num_inference_steps": 40, "true_cfg_scale": 4.0, "guidance_scale": 1.0,
            "negative_prompt": " ", "seed": -1, "num_images_per_prompt": 1, "lora_scale": 1.0,
        },
    },
    "wan_i2v": {
        "label": "Image to video (Wan 2.2 I2V, diffusers + GGUF experts)",
        "description": (
            "Animates a start image with Wan 2.2 I2V A14B. Base diffusers repo for the text encoder/VAE "
            "plus two GGUF experts (high/low noise) as a component."
        ),
        "modalities": ["image_to_video"],
        "default_gpu": "L4",
        "source_fields": [
            {"key": "repo_id", "label": "Base diffusers repo", "type": "string", "required": True,
             "help": "e.g. Wan-AI/Wan2.2-I2V-A14B-Diffusers (use allow_patterns to skip its BF16 experts)."},
            {"key": "revision", "label": "Revision", "type": "string", "default": "main"},
            {"key": "allow_patterns", "label": "Only download files matching", "type": "string_list"},
        ],
        "supports_loras": True,
        "supports_components": True,
        "runtime_fields": [
            {"key": "torch_dtype", "label": "Precision", "type": "select", "options": ["bfloat16", "float16"],
             "default": "bfloat16"},
            {"key": "enable_cpu_offload", "label": "CPU offload", "type": "bool", "default": True,
             "help": "Required on 24 GB GPUs: keeps one 14B expert on the GPU at a time."},
            {"key": "enable_vae_tiling", "label": "VAE tiling", "type": "bool", "default": False},
        ],
        "default_params": {
            "num_inference_steps": 40, "guidance_scale": 3.5, "guidance_scale_2": 3.5, "num_frames": 81,
            "fps": 16, "max_area": 399360, "lora_scale": 1.0, "negative_prompt": "", "seed": -1,
        },
    },
    "llama_server": {
        "label": "Chat (GGUF via llama.cpp)",
        "description": (
            "Any GGUF chat model served by llama.cpp's llama-server. Add an mmproj file for image (and "
            "video, on supported models) input."
        ),
        "modalities": ["text_chat", "multimodal_chat"],
        "default_gpu": "L4",
        "source_fields": [
            {"key": "repo_id", "label": "Hugging Face repo", "type": "string", "required": True,
             "help": "A GGUF repo, e.g. org/Model-GGUF."},
            {"key": "revision", "label": "Revision", "type": "string", "default": "main"},
            {"key": "allow_patterns", "label": "Only download files matching", "type": "string_list",
             "help": 'Pick one quantization, e.g. ["*Q4_K_M*.gguf", "*mmproj*.gguf"].'},
            {"key": "entry_model_glob", "label": "Model file", "type": "string", "required": True,
             "help": "Glob for the main GGUF (first shard if split), e.g. *Q4_K_M*.gguf."},
            {"key": "mmproj_glob", "label": "Vision projector (mmproj)", "type": "string",
             "help": "Glob for the mmproj file; enables image input."},
        ],
        "supports_loras": False,
        "supports_components": False,
        "runtime_fields": [
            {"key": "ctx_size", "label": "Context size (tokens)", "type": "int", "default": 32768},
            {"key": "n_gpu_layers", "label": "GPU layers", "type": "int", "default": 99,
             "help": "99 = all layers on the GPU. Lower it if the model does not fit."},
            {"key": "flash_attn", "label": "Flash attention", "type": "select", "options": ["on", "off", "auto"],
             "default": "on"},
            {"key": "threads", "label": "CPU threads", "type": "int", "default": 8},
            {"key": "load_mode", "label": "Load mode", "type": "string", "default": "mmap"},
            {"key": "lazy_mode", "label": "Lazy mode", "type": "string", "default": "on"},
            {"key": "override_tensor", "label": "Tensor override (-ot)", "type": "string",
             "help": "Advanced: keep matching tensors on the CPU, e.g. for large MoE models."},
        ],
        "default_params": {
            "temperature": 0.7, "top_p": 0.9, "top_k": 40, "repeat_penalty": 1.05, "max_tokens": 4096,
            "system_prompt": "You are a helpful assistant.",
        },
    },
    "transformers_pipeline": {
        "label": "Any Hugging Face task (transformers pipeline)",
        "description": (
            "Runs a plain Hugging Face transformers model through transformers.pipeline: speech to text and "
            "text to speech, image and audio classification, object detection, segmentation, depth, captioning, "
            "summarization, translation, embeddings, visual/document question answering, and safetensors text "
            "models. The Category decides what the model does; pick the one the model card lists."
        ),
        "modalities": ["task_pipeline"],
        "default_gpu": "T4",
        "source_fields": [
            {"key": "repo_id", "label": "Hugging Face repo", "type": "string", "required": True,
             "help": "A transformers repo with config.json and safetensors weights, e.g. openai/whisper-small."},
            {"key": "revision", "label": "Revision", "type": "string", "default": "main"},
            {"key": "allow_patterns", "label": "Only download files matching", "type": "string_list",
             "help": 'Skip duplicate weight formats, e.g. ["*.json", "*.txt", "*.safetensors"].'},
        ],
        "supports_loras": False,
        "supports_components": False,
        "runtime_fields": [
            {"key": "torch_dtype", "label": "Precision", "type": "select",
             "options": ["auto", "float16", "bfloat16", "float32"], "default": "auto",
             "help": "auto uses the dtype the checkpoint was saved in. T4 has no bfloat16; it falls back to float16."},
            {"key": "device_map", "label": "Spread over GPU and CPU (device_map)", "type": "bool", "default": False,
             "help": "For models too big for the GPU. Slower. Needs accelerate (installed automatically)."},
            {"key": "trust_remote_code", "label": "Trust remote code", "type": "bool", "default": False,
             "help": "Runs Python code from the model repo on your Colab VM. Only for repos you have read."},
            {"key": "pipeline_task", "label": "Pipeline task override", "type": "string",
             "help": "Use a different supported category than the model's own, e.g. text-to-audio for a TTS model."},
            {"key": "model_kwargs", "label": "Extra model kwargs", "type": "json",
             "help": 'Passed to from_pretrained, e.g. {"attn_implementation": "sdpa"}.'},
        ],
        "default_params": {"max_new_tokens": 256},
    },
}

LORA_FIELDS: list[dict[str, Any]] = [
    {"key": "id", "label": "Name", "type": "string", "required": True},
    {"key": "repo_id", "label": "Hugging Face repo", "type": "string", "required": True},
    {"key": "weight_name", "label": "File", "type": "string", "help": "Needed when the repo has several .safetensors."},
    {"key": "scale", "label": "Strength", "type": "float", "default": 1.0},
    {"key": "label", "label": "UI label", "type": "string"},
    {"key": "scale_param", "label": "Strength slider param", "type": "string",
     "help": "Request param that sets this LoRA's strength, usually lora_scale."},
    {"key": "toggle_param", "label": "On/off toggle param", "type": "string",
     "help": "Boolean param switching it between Strength and 0, e.g. lightning."},
    {"key": "preset", "label": "Params while toggled on", "type": "json"},
    {"key": "preset_off", "label": "Params when toggled off", "type": "json"},
    {"key": "target", "label": "Load into", "type": "select", "options": ["transformer", "transformer_2"],
     "help": "transformer_2 is Wan 2.2's low-noise expert."},
]

COMPONENT_FIELDS: list[dict[str, Any]] = [
    {"key": "id", "label": "Component", "type": "string", "required": True,
     "help": "transformer (replacement diffusers transformer) or gguf (Wan experts)."},
    {"key": "repo_id", "label": "Hugging Face repo", "type": "string", "required": True},
    {"key": "revision", "label": "Revision", "type": "string", "default": "main"},
    {"key": "allow_patterns", "label": "Only download files matching", "type": "string_list"},
]

COMMON_FIELDS: list[dict[str, Any]] = [
    {"key": "id", "label": "Model id", "type": "string", "required": True,
     "help": "Lowercase letters, digits and dashes, e.g. my-image-editor."},
    {"key": "name", "label": "Display name", "type": "string", "required": True},
    {"key": "description", "label": "Description", "type": "string"},
    {"key": "gpu", "label": "GPU", "type": "gpu", "required": True, "help": _GPU_HELP},
    {"key": "fallback_gpus", "label": "Fallback GPUs", "type": "string_list",
     "help": "Tried in order when the main GPU has no capacity, e.g. T4."},
    {"key": "task", "label": "Category", "type": "task",
     "help": "Hugging Face category (pipeline tag), e.g. text-generation. See list_categories for the ones that can run."},
    {"key": "tags", "label": "Tags", "type": "tags",
     "help": "Free-form labels to find models later, e.g. vision, gguf, uncensored, 4-bit. Lowercase; spaces become dashes."},
    {"key": "quantization", "label": "Quantization (label)", "type": "string"},
    {"key": "estimated_vram_gb", "label": "Estimated VRAM (GB)", "type": "float"},
    {"key": "estimated_disk_gb", "label": "Estimated download (GB)", "type": "float"},
]


def adapter_catalog() -> dict[str, Any]:
    return {
        "adapters": {key: {"id": key, **spec} for key, spec in ADAPTERS.items()},
        "common_fields": COMMON_FIELDS,
        "lora_fields": LORA_FIELDS,
        "component_fields": COMPONENT_FIELDS,
    }
