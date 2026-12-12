"""Inference adapter registry."""

from __future__ import annotations

from worker.base import BaseModelAdapter


def create_adapter(adapter_id: str) -> BaseModelAdapter:
    if adapter_id == "qwen_image_edit":
        from worker.adapters.qwen_image_edit import QwenImageEditAdapter

        return QwenImageEditAdapter()
    if adapter_id == "wan_i2v":
        from worker.adapters.wan_i2v import WanI2VAdapter

        return WanI2VAdapter()
    if adapter_id == "llama_server":
        from worker.adapters.llama_server import LlamaServerAdapter

        return LlamaServerAdapter()
    if adapter_id == "transformers_pipeline":
        from worker.adapters.transformers_pipeline import TransformersPipelineAdapter

        return TransformersPipelineAdapter()
    if adapter_id == "mock_echo":
        from worker.adapters.mock_echo import MockEchoAdapter

        return MockEchoAdapter()
    raise KeyError(f"Unsupported adapter_id: '{adapter_id}'")
