import pytest

from modal_dojo.common.dataset import HuggingFaceDataset


def test_deepseek_v41_flash_1017_lora_32k_routes_overrides(monkeypatch):
    pytest.importorskip("tinker_cookbook")
    from modal_dojo.train_recipes.spindle_recipe import (
        deepseek_v41_flash_1017_lora_32k,
    )

    monkeypatch.delenv("TINKER_BASE_URL", raising=False)
    dataset = HuggingFaceDataset(
        "zhuzilin/dapo-math-17k",
        input_column="prompt",
        output_column="label",
        input_format="messages",
    )
    recipe = deepseek_v41_flash_1017_lora_32k(
        dataset,
        lambda response, label: 0.0,
        group_size=8,
        learning_rate=5e-5,
        base_url="https://example.modal.run",
        api_key="key",
        max_retries=1,
        context_length=65536,
    )
    config = recipe.program.config
    assert (config.model_name, config.renderer_name) == (
        "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        "deepseekv4_1",
    )
    assert (config.lora_rank, config.max_tokens, config.learning_rate) == (
        32,
        28672,
        5e-5,
    )
    assert config.loss_fn_config == {
        "clip_low_threshold": 0.8,
        "clip_high_threshold": 1.28,
    }
    assert (config.dataset_builder.batch_size, config.dataset_builder.group_size) == (
        8,
        8,
    )
    assert config.base_url == recipe.base_url == "https://example.modal.run"
    assert (recipe.max_retries, recipe.requirements.context_length) == (1, 65536)
