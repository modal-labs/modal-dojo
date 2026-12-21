import pytest

from modal_dojo import (
    DojoConfigError,
    Qwen4_35B,
    Qwen4_35B_Miles_LoRA_256k_Recipe,
    Qwen4_35B_Miles_LoRA_Recipe,
)
from modal_dojo.frameworks.miles.modal_helpers.utils import (
    build_train_cmd,
    get_checkpoint_conversion_policy,
)
from modal_dojo.train_recipes.miles_recipe import MilesRecipe


def test_qwen4_lora_recipe_trains_tp2_async_on_two_nodes() -> None:
    model = Qwen4_35B()
    recipe = Qwen4_35B_Miles_LoRA_Recipe()

    assert recipe.model_config_class is Qwen4_35B
    assert isinstance(MilesRecipe.get_base_recipe(model), Qwen4_35B_Miles_LoRA_Recipe)
    assert recipe.gpu_allocation.total_nodes == 2
    assert recipe.gpu_allocation.actor_gpus == 8
    assert recipe.gpu_allocation.rollout_gpus == 8
    assert recipe.environment["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    assert len(recipe.image_run_commands) == 5

    cmd = build_train_cmd(recipe, "/root/miles", model=model)
    assert "model_args_utils.py qwen4-35B-A3B" in cmd
    nodes, ranks, convert_args = get_checkpoint_conversion_policy(recipe, model=model)
    assert (nodes, ranks) == (1, 2)
    assert "--tensor-model-parallel-size 2" in convert_args

    args = recipe.cli_args(model=model)
    for flag, value in (
        ("--model-name", "qwen4_exp"),
        ("--tensor-model-parallel-size", "2"),
        ("--expert-model-parallel-size", "4"),
        ("--sglang-ep-size", "2"),
        ("--lora-rank", "16"),
        ("--max-seq-len", "131072"),
        ("--rollout-max-prompt-len", "98304"),
        ("--log-probs-backend", "fused"),
    ):
        assert args[args.index(flag) + 1] == value
    assert "--fully-async" in args
    assert "--use-tis" in args
    assert "--skip-actor-forward-only" in args
    assert "--custom-megatron-before-log-prob-hook-path" not in args
    assert "--custom-megatron-before-train-step-hook-path" in args
    assert "--use-rollout-routing-replay" in args
    assert "--sglang-disable-radix-cache" not in args


def test_qwen4_lora_256k_recipe_keeps_layer_inputs_on_cpu() -> None:
    recipe = Qwen4_35B_Miles_LoRA_256k_Recipe()

    assert recipe.image_run_commands[:-2] == (
        Qwen4_35B_Miles_LoRA_Recipe().image_run_commands
    )
    assert len(recipe.image_run_commands) == 7

    args = recipe.cli_args(model=Qwen4_35B())
    for flag, value in (
        ("--tensor-model-parallel-size", "2"),
        ("--max-seq-len", "262144"),
        ("--rollout-max-prompt-len", "229376"),
        ("--sglang-context-length", "262144"),
        ("--log-probs-backend", "fused_lm_head"),
    ):
        assert args[args.index(flag) + 1] == value


def test_skip_actor_forward_only_drops_the_log_prob_hook() -> None:
    model = Qwen4_35B()
    args = Qwen4_35B_Miles_LoRA_Recipe(skip_actor_forward_only=False).cli_args(
        model=model
    )
    assert "--skip-actor-forward-only" not in args
    assert "--custom-megatron-before-log-prob-hook-path" in args

    with pytest.raises(DojoConfigError, match="skip_actor_forward_only"):
        Qwen4_35B_Miles_LoRA_Recipe(
            custom_megatron_before_log_prob_hook="my_hooks.before_log_prob",
        )


def test_qwen4_parses_prefilled_thinking_and_xml_calls() -> None:
    parsed = Qwen4_35B().parse_response(
        "Check the date.</think>I'll look it up.\n"
        "<tool_call>\n<function=search>\n"
        "<parameter=query>\nrelease date\n</parameter>\n"
        "<parameter=limit>\n2\n</parameter>\n"
        "</function>\n</tool_call><|im_end|>"
    )

    assert parsed.thinking == "Check the date."
    assert parsed.content == "I'll look it up."
    assert len(parsed.tool_calls) == 1
    assert parsed.tool_calls[0].name == "search"
    assert parsed.tool_calls[0].arguments == {"query": "release date", "limit": 2}
