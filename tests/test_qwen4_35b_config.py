import json

import pytest

from modal_dojo import DojoConfigError, Qwen4_35B, Qwen4_35B_Miles_Recipe
from modal_dojo.frameworks.miles.modal_helpers.utils import (
    build_train_cmd,
    get_checkpoint_conversion_policy,
)
from modal_dojo.train_recipes.miles_recipe import MilesRecipe


def test_qwen4_uses_upstream_miles_args_for_training_and_conversion() -> None:
    model = Qwen4_35B()
    recipe = Qwen4_35B_Miles_Recipe()

    assert recipe.model_config_class is Qwen4_35B
    assert isinstance(MilesRecipe.get_base_recipe(model), Qwen4_35B_Miles_Recipe)
    assert recipe.rm_type == "math"
    assert recipe.gpu_type == "H200"
    assert recipe.colocate is True
    assert recipe.gpu_allocation.total_nodes == 1
    assert recipe.gpu_allocation.total_gpus == 4
    assert recipe.gpu_allocation.actor_gpus == 4
    assert recipe.gpu_allocation.rollout_gpus == 0
    assert recipe.rollout_num_gpus_per_engine == 2

    cmd = build_train_cmd(recipe, "/root/miles", model=model)
    assert "model_args_utils.py qwen4-35B-A3B" in cmd
    args = recipe.cli_args(model=model)
    for flag, value in (
        ("--model-name", "qwen4_exp"),
        ("--tensor-model-parallel-size", "1"),
        ("--expert-model-parallel-size", "4"),
        ("--sglang-ep-size", "2"),
    ):
        assert args[args.index(flag) + 1] == value
    assert json.loads(args[args.index("--apply-chat-template-kwargs") + 1]) == {
        "enable_thinking": True
    }
    assert "--use-rollout-routing-replay" in args
    assert "--optimizer-cpu-offload" in args

    nodes, ranks, convert_args = get_checkpoint_conversion_policy(recipe, model=model)
    assert (nodes, ranks) == (1, 2)
    assert recipe.convert_ephemeral_disk_mb == 512 * 1024
    assert "--tensor-model-parallel-size 2" in convert_args
    assert "--pipeline-model-parallel-size 1" in convert_args


def test_qwen4_recipe_rejects_sft() -> None:
    with pytest.raises(DojoConfigError, match="supports policy training only"):
        Qwen4_35B_Miles_Recipe(loss_type="sft_loss").cli_args(model=Qwen4_35B())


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
