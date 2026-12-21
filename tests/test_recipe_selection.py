import base64
import dataclasses
import importlib
import inspect
import pkgutil
from contextlib import nullcontext
from typing import Any

import pytest

from modal_dojo.common.dataset import HuggingFaceDataset
from modal_dojo.common.errors import DojoConfigError
from modal_dojo.common.launcher_utils import (
    get_checkpoint_conversion_policy,
    prepare_launch_config,
)
from modal_dojo.common.models import Qwen3_4B
from modal_dojo.common.models.validation import Framework, _ValidationConfig
from modal_dojo.common.train import TrainConfig
from modal_dojo.train_recipes.base import SAVE_AT_EPOCH_ENDS_ONLY
from modal_dojo.train_recipes.gpu_allocation import (
    validate_megatron_actor_parallelism,
)
from modal_dojo.train_recipes.miles_recipe import MilesRecipe
from modal_dojo.train_recipes.miles_recipe.gemma4_26b_a4b import (
    Gemma4_26B_A4B_Recipe,
)
from modal_dojo.train_recipes.miles_recipe.glm_5_3_flash_lora import (
    GLM_5_3_Flash_LoRA_Recipe,
)
from modal_dojo.train_recipes.miles_recipe.inkling import Inkling_Small_Recipe
from modal_dojo.train_recipes.miles_recipe.moonlight_16b_a3b import (
    Moonlight_16B_A3B_Recipe,
)
from modal_dojo.train_recipes.miles_recipe.qwen3_8_27b import (
    Qwen3_8_27B_Miles_LoRA_Recipe,
)
from modal_dojo.train_recipes.miles_recipe.qwen3_5_4b import (
    Qwen3_5_4B_Miles_Recipe,
)
from modal_dojo.train_recipes.slime_recipe import SlimeRecipe
from modal_dojo.train_recipes.slime_recipe.qwen3_4b import Qwen3_4B_Recipe
from modal_dojo.train_recipes.slime_recipe.qwen3_5_0_8b import (
    Qwen3_5_0_8B_Recipe,
)

_RECIPE_PACKAGES = (
    "modal_dojo.train_recipes.slime_recipe",
    "modal_dojo.train_recipes.miles_recipe",
)

_BASE_RECIPE = {
    Framework.SLIME: SlimeRecipe.get_base_recipe,
    Framework.MILES: MilesRecipe.get_base_recipe,
}


def _dataset() -> HuggingFaceDataset:
    return HuggingFaceDataset(
        hf_repo="some/dataset",
        input_column="prompt",
        output_column="answer",
        input_format="text",
    )


def _config(recipe: SlimeRecipe) -> TrainConfig:
    return TrainConfig(dataset=_dataset(), model=Qwen3_4B(), recipe=recipe)


def _model_recipe_classes() -> list[type[SlimeRecipe | MilesRecipe]]:
    classes = []
    for package_name in _RECIPE_PACKAGES:
        package = importlib.import_module(package_name)
        for module_info in pkgutil.iter_modules(package.__path__, f"{package_name}."):
            if module_info.name.endswith(".recipe"):
                continue
            module = importlib.import_module(module_info.name)
            classes.extend(
                recipe_cls
                for _, recipe_cls in inspect.getmembers(module, inspect.isclass)
                if recipe_cls.__module__ == module.__name__
                and "Recipe" in recipe_cls.__name__
                and issubclass(recipe_cls, (SlimeRecipe, MilesRecipe))
            )
    return classes


@pytest.mark.parametrize(
    "recipe_cls",
    _model_recipe_classes(),
    ids=lambda recipe_cls: recipe_cls.__name__,
)
def test_model_recipes_only_override_framework_defaults(
    recipe_cls: type[SlimeRecipe | MilesRecipe],
) -> None:
    baseline_cls = recipe_cls.__mro__[1]  # mro[1] corresponds to the parent class
    defaults = {}
    for field in dataclasses.fields(baseline_cls):
        if field.default is dataclasses.MISSING:
            if field.default_factory is dataclasses.MISSING:
                continue
            defaults[field.name] = field.default_factory()
        else:
            defaults[field.name] = field.default
    recipe = recipe_cls()
    direct_fields = set(recipe_cls.__annotations__) & defaults.keys()

    redundant = {
        field for field in direct_fields if getattr(recipe, field) == defaults[field]
    }
    assert redundant == set()


def test_gemma_recipe_disables_unsupported_recompute_and_routing_replay() -> None:
    recipe = Gemma4_26B_A4B_Recipe()

    # Recompute rejects Gemma's tuple decoder output. Routing replay expects
    # num_experts_per_tok, which Gemma names top_k_experts.
    assert recipe.recompute_granularity is None
    assert recipe.recompute_method is None
    assert recipe.recompute_num_layers is None
    assert recipe.use_rollout_routing_replay is False


@pytest.mark.parametrize(
    "config",
    _ValidationConfig.select(),
    ids=lambda config: config.name,
)
def test_registered_recipe_batch_sizes_divide_data_parallel(
    config: _ValidationConfig,
) -> None:
    recipe = _BASE_RECIPE[config.framework](config.model_config())
    assert recipe is not None
    validate_megatron_actor_parallelism(recipe)

    world = recipe.actor_num_nodes * recipe.actor_num_gpus_per_node
    model_parallel = (
        (getattr(recipe, "tensor_model_parallel_size", 1) or 1)
        * (getattr(recipe, "pipeline_model_parallel_size", 1) or 1)
        * (getattr(recipe, "context_parallel_size", 1) or 1)
    )
    dp = world // model_parallel
    micro = getattr(recipe, "micro_batch_size", None) or 1
    global_batch_size = getattr(recipe, "global_batch_size", None)
    samples = recipe.rollout_batch_size * recipe.n_samples_per_prompt
    if global_batch_size:
        assert global_batch_size % (micro * dp) == 0
        assert samples % global_batch_size == 0

    if isinstance(recipe, MilesRecipe):
        convert_nodes, convert_nproc, _ = get_checkpoint_conversion_policy(recipe)
        assert convert_nodes * convert_nproc <= world


def test_slime_recipe_is_constructible_without_kwargs() -> None:
    SlimeRecipe()
    assert SlimeRecipe(num_rollout=7)._fields()["save_interval"] == 7
    assert "--save-interval" not in SlimeRecipe(save=None).cli_args()
    assert "--save-interval" in SlimeRecipe().cli_args()


def test_generic_recipe_uses_framework_defaults_for_known_model() -> None:
    config = _config(SlimeRecipe())

    recipe = config._prepare_recipe()
    assert recipe.gpu_type == "H100"
    assert recipe.tensor_model_parallel_size == 1
    assert recipe.rollout_num_gpus_per_engine == 1
    assert recipe.colocate is True
    assert recipe.num_rollout == 1
    assert recipe.n_samples_per_prompt == 2
    assert recipe.rollout_batch_size == 2


def test_miles_recipe_uses_shared_sampling_defaults() -> None:
    recipe = MilesRecipe()

    assert recipe.n_samples_per_prompt == 2
    assert MilesRecipe(num_rollout=7)._fields()["save_interval"] == 7
    assert recipe.rollout_batch_size == 2


@pytest.mark.parametrize("recipe_cls", [SlimeRecipe, MilesRecipe])
def test_save_interval_follows_extra_config_num_rollout(recipe_cls, tmp_path) -> None:
    recipe = recipe_cls(num_rollout=1, extra_config={"num_rollout": 10})
    assert recipe._fields()["save_interval"] == 10

    prepare_launch_config(
        recipe, None, str(tmp_path), yaml_config_fields=("extra_config",)
    )
    assert recipe._fields()["save_interval"] == 10


def _inkling_image_patch_sources(recipe: MilesRecipe) -> list[str]:
    sources = []
    for cmd in recipe.image_run_commands:
        parts = cmd.split()
        if len(parts) >= 2 and "base64" in cmd:
            sources.append(base64.b64decode(parts[1]).decode())
    return sources


def test_inkling_patches_router_startup_timeout() -> None:
    recipe = Inkling_Small_Recipe(image_run_commands=["echo extra"])
    sources = _inkling_image_patch_sources(recipe)
    assert any("PATCHED_ROUTER_STARTUP_TIMEOUT" in src for src in sources)
    assert any("PATCHED_QKVR_CPU_MERGE" in src for src in sources)
    assert "echo extra" in recipe.image_run_commands


def test_model_recipe_uses_its_class_defaults() -> None:
    recipe = _config(Qwen3_4B_Recipe())._prepare_recipe()

    assert recipe.actor_num_gpus_per_node == 1
    assert recipe.max_tokens_per_gpu == 8192


def test_prepare_recipe_does_not_mutate_stored_launch_callables() -> None:
    def image_overlay(image: Any) -> Any:
        return image

    def custom_rm_function(*args: Any, **kwargs: Any) -> float:
        return 1.0

    recipe = SlimeRecipe(
        image_overlay=image_overlay,
        custom_rm_function=custom_rm_function,
    )
    config = _config(recipe)

    first = config._prepare_recipe()
    first.image_overlay = None
    first.custom_rm_function = None
    second = config._prepare_recipe()

    assert recipe.image_overlay is image_overlay
    assert recipe.custom_rm_function is custom_rm_function
    assert second.image_overlay is image_overlay
    assert second.custom_rm_function is custom_rm_function


@pytest.mark.parametrize(
    ("recipe_cls", "framework"), [(SlimeRecipe, "slime"), (MilesRecipe, "miles")]
)
def test_sft_loss_emits_native_sft_flags(recipe_cls, framework) -> None:
    recipe = recipe_cls(global_batch_size=8, n_samples_per_prompt=4, num_epoch=3)
    assert "--loss-type" not in recipe.cli_args(dataset=_dataset())
    recipe.loss_type = "sft_loss"
    args = recipe.cli_args(dataset=_dataset())
    values = dict(zip(args, args[1:]))
    assert values["--loss-type"] == "sft_loss"
    assert values["--rollout-function-path"] == (
        f"{framework}.rollout.sft_rollout.generate_rollout"
    )
    assert values["--n-samples-per-prompt"] == "1"
    assert values["--rollout-batch-size"] == "8"
    assert "--loss-mask-type" not in args
    assert {"--debug-train-only", "--disable-compute-advantages-and-returns"} <= set(
        args
    )
    assert not {"--apply-chat-template", "--num-rollout", "--colocate"} & set(args)
    assert values["--save-interval"] == str(SAVE_AT_EPOCH_ENDS_ONLY)
    assert recipe.gpu_allocation.rollout_gpus == 0
    assert recipe.train_async is (recipe_cls is MilesRecipe)


@pytest.mark.parametrize("recipe_cls", [SlimeRecipe, MilesRecipe])
def test_extra_config_num_epoch_skips_rollout_save_interval(recipe_cls) -> None:
    recipe = recipe_cls(
        loss_type="sft_loss",
        num_rollout=1,
        extra_config={"num_epoch": 3},
    )
    args = recipe.cli_args(dataset=_dataset())
    assert args[args.index("--save-interval") + 1] == str(SAVE_AT_EPOCH_ENDS_ONLY)
    assert "--num-rollout" not in args


def test_sft_qwen35_emits_loss_mask_type_qwen3_5() -> None:
    assert "--loss-mask-type" not in Qwen3_5_0_8B_Recipe().cli_args(dataset=_dataset())
    sft_args = Qwen3_5_0_8B_Recipe(loss_type="sft_loss").cli_args(dataset=_dataset())
    assert dict(zip(sft_args, sft_args[1:]))["--loss-mask-type"] == "qwen3_5"


def test_sft_none_global_batch_size_uses_rollout_batch_size() -> None:
    recipe = Moonlight_16B_A3B_Recipe(loss_type="sft_loss")
    assert recipe.global_batch_size is None
    args = recipe.cli_args(dataset=_dataset())
    values = dict(zip(args, args[1:]))
    assert values["--global-batch-size"] == str(recipe.rollout_batch_size)
    assert values["--rollout-batch-size"] == str(recipe.rollout_batch_size)


def test_miles_qwen35_sft_raises() -> None:
    recipe = Qwen3_5_4B_Miles_Recipe(loss_type="sft_loss")
    with pytest.raises(DojoConfigError, match="qwen3_5"):
        recipe.cli_args(dataset=_dataset())


@pytest.mark.parametrize("loss_type", ["policy_loss", "sft_loss"])
@pytest.mark.parametrize("native_override", [False, True])
def test_miles_preserves_custom_rollout_after_materialization(
    tmp_path, loss_type, native_override
) -> None:
    path = "harness.sft_rollout.generate_rollout"
    recipe = MilesRecipe(
        loss_type=loss_type,
        rollout_function="harness.other.generate_rollout" if native_override else path,
        extra_config={"rollout_function_path": path} if native_override else None,
    )
    for materialized in (False, True):
        if materialized:
            prepare_launch_config(
                recipe, None, str(tmp_path), yaml_config_fields=("extra_config",)
            )
        args = recipe.cli_args()
        # Miles applies the YAML last; the CLI repeats it so Miles registers
        # the same function's arguments while parsing.
        assert args[args.index("--rollout-function-path") + 1] == path
        if native_override:
            assert recipe._escape_hatch_values()["rollout_function_path"] == path


@pytest.mark.parametrize(
    "kwargs",
    [
        {"rollout_function": "harness.sft_rollout.generate_rollout"},
        {"extra_config": {"rollout_function_path": "harness.sft.generate_rollout"}},
    ],
)
def test_miles_pretokenized_conflicts_with_custom_rollout(kwargs) -> None:
    recipe = MilesRecipe(loss_type="sft_loss", loss_mask_type="pretokenized", **kwargs)
    # The launcher's dataset choice and the emitted rollout function share this check.
    with pytest.raises(DojoConfigError, match="pretokenized"):
        recipe._sft_replays_tokens()
    with pytest.raises(DojoConfigError, match="pretokenized"):
        recipe.cli_args()


def test_miles_sequence_limit_matches_replay() -> None:
    from modal_dojo.train_recipes.miles_recipe.qwen4_35b import (
        Qwen4_35B_Miles_LoRA_Recipe,
    )

    assert MilesRecipe()._sequence_limit() is None
    hatch = MilesRecipe(extra_config={"rollout_max_context_len": 2048})
    assert hatch._sequence_limit() == 2048
    assert Qwen3_8_27B_Miles_LoRA_Recipe()._sequence_limit() == 131072
    assert Qwen4_35B_Miles_LoRA_Recipe()._sequence_limit() == 131072


def test_miles_qwen3_8_sft_needs_replay_and_disables_fully_async(tmp_path) -> None:
    import yaml

    with pytest.raises(DojoConfigError, match="qwen3_5"):
        Qwen3_8_27B_Miles_LoRA_Recipe(loss_type="sft_loss").cli_args()
    rl_args = Qwen3_8_27B_Miles_LoRA_Recipe().cli_args()
    assert "--fully-async" in rl_args
    recipe = Qwen3_8_27B_Miles_LoRA_Recipe(
        loss_type="sft_loss", loss_mask_type="pretokenized"
    )
    for materialized in (False, True):
        if materialized:
            prepare_launch_config(
                recipe, None, str(tmp_path), yaml_config_fields=("extra_config",)
            )
            with open(recipe.extra_config) as stream:
                assert yaml.safe_load(stream)["fully_async"] is False
        args = recipe.cli_args()
        assert "--fully-async" not in args
        assert (
            args[args.index("--rollout-function-path") + 1]
            == "modal_dojo.frameworks.miles.sft_rollout.generate_rollout"
        )


def test_miles_qwen35_sft_allows_harness_token_replay() -> None:
    recipe = Qwen3_5_4B_Miles_Recipe(
        loss_type="sft_loss", rollout_function="harness.sft_rollout.generate_rollout"
    )
    assert recipe._fields()["rollout_function_path"] == recipe.rollout_function


@pytest.mark.parametrize("empty_path", [None, ""])
def test_empty_native_rollout_override_keeps_sft_default(tmp_path, empty_path):
    import yaml

    recipe = MilesRecipe(
        loss_type="sft_loss", extra_config={"rollout_function_path": empty_path}
    )
    prepare_launch_config(
        recipe, None, str(tmp_path), yaml_config_fields=("extra_config",)
    )
    assert (
        recipe._fields()["rollout_function_path"]
        == "miles.rollout.sft_rollout.generate_rollout"
    )
    with open(recipe.extra_config) as stream:
        assert "rollout_function_path" not in yaml.safe_load(stream)


@pytest.mark.parametrize("inline_override", [False, True])
def test_miles_pretokenized_mode_survives_materialization(tmp_path, inline_override):
    import yaml

    kwargs = (
        {"extra_config": {"loss_mask_type": "pretokenized"}}
        if inline_override
        else {"loss_mask_type": "pretokenized"}
    )
    recipe = Qwen3_5_4B_Miles_Recipe(loss_type="sft_loss", **kwargs)
    for materialized in (False, True):
        if materialized:
            prepare_launch_config(
                recipe, None, str(tmp_path), yaml_config_fields=("extra_config",)
            )
            with open(recipe.extra_config) as stream:
                assert "loss_mask_type" not in yaml.safe_load(stream)
        args = recipe.cli_args()
        assert "--loss-mask-type" not in args
        assert "--apply-chat-template" not in args
        assert (
            args[args.index("--rollout-function-path") + 1]
            == "modal_dojo.frameworks.miles.sft_rollout.generate_rollout"
        )
        assert recipe._pretokenized_sft
        assert "modal_dojo_sft_pretokenized" not in recipe._escape_hatch_values()


def test_miles_can_override_materialized_pretokenized_mode(tmp_path):
    from modal_dojo.common.launcher_utils import set_escape_hatch_value

    recipe = MilesRecipe(
        loss_type="sft_loss", extra_config={"loss_mask_type": "pretokenized"}
    )
    prepare_launch_config(
        recipe, None, str(tmp_path), yaml_config_fields=("extra_config",)
    )
    set_escape_hatch_value(recipe, "loss_mask_type", "qwen3")
    assert not recipe._pretokenized_sft
    assert (
        recipe._fields()["rollout_function_path"]
        == "miles.rollout.sft_rollout.generate_rollout"
    )
    assert recipe._fields()["loss_mask_type"] == "qwen3"


def test_miles_repeated_materialization_rederives_sft_settings(tmp_path):
    import yaml

    recipe = MilesRecipe(loss_type="sft_loss", loss_mask_type="pretokenized")
    prepare_launch_config(
        recipe, None, str(tmp_path), yaml_config_fields=("extra_config",)
    )
    recipe.loss_type = "policy_loss"
    recipe.loss_mask_type = "qwen"
    recipe.rollout_shuffle = True
    prepare_launch_config(
        recipe, None, str(tmp_path), yaml_config_fields=("extra_config",)
    )
    with open(recipe.extra_config) as stream:
        assert not yaml.safe_load(stream)
    assert not recipe._pretokenized_sft


@pytest.mark.parametrize("inline_config", [False, True])
def test_miles_sft_materializes_trainer_only_settings(tmp_path, inline_config) -> None:
    import yaml

    original = {"use_rollout_logprobs": True, "use_tis": True, "sentinel": "keep"}
    recipe = MilesRecipe(
        loss_type="sft_loss",
        lora_rank=32,
        rollout_shuffle=False,
        extra_config=dict(original) if inline_config else None,
    )
    expected = {
        "use_rollout_logprobs": False,
        "get_mismatch_metrics": False,
        "rewards_normalization": False,
        "use_rollout_routing_replay": False,
        "use_tis": False,
        "lora_train_only": True,
        "rollout_shuffle": False,
    }
    config = recipe._fields()["custom_config_path"]
    assert {key: config[key] for key in expected} == expected
    assert recipe.extra_config == (original if inline_config else None)
    # Inspecting SFT must not persist its derived settings into a reusable preset.
    recipe.loss_type = "policy_loss"
    assert recipe._escape_hatch_values() == (original if inline_config else {})
    recipe.loss_type = "sft_loss"
    prepare_launch_config(
        recipe, None, str(tmp_path), yaml_config_fields=("extra_config",)
    )
    with open(recipe.extra_config) as stream:
        config = yaml.safe_load(stream)
    assert {key: config[key] for key in expected} == expected
    if inline_config:
        assert config["sentinel"] == "keep"
    args = recipe.cli_args()
    assert args[args.index("--custom-config-path") + 1] == recipe.extra_config
    assert "--use-tis" not in args and "--use-rollout-routing-replay" not in args


def test_sft_extra_config_batch_keeps_rollout_in_sync() -> None:
    recipe = SlimeRecipe(
        loss_type="sft_loss",
        global_batch_size=4,
        extra_config={"global_batch_size": 8},
    )
    args = recipe.cli_args(dataset=_dataset())
    assert dict(zip(args, args[1:]))["--rollout-batch-size"] == "8"


def test_sft_extra_config_conflicting_batches_raise() -> None:
    recipe = SlimeRecipe(
        loss_type="sft_loss",
        extra_config={"global_batch_size": 8, "rollout_batch_size": 4},
    )
    with pytest.raises(DojoConfigError, match="must match"):
        recipe.cli_args(dataset=_dataset())


@pytest.mark.parametrize("recipe_cls", [SlimeRecipe, MilesRecipe])
@pytest.mark.parametrize(
    ("field_loss", "hatch_loss", "expectation"),
    [
        (
            "sft_loss",
            "sft_loss",
            pytest.raises(DojoConfigError, match="loss_type on the recipe field"),
        ),
        (
            "policy_loss",
            "sft_loss",
            pytest.raises(DojoConfigError, match="loss_type on the recipe field"),
        ),
        (
            "sft_loss",
            "custom_loss",
            pytest.raises(DojoConfigError, match="loss_type on the recipe field"),
        ),
        ("policy_loss", "custom_loss", nullcontext()),
    ],
)
def test_extra_config_loss_type_raises(
    recipe_cls, field_loss, hatch_loss, expectation
) -> None:
    recipe = recipe_cls(loss_type=field_loss, extra_config={"loss_type": hatch_loss})
    with expectation:
        recipe.cli_args(dataset=_dataset())


@pytest.mark.parametrize("recipe_cls", [SlimeRecipe, MilesRecipe])
@pytest.mark.parametrize(
    ("colocate", "expectation"),
    [
        (True, pytest.raises(DojoConfigError, match="colocate")),
        (False, nullcontext()),
    ],
)
def test_sft_extra_config_forced_override(recipe_cls, colocate, expectation) -> None:
    recipe = recipe_cls(loss_type="sft_loss", extra_config={"colocate": colocate})
    with expectation:
        recipe.cli_args(dataset=_dataset())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"use_session_server": False},
        {"extra_config": {"use_session_server": False}},
    ],
)
def test_glm53_tito_without_session_server_raises(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="requires use_session_server"):
        GLM_5_3_Flash_LoRA_Recipe(loss_type="sft_loss", **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"use_session_server": False, "tito_model": "default"},
        {"extra_config": {"use_session_server": False, "tito_model": "default"}},
    ],
)
def test_glm53_tito_session_server_valid_combinations(kwargs: dict[str, Any]) -> None:
    GLM_5_3_Flash_LoRA_Recipe(loss_type="sft_loss", **kwargs)


def test_run_record_folds_escape_hatch_into_the_flags_it_overrides() -> None:
    import modal_dojo
    from modal_dojo.common.launcher_utils import serialize_recipe_params

    recipe = modal_dojo.SlimeRecipe(
        extra_config={"rollout_max_response_len": 2048, "micro_batch_size": 1}
    )
    params = serialize_recipe_params(recipe)
    assert params["rollout_max_response_len"] == 2048
    assert params["micro_batch_size"] == 1
    assert "custom_config_path" not in params
    assert "extra_config" not in params


def test_cli_args_emit_an_escape_hatch_field_as_its_own_flag_once() -> None:
    import modal_dojo

    recipe = modal_dojo.SlimeRecipe(
        rollout_max_response_len=4096,
        extra_config={"rollout_max_response_len": 2048, "not_a_recipe_field": 7},
    )
    args = recipe.cli_args()
    assert args.count("--rollout-max-response-len") == 1
    assert args[args.index("--rollout-max-response-len") + 1] == "2048"
    assert "--not-a-recipe-field" not in args
    assert "--custom-config-path" in args
