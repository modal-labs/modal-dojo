import pytest

from modal_dojo.train_recipes.miles_recipe.recipe import MilesRecipe


def test_sglang_1_translates_legacy_flags_after_recipe_overrides():
    recipe = MilesRecipe(
        sglang_disable_cuda_graph=True,
        sglang_enable_dp_attention=True,
        sglang_dp_size=2,
        extra_config={"sglang_dp_size": 4},
        sglang_cuda_graph_bs=[1, 4],
    )
    args = recipe.cli_args()
    assert "--sglang-disable-decode-cuda-graph" in args
    assert "--sglang-disable-prefill-cuda-graph" in args
    assert args[args.index("--sglang-attn-dp-size") + 1] == "4"
    assert "--sglang-cuda-graph-bs-decode" in args
    assert "--sglang-enable-dp-attention" not in args
    assert "--sglang-dp-size" not in args


def test_sglang_1_preserves_independent_dp_size():
    args = MilesRecipe(sglang_dp_size=1).cli_args()
    assert args[args.index("--sglang-dp-size") + 1] == "1"
    assert "--sglang-attn-dp-size" not in args


def test_upstream_and_mirror_use_identical_sglang_flags():
    mirror = MilesRecipe(sglang_disable_cuda_graph=True)
    tag, digest = mirror.docker_image.split("@")
    assert tag == "modalresearch/miles:dojo-dev-202612032035"
    upstream = MilesRecipe(
        docker_image=f"radixark/miles:dev-202612032035@{digest}",
        sglang_disable_cuda_graph=True,
    )
    assert upstream.cli_args() == mirror.cli_args()


def test_sglang_1_rejects_conflicting_attention_widths():
    with pytest.raises(ValueError, match="Conflicting SGLang attention DP sizes"):
        MilesRecipe(
            sglang_enable_dp_attention=True, sglang_dp_size=2, sglang_attn_dp_size=4
        ).cli_args()


def test_specialized_legacy_image_keeps_its_flag_names():
    args = MilesRecipe(
        docker_image="custom/miles:legacy", sglang_disable_cuda_graph=True
    ).cli_args()
    assert "--sglang-disable-cuda-graph" in args
    assert "--sglang-disable-decode-cuda-graph" not in args


def test_materialized_dp_override_does_not_enable_engine_replication(tmp_path):
    import yaml

    from modal_dojo.frameworks.miles.modal_helpers.utils import prepare_miles_config

    recipe = MilesRecipe(
        sglang_enable_dp_attention=True,
        sglang_dp_size=2,
        extra_config={"sglang_dp_size": 4, "rollout_max_context_len": 8192},
    )
    prepare_miles_config(recipe, None, str(tmp_path))
    config = yaml.safe_load((tmp_path / "extra_config.yaml").read_text())
    assert config == {"max_seq_len": 8192}
    args = recipe.cli_args()
    assert args[args.index("--sglang-attn-dp-size") + 1] == "4"
    assert "--sglang-dp-size" not in args
