"""Validating a model by running base training on miles."""

from __future__ import annotations

from modal_dojo.common.dataset import (
    DatasetConfig,
    HuggingFaceDataset,
    MultimodalDataset,
)
from modal_dojo.common.errors import DojoConfigError
from modal_dojo.common.models import Inkling_2_Mini, Inkling_2_Small, ModelConfig
from modal_dojo.common.models.qwen3_asr_1_7b import Qwen3_ASR_1_7B
import modal_dojo.train_recipes.miles_recipe as miles_recipes
from modal_dojo.train_recipes.miles_recipe import MilesRecipe

VALIDATION_EPHEMERAL_DISK_MIB = 2_097_152


class LibriSpeechASRDataset(MultimodalDataset):
    hf_repo = "hf-internal-testing/librispeech_asr_dummy"
    hf_config = "clean"
    hf_split = "validation"

    _INSTRUCTION = (
        "<audio>\nTranscribe the speech to text. Respond with only the transcript."
    )

    def __init__(self, *, n_rows: int = 8):
        self.n_rows = n_rows
        super().__init__(modality="audio")

    def apply_chat_template(self) -> bool:
        return False

    def source_rows(self):
        import base64 as b64
        import io

        import soundfile as sf
        from datasets import Audio, load_dataset

        ds = load_dataset(self.hf_repo, self.hf_config, split=self.hf_split)
        ds = ds.select(range(min(self.n_rows, len(ds))))
        ds = ds.cast_column("audio", Audio(decode=False))
        for ex in ds:
            audio = ex["audio"]
            data = (
                audio["bytes"]
                if audio.get("bytes")
                else open(audio["path"], "rb").read()
            )
            arr, sr = sf.read(io.BytesIO(data))
            buf = io.BytesIO()
            sf.write(buf, arr, sr, format="WAV")
            data_uri = "data:audio/wav;base64," + b64.b64encode(buf.getvalue()).decode(
                "ascii"
            )
            yield {
                "prompt": self._INSTRUCTION,
                "media": data_uri,
                "label": ex["text"].lower().strip(),
            }


def resolve_miles_recipe(
    model_config: ModelConfig, recipe_name: str | None = None
) -> MilesRecipe | None:
    if recipe_name is None:
        return MilesRecipe.get_base_recipe(model_config)
    recipe_cls = getattr(miles_recipes, recipe_name, None)
    if not isinstance(recipe_cls, type) or not issubclass(recipe_cls, MilesRecipe):
        raise DojoConfigError(f"unknown miles recipe {recipe_name!r}")
    recipe = recipe_cls()
    if not isinstance(model_config, recipe.model_config_class):
        raise DojoConfigError(
            f"miles recipe {recipe_name!r} does not train {model_config.model_name!r}"
        )
    return recipe


def build_miles_validation(
    model_config: ModelConfig,
    step_count: int,
    *,
    loss_type: str = "policy_loss",
    recipe_name: str | None = None,
) -> tuple[MilesRecipe, DatasetConfig]:
    """The model's base miles recipe and its validation dataset.

    Math-RL recipes validate against DAPO-Math-17k. Every rollout step consumes
    ``rollout_batch_size`` prompts, so materialize enough for the whole run
    rather than assuming the loader wraps epochs. SFT entries train on a
    short conversation slice instead.

    The recipe is used as it comes out of ``get_base_recipe``, image included:
    the image a miles model trains on belongs in ``MilesRecipe``, not in the
    validation harness.
    """
    recipe = resolve_miles_recipe(model_config, recipe_name)
    if recipe is None:
        raise DojoConfigError(
            f"no base miles recipe for model {model_config.model_name!r}, "
            "which is registered as a miles validation target"
        )
    train_function_kwargs = dict(recipe.train_function_kwargs or {})
    train_function_kwargs.setdefault("ephemeral_disk", VALIDATION_EPHEMERAL_DISK_MIB)
    recipe.train_function_kwargs = train_function_kwargs
    if loss_type == "sft_loss":
        recipe.loss_type = "sft_loss"
        batch_size = (
            recipe.global_batch_size
            if recipe.global_batch_size is not None
            else recipe.rollout_batch_size
        )
        n_rows = batch_size * step_count
        return recipe, HuggingFaceDataset(
            "HuggingFaceH4/no_robots",
            hf_split=f"train[:{n_rows}]",
            input_column="messages",
            input_format="messages",
            always_download=True,
        )

    recipe.skip_eval_before_train = True
    # Inkling's native math scorer understands its response format.
    recipe.rm_type = (
        "math"
        if isinstance(model_config, (Inkling_2_Mini, Inkling_2_Small))
        else "deepscaler"
    )
    if isinstance(model_config, Qwen3_ASR_1_7B):
        return recipe, LibriSpeechASRDataset(n_rows=8)

    prompts_per_step = max(
        recipe.rollout_batch_size, recipe.over_sampling_batch_size or 0
    )
    n_rows = prompts_per_step * step_count
    return recipe, HuggingFaceDataset(
        "zhuzilin/dapo-math-17k",
        hf_split=f"train[:{n_rows}]",
        input_column="prompt",
        output_column="label",
        input_format="messages",
        always_download=True,
    )
