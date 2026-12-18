import inspect

from modal_dojo.frameworks.miles.inkling2_long_context import relative_attention
from modal_dojo.train_recipes.miles_recipe.inkling_2_small import (
    Inkling_2_Small_LoRA_256k_Recipe,
)


def test_attention_bucket_fits_the_query_chunk_and_context():
    recipe = Inkling_2_Small_LoRA_256k_Recipe()
    bucket = int(recipe.train_env_vars["INKLING2_ATTENTION_BUCKET"])
    chunk = inspect.signature(relative_attention).parameters["chunk_size"].default

    assert bucket > 0
    assert bucket % chunk == 0
    assert recipe.max_seq_len % bucket == 0
