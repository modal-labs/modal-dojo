import json
import pickle
from types import SimpleNamespace

import pytest

from modal_dojo.common.dataset import (
    _SFT_REPLAY_PROMPT_KEY,
    DatasetConfig,
    HuggingFaceDataset,
    _SftDataset,
)
from modal_dojo.common.errors import DojoConfigError
from modal_dojo.common.sft_replay import validate_pretokenized
from modal_dojo.frameworks.miles.sft_rollout import generate_rollout


class TokenRows(DatasetConfig):
    def __init__(self, metadata, key="metadata"):
        self.metadata, self.key = metadata, key

    def input_key(self):
        return "messages"

    def label_key(self):
        return None

    def cache_key(self):
        return "same-source"

    def rows(self):
        yield {self.key: self.metadata}


def replay(sample, **kwargs):
    args = SimpleNamespace(rollout_global_dataset=True, rollout_batch_size=1, **kwargs)
    return generate_rollout(args, 0, SimpleNamespace(get_samples=lambda n: [[sample]]))


@pytest.mark.parametrize("metadata_key", ["metadata", "encoded"])
def test_materialize_and_replay_exact_tokens_without_a_tokenizer(
    tmp_path, metadata_key
):
    metadata = {
        "input_ids": [5, 6, 7, 8, 9, 10],
        "loss_mask": [0, 1, 0, 0, 1, 0],
        "id": "row-1",
    }
    inner = TokenRows(metadata, metadata_key)
    dataset = pickle.loads(
        pickle.dumps(_SftDataset(inner, pretokenized=True, metadata_key=metadata_key))
    )
    assert dataset.cache_key() != _SftDataset(inner).cache_key()
    if metadata_key != "metadata":
        assert dataset.cache_key() != _SftDataset(inner, pretokenized=True).cache_key()
    path = tmp_path / "train.jsonl"
    dataset.write(str(path))
    dataset.validate_written(str(path))
    row = json.loads(path.read_text())
    assert row[metadata_key] == metadata
    assert row[_SFT_REPLAY_PROMPT_KEY] == [{"role": "user", "content": ""}]
    assert dataset.input_key() == _SFT_REPLAY_PROMPT_KEY
    sample = SimpleNamespace(
        prompt=row[_SFT_REPLAY_PROMPT_KEY], metadata=row[metadata_key]
    )
    # Miles can return the same source row in later epochs; replay must not mutate it.
    for _ in range(2):
        ((result,),) = replay(sample, max_seq_len=6)
        assert result.tokens == metadata["input_ids"]
        assert result.response_length == 5
        assert result.loss_mask == [1, 0, 0, 1, 0]
        assert result.metadata == {"id": "row-1"}
        assert result.reward == 0 and result.response == ""
        assert sample.metadata == metadata and not hasattr(sample, "tokens")


@pytest.mark.parametrize("input_column", ["metadata", "text"])
def test_raw_replay_keeps_the_input_column(monkeypatch, tmp_path, input_column):
    metadata = {"input_ids": [5, 6, 7], "loss_mask": [0, 1, 1]}
    source = {"metadata": metadata, "text": "kept"}
    inner = HuggingFaceDataset(
        "org/tokens", input_column=input_column, input_format="raw"
    )
    monkeypatch.setattr(inner, "_load_hf_dataset", lambda: [source])
    dataset = _SftDataset(inner, pretokenized=True)
    path = tmp_path / "train.jsonl"
    dataset.write(str(path))
    dataset.validate_written(str(path))
    row = json.loads(path.read_text())
    assert row["metadata"] == metadata and row["text"] == "kept"
    assert row[dataset.input_key()] == [{"role": "user", "content": ""}]


def test_overlong_rows_fail_at_materialization():
    metadata = {"input_ids": [1, 2, 3], "loss_mask": [0, 1, 1]}
    assert list(
        _SftDataset(TokenRows(metadata), pretokenized=True, max_tokens=3).rows()
    )
    dataset = _SftDataset(TokenRows(metadata), pretokenized=True, max_tokens=2)
    with pytest.raises(DojoConfigError, match="SFT row 0 has 3 tokens"):
        list(dataset.rows())
    # A cached file skips row validation, so a new limit must not reuse it.
    assert (
        dataset.cache_key()
        != _SftDataset(TokenRows(metadata), pretokenized=True).cache_key()
    )


def test_replay_metadata_key_cannot_be_the_prompt_column():
    with pytest.raises(DojoConfigError, match="reserved"):
        _SftDataset(
            TokenRows({}), pretokenized=True, metadata_key=_SFT_REPLAY_PROMPT_KEY
        )


@pytest.mark.parametrize(
    "metadata",
    [
        None,
        {},
        {"input_ids": [1, 2]},
        {"loss_mask": [0, 1]},
        {"input_ids": [], "loss_mask": []},
        {"input_ids": [1, 2], "loss_mask": [0]},
        {"input_ids": [1, -1], "loss_mask": [0, 1]},
        {"input_ids": [True, 2], "loss_mask": [0, 1]},
        {"input_ids": [1, 2.0], "loss_mask": [0, 1]},
        {"input_ids": [1, 2], "loss_mask": [0, 0.5]},
        {"input_ids": [1, 2], "loss_mask": [0, 2]},
        {"input_ids": [1, 2], "loss_mask": [0, 0]},
        {"input_ids": [1, 2], "loss_mask": [1, 1]},
    ],
)
def test_invalid_rows_fail_before_materialization_and_again_at_replay(metadata):
    with pytest.raises(DojoConfigError, match="SFT row 0"):
        list(_SftDataset(TokenRows(metadata), pretokenized=True).rows())
    with pytest.raises(DojoConfigError, match="SFT sample 0"):
        replay(SimpleNamespace(metadata=metadata))


def test_boolean_masks_are_normalized():
    assert validate_pretokenized({"input_ids": [1, 2], "loss_mask": [False, True]}) == (
        [1, 2],
        [0, 1],
    )


@pytest.mark.parametrize("limit", [{"max_seq_len": 1}, {"rollout_max_context_len": 1}])
def test_replay_rejects_overlong_samples(limit):
    with pytest.raises(DojoConfigError, match="exceeding the context limit"):
        replay(
            SimpleNamespace(metadata={"input_ids": [1, 2], "loss_mask": [0, 1]}),
            **limit,
        )


def test_replay_rejects_incomplete_batches_and_nontraining_calls():
    args = SimpleNamespace(rollout_global_dataset=True, rollout_batch_size=2)
    buffer = SimpleNamespace(get_samples=lambda n: [])
    with pytest.raises(DojoConfigError, match="Incomplete SFT batch"):
        generate_rollout(args, 0, buffer)
    with pytest.raises(DojoConfigError, match="training dataset"):
        generate_rollout(args, 0, buffer, evaluation=True)
    args.rollout_global_dataset = False
    with pytest.raises(DojoConfigError, match="training dataset"):
        generate_rollout(args, 0, buffer)
