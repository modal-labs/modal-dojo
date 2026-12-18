"""Replay validated token IDs and masks without loading a tokenizer."""

import copy

from modal_dojo.common.errors import DojoConfigError
from modal_dojo.common.sft_replay import validate_pretokenized


def generate_rollout(args, rollout_id, data_buffer, evaluation=False):
    """Return Miles SFT samples from metadata.input_ids and metadata.loss_mask."""
    if evaluation or not args.rollout_global_dataset:
        raise DojoConfigError("SFT replay requires the training dataset")
    groups = data_buffer.get_samples(args.rollout_batch_size)
    if len(groups) != args.rollout_batch_size:
        raise DojoConfigError("Incomplete SFT batch; provide at least one full batch")
    samples = []
    for index, group in enumerate(groups):
        if len(group) != 1:
            raise DojoConfigError("SFT replay requires one sample per row")
        sample = copy.copy(group[0])
        try:
            tokens, mask = validate_pretokenized(sample.metadata)
        except DojoConfigError as exc:
            raise DojoConfigError(f"SFT sample {index}: {exc}") from exc
        context = getattr(args, "max_seq_len", None)
        if context is None:
            context = getattr(args, "rollout_max_context_len", None)
        if context is not None and len(tokens) > context:
            raise DojoConfigError(
                f"SFT sample {index} has {len(tokens)} tokens, exceeding "
                f"the context limit {context}; split it before training"
            )
        sample.tokens = tokens
        sample.response_length = len(tokens) - mask.index(1)
        sample.loss_mask = mask[-sample.response_length :]
        sample.reward = 0
        sample.response = ""
        # Keep identifiers, but avoid logging or transferring a duplicate token array.
        sample.metadata = {
            key: value
            for key, value in sample.metadata.items()
            if key not in ("input_ids", "loss_mask")
        }
        samples.append([sample])
    return samples
