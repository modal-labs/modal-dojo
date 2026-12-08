"""Validation shared by SFT dataset materialization and token replay."""

from typing import Any

from modal_dojo.common.errors import DojoConfigError


def validate_pretokenized(metadata: Any) -> tuple[list[int], list[int]]:
    """Read full-sequence token IDs and a binary training mask."""
    if not isinstance(metadata, dict):
        raise DojoConfigError("pretokenized SFT requires token metadata")
    ids, mask = metadata.get("input_ids"), metadata.get("loss_mask")
    if not isinstance(ids, list) or not isinstance(mask, list):
        raise DojoConfigError("input_ids and loss_mask must both be lists")
    if len(ids) != len(mask):
        raise DojoConfigError("input_ids and loss_mask must have the same length")
    if any(type(token) is not int or token < 0 for token in ids):
        raise DojoConfigError("input_ids must contain nonnegative integers")
    if any(type(value) not in (int, bool) or value not in (0, 1) for value in mask):
        raise DojoConfigError("loss_mask must contain only 0 and 1")
    if 1 not in mask:
        raise DojoConfigError("loss_mask must train at least one token")
    if mask[0]:
        raise DojoConfigError("the first token needs loss_mask=0: it has no context")
    return list(ids), [int(value) for value in mask]
