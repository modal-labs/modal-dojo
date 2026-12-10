from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from modal_dojo.common.patches import encode_patch
from modal_dojo.frameworks.miles.modal_helpers.patches import (
    patch_replay_padding_stride as patcher,
)
from modal_dojo.train_recipes.miles_recipe.beam import _PATCH_DIR
from modal_dojo.train_recipes.miles_recipe.beam_256k import (
    Beam_1_0_501B_A23B_LoRA_256k_Recipe,
)

_SOURCE = """class BaseReplayManager:
    def get_topk_fn(self, old_topk_fn, return_probs):
        manager = self

        def _get_replay_result(top_indices, scores, topk, *args, **kwargs):
            assert (
                top_indices.shape[0] == scores.shape[0]
            ), f"rank {_get_rank()}: replay n_tokens {top_indices.shape[0]} does not match scores n_tokens {scores.shape[0]}"

            assert (
                top_indices.shape[1] == topk
            ), f"replay topk does not match expected topk, replay topk {top_indices.shape[1]}, topk {topk}"

            if self.enable_check_replay_result:
                self.check_replay_result(old_topk_fn, scores, topk, top_indices, *args, **kwargs)

            # fill padding tokens with arange to avoid invalid reading
            all_invalid = (top_indices == -1).all(dim=-1)
            if all_invalid.any():
                ar = (
                    torch.arange(top_indices.shape[1], device=top_indices.device, dtype=top_indices.dtype)
                    % scores.shape[1]
                )
                top_indices = torch.where(all_invalid.unsqueeze(-1), ar, top_indices)

            if return_probs:
                return scores.gather(1, top_indices), top_indices
            else:
                return top_indices

        def new_topk_fn(scores, topk, *args, **kwargs):
            if not manager.enabled:
                return old_topk_fn(scores, topk, *args, **kwargs)

            stage = manager.stage
            replay = manager.get_current()

            if stage == "fallthrough":
                return old_topk_fn(scores, topk, *args, **kwargs)

            elif stage == "record":
                result = old_topk_fn(scores, topk, *args, **kwargs)
                if return_probs:
                    probs, top_indices = result
                else:
                    top_indices = result
                replay.record(top_indices)
                return result

            elif stage == "replay_forward":
                return _get_replay_result(replay.pop_forward(), scores, topk, *args, **kwargs)

            elif stage == "replay_backward":
                return _get_replay_result(replay.pop_backward(), scores, topk, *args, **kwargs)

            else:
                return old_topk_fn(scores, topk, *args, **kwargs)

        return new_topk_fn
"""


class _Tensor(np.ndarray):
    device = "cpu"

    def all(self, dim):
        return np.asarray(self).all(axis=dim).view(_Tensor)

    def to(self, dtype):
        return self.astype(dtype)

    def cumsum(self, dim, dtype):
        return np.asarray(self).cumsum(axis=dim, dtype=dtype).view(_Tensor)

    def unsqueeze(self, dim):
        return np.expand_dims(self, dim)


_TORCH = SimpleNamespace(
    arange=lambda end, device, dtype: np.arange(end, dtype=dtype).view(_Tensor),
    where=lambda condition, x, y: np.where(condition, x, y).view(_Tensor),
)


class _Replay:
    def __init__(self, rows) -> None:
        self.rows = rows

    def pop_forward(self):
        return self.rows


def _load(tmp_path):
    target = tmp_path / "replay_base.py"
    target.write_text(_SOURCE)
    assert patcher._patch_file(target) is True
    ns: dict[str, object] = {"torch": _TORCH}
    exec(target.read_text(), ns)
    return ns["BaseReplayManager"], target


def _replay(manager_cls, rows, num_experts):
    rows = np.array(rows, dtype=np.int32).view(_Tensor)
    manager = manager_cls()
    manager.enabled = True
    manager.stage = "replay_forward"
    manager.enable_check_replay_result = False
    manager.get_current = lambda: _Replay(rows)
    scores = np.zeros((rows.shape[0], num_experts)).view(_Tensor)
    return manager.get_topk_fn(None, return_probs=False)(scores, rows.shape[1])


def test_padding_rows_stride_across_experts(tmp_path) -> None:
    manager_cls, target = _load(tmp_path)
    rows = [[6, 7], [6, 7], [6, 7], [-1, -1], [6, 7], [-1, 3], [6, 7], [-1, -1]]

    routed = _replay(manager_cls, rows, 8)
    assert routed.dtype == np.int32
    assert routed.tolist() == [
        [6, 7],
        [6, 7],
        [6, 7],
        [0, 1],
        [6, 7],
        [-1, 3],
        [6, 7],
        [2, 3],
    ]

    patched = target.read_text()
    assert patcher._patch_file(target) is False
    assert target.read_text() == patched


def test_padding_load_is_even_across_experts(tmp_path) -> None:
    manager_cls, _ = _load(tmp_path)

    routed = _replay(manager_cls, [[-1, -1, -1]] * 16, 8)
    assert all(len(set(row)) == 3 for row in routed.tolist())
    assert np.bincount(routed.ravel(), minlength=8).tolist() == [6] * 8


def test_topk_wider_than_scores_wraps(tmp_path) -> None:
    manager_cls, _ = _load(tmp_path)

    routed = manager_cls.fill_replay_padding(
        np.full((2, 5), -1, dtype=np.int64).view(_Tensor), 3
    )
    assert routed.tolist() == [[0, 1, 2, 0, 1], [2, 0, 1, 2, 0]]


def test_changed_source_fails(tmp_path) -> None:
    target = tmp_path / "replay_base.py"
    target.write_text(_SOURCE.replace("if all_invalid.any():", "if True:"))
    with pytest.raises(RuntimeError, match="expected one match"):
        patcher._patch_file(target)
    assert "fill_replay_padding" not in target.read_text()


def test_beam_image_patches_the_installed_miles() -> None:
    commands = Beam_1_0_501B_A23B_LoRA_256k_Recipe().image_run_commands
    patch = (
        f"echo {encode_patch('patch_replay_padding_stride', _PATCH_DIR)}"
        " | base64 -d | python3"
    )
    install = "pip install -e /root/miles --no-deps --no-build-isolation"
    assert commands.index(install) < commands.index(patch)
