from __future__ import annotations

from modal_dojo.frameworks.miles.modal_helpers.patches import (
    patch_qwen3_5_loss_mask as patcher,
)


class CharTokenizer:
    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        encoded = {"input_ids": [ord(ch) for ch in text]}
        if return_offsets_mapping:
            encoded["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
        return encoded

    def apply_chat_template(self, messages, tokenize=True, tools=None, **kwargs):
        rendered = "".join(self._render_message(message) for message in messages)
        return [ord(ch) for ch in rendered] if tokenize else rendered

    @staticmethod
    def _render_message(message):
        content = message["content"]
        if message["role"] == "assistant" and content.startswith("<think>"):
            reasoning, answer = content.removeprefix("<think>").split("</think>\n", 1)
            content = f"<think>\n{reasoning}\n</think>\n\n{answer}"
        return f"<|im_start|>{message['role']}\n{content}<|im_end|>\n"


def _mask_generator_source() -> str:
    return (
        "class MultiTurnLossMaskGenerator:\n"
        "    def __init__(self, tokenizer, tokenizer_type):\n"
        "        self.tokenizer = tokenizer\n"
        + patcher.INIT_OLD
        + "    def get_system_message_length(self):\n"
        + "        return 0, 0\n"
        + "    def get_loss_mask(self, messages, tools=None):\n"
        + "        if self.tokenizer_type == 'qwen':\n"
        + "            raise NotImplementedError\n"
        + patcher.DISPATCH_OLD
        + "            return self.gen_multi_turn_loss_mask_distill_qwen(messages, tools)\n"
        + patcher.METHOD_ANCHOR
        + "        self, messages, tools=None\n"
        + "    ):\n"
        + "        raise NotImplementedError\n"
    )


def test_qwen3_5_mask_matches_rendered_assistant_spans(tmp_path) -> None:
    target = tmp_path / "mask_utils.py"
    target.write_text(_mask_generator_source())

    assert patcher._patch_mask_utils(target)
    patched = target.read_text()
    assert 'elif self.tokenizer_type == "qwen3_5":' in patched

    namespace = {}
    exec(compile(patched, str(target), "exec"), namespace)
    generator = namespace["MultiTurnLossMaskGenerator"](
        CharTokenizer(), tokenizer_type="qwen3_5"
    )
    messages = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "U1"},
        {"role": "assistant", "content": "A1"},
        {"role": "user", "content": "U2"},
        {"role": "assistant", "content": "<think>R2</think>\nA2"},
    ]

    token_ids, loss_mask = generator.get_loss_mask(messages)
    rendered = CharTokenizer().apply_chat_template(messages, tokenize=False)
    expected_mask = [0] * len(rendered)
    cursor = 0
    for message in messages:
        if message["role"] != "assistant":
            continue
        header = "<|im_start|>assistant\n"
        start = rendered.index(header, cursor) + len(header)
        end = rendered.index("<|im_end|>\n", start) + len("<|im_end|>\n")
        if rendered[start : start + len("<think>\n")] == "<think>\n":
            start += len("<think>\n")
        expected_mask[start:end] = [1] * (end - start)
        cursor = end

    assert token_ids == [ord(ch) for ch in rendered]
    assert loss_mask == expected_mask


def test_qwen3_5_loss_mask_patch_is_idempotent(tmp_path) -> None:
    target = tmp_path / "mask_utils.py"
    target.write_text(_mask_generator_source())
    assert patcher._patch_mask_utils(target)
    patched = target.read_text()
    assert not patcher._patch_mask_utils(target)
    assert target.read_text() == patched
