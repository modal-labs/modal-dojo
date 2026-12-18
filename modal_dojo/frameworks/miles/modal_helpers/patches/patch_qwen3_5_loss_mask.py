"""Add Slime's Qwen3.5 multi-turn SFT loss-mask generator to Miles.

Qwen3.5 templates interleave reasoning/tool text differently from Qwen3, so the
prefix-slicing Qwen3 mask does not line up with the rendered tokens. This ports
Slime's offset-mapping implementation and exposes it as
``--loss-mask-type qwen3_5``.

Run at image build:  python patch_qwen3_5_loss_mask.py
"""

from pathlib import Path

MARKER = "PATCHED_QWEN3_5_LOSS_MASK"
MASK_TARGET = Path("/root/miles/miles/utils/mask_utils.py")
ARGS_TARGET = Path("/root/miles/miles/utils/args/configs/rollout_buffer.py")

INIT_OLD = "        self.system_message_length, self.gen_token_length = self.get_system_message_length()\n        self.tokenizer_type = tokenizer_type\n"
INIT_NEW = f"""        # {MARKER}
        self.tokenizer_type = tokenizer_type
        self.system_message_length = 0
        self.gen_token_length = 0
        if self.tokenizer_type in ("qwen", "qwen3"):
            self.system_message_length, self.gen_token_length = self.get_system_message_length()
"""

METHOD_ANCHOR = "    def gen_multi_turn_loss_mask_distill_qwen(\n"
QWEN35_METHOD = """    def gen_multi_turn_loss_mask_qwen3_5(
        self, messages: list[dict], tools: list[dict] = None
    ) -> tuple[list[int], list[int]]:
        rendered_text = self.tokenizer.apply_chat_template(messages, tokenize=False, tools=tools, return_dict=False)
        tokenized = self.tokenizer(rendered_text, add_special_tokens=False, return_offsets_mapping=True)
        token_ids = tokenized["input_ids"]
        offset_mapping = tokenized.get("offset_mapping")

        if offset_mapping is None:
            raise ValueError(
                "Qwen3.5 loss mask generation requires a fast tokenizer with `return_offsets_mapping` support."
            )

        expected_token_ids = self.tokenizer.apply_chat_template(
            messages, tokenize=True, tools=tools, return_dict=False
        )
        if token_ids != expected_token_ids:
            raise ValueError(
                "Qwen3.5 rendered text tokenization does not match "
                "`apply_chat_template(..., tokenize=True)` output."
            )

        assistant_header = "<|im_start|>assistant\\n"
        think_prefix = "<think>\\n"
        end_marker = "<|im_end|>"

        char_mask = [0] * len(rendered_text)
        cursor = 0

        for message in messages:
            if message["role"] != "assistant":
                continue

            header_pos = rendered_text.find(assistant_header, cursor)
            if header_pos < 0:
                raise ValueError("Failed to locate assistant message in rendered Qwen3.5 chat template output.")

            content_start = header_pos + len(assistant_header)
            end_pos = rendered_text.find(end_marker, content_start)
            if end_pos < 0:
                raise ValueError("Failed to locate <|im_end|> for assistant message in rendered text.")

            span_end = end_pos + len(end_marker)
            if span_end < len(rendered_text) and rendered_text[span_end] == "\\n":
                span_end += 1
            cursor = span_end

            if message.get("step_loss_mask", 1) != 1:
                continue

            if rendered_text[content_start : content_start + len(think_prefix)] == think_prefix:
                mask_start = content_start + len(think_prefix)
            else:
                mask_start = content_start

            for pos in range(mask_start, span_end):
                char_mask[pos] = 1

        char_mask_prefix_sum = [0]
        for value in char_mask:
            char_mask_prefix_sum.append(char_mask_prefix_sum[-1] + value)

        loss_mask = []
        for start, end in offset_mapping:
            if end <= start:
                loss_mask.append(0)
            else:
                loss_mask.append(1 if char_mask_prefix_sum[end] - char_mask_prefix_sum[start] > 0 else 0)

        return token_ids, loss_mask

"""

DISPATCH_OLD = '        elif self.tokenizer_type == "distill_qwen":\n'
DISPATCH_NEW = (
    '        elif self.tokenizer_type == "qwen3_5":\n            return self.gen_multi_turn_loss_mask_qwen3_5(messages, tools)\n'
    + DISPATCH_OLD
)
CHOICES_OLD = 'choices=["qwen", "qwen3", "distill_qwen"]'
CHOICES_NEW = 'choices=["qwen", "qwen3", "qwen3_5", "distill_qwen"]'


def _patch_mask_utils(path: Path) -> bool:
    src = path.read_text()
    if MARKER in src:
        print(f"{path.name} already patched for qwen3_5 loss masks")
        return False
    if (
        src.count(INIT_OLD) != 1
        or src.count(METHOD_ANCHOR) != 1
        or src.count(DISPATCH_OLD) != 1
    ):
        print(f"WARNING: qwen3_5 loss-mask anchors not found in {path}; skipped")
        return False
    src = src.replace(INIT_OLD, INIT_NEW, 1)
    src = src.replace(METHOD_ANCHOR, QWEN35_METHOD + METHOD_ANCHOR, 1)
    src = src.replace(DISPATCH_OLD, DISPATCH_NEW, 1)
    compile(src, str(path), "exec")
    path.write_text(src)
    print(f"Patched {path} for qwen3_5 loss masks")
    return True


def _patch_args(path: Path) -> bool:
    src = path.read_text()
    if CHOICES_NEW in src:
        print(f"{path.name} already accepts qwen3_5 loss masks")
        return False
    if src.count(CHOICES_OLD) != 1:
        print(f"WARNING: loss-mask choices anchor not found in {path}; skipped")
        return False
    path.write_text(src.replace(CHOICES_OLD, CHOICES_NEW, 1))
    print(f"Patched {path} for qwen3_5 loss masks")
    return True


def main() -> None:
    if MASK_TARGET.exists():
        _patch_mask_utils(MASK_TARGET)
    else:
        print("compat: miles mask_utils not found at", MASK_TARGET)
    if ARGS_TARGET.exists():
        _patch_args(ARGS_TARGET)
    else:
        print("compat: miles rollout-buffer args not found at", ARGS_TARGET)


if __name__ == "__main__":
    main()
