"""Avoid worker-wide padding for one-sample native V4.1 LoRA microbatches.

Source: radixark/miles@c2b537c1a9cd67528268c958056a3cab94eb7fb1.
"""

from pathlib import Path


def patch_microbatch_padding(root):
    """Align each one-sample BSHD microbatch to its own length, retaining R3 alignment.

    Padding every sample to the worker's longest sequence wastes computation
    and concentrates routing-replay padding on the first expert-parallel rank.
    Keep upstream behavior for pipeline parallelism and other batching modes.
    """
    path = Path(root) / "backends/training_utils/data/rollout.py"
    text = path.read_text()
    marker = "# Modal Dojo: one-sample DeepSeek microbatches need only their own aligned length."
    if marker in text:
        return
    anchor = '        rollout_data["max_seq_lens"] = [max_seq_len] * len(rollout_data["tokens"])\n'
    if text.count(anchor) != 1:
        raise ValueError("Native Miles BSHD padding anchor changed")
    replacement = f"""        {marker}
        if (
            args.model_name == "deepseekv41"
            and args.lora_rank > 0
            and args.backend.micro_batch_size == 1
            and not args.use_dynamic_batch_size
            and parallel_state.pp.size == 1
        ):
            rollout_data["max_seq_lens"] = [
                (length + pad_size - 1) // pad_size * pad_size for length in rollout_data["total_lengths"]
            ]
        else:
    {anchor}"""
    text = text.replace(anchor, replacement)
    compile(text, str(path), "exec")
    path.write_text(text)


def apply(root=Path("/root/miles/miles")):
    patch_microbatch_padding(root)


if __name__ == "__main__":
    apply()
