"""Write the adapter SGLang serves from a Miles adapter directory, on the training run's own image.

Miles saves a native-LoRA checkpoint as an adapter directory: ``adapter_state/`` (DCP),
``adapter_parametrization.json`` and, when the adapter has a plain PEFT form, a PEFT export. An
adapter with no plain PEFT form, such as canonical LoRA on Qwen3.5's GatedDeltaNet input projections
(each of q, k and v has its own A, and HF fuses them into one ``in_proj_qkv``), gets no export. This
reads the adapter state with Miles's own reader and writes a PEFT adapter where one exists, and
otherwise the sampler adapter Miles itself has SGLang load.

Runs on CPU. Needs Miles importable (``PYTHONPATH=/root/Megatron-LM:/root/miles``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--origin-hf-dir", type=Path, required=True)
    args = parser.parse_args()

    from miles.backends.training_utils.checkpoint.adapter.adapter_exports import (
        has_plain_peft_form,
        write_peft_adapter,
        write_sampler_adapter,
    )
    from miles.backends.training_utils.checkpoint.adapter.readers import (
        MilesAdapterDirReader,
    )
    from miles.utils.lora.hf_lora_targets import get_hf_lora_targets

    hf_config = json.loads((args.origin_hf_dir / "config.json").read_text())
    targets = get_hf_lora_targets(hf_config)
    reader = MilesAdapterDirReader(args.input_dir, targets)
    parametrization = reader.source.parametrization
    weights = reader.read_weights()
    plain = has_plain_peft_form(parametrization, targets)
    write = write_peft_adapter if plain else write_sampler_adapter
    # Dropout only describes training; nothing that serves the adapter reads it.
    write(args.output_dir, weights, parametrization, targets, lora_dropout=0.0)
    print(
        f"Wrote a {'PEFT' if plain else 'sampler'} adapter of {len(weights)} tensors "
        f"from {args.input_dir} to {args.output_dir}"
    )


if __name__ == "__main__":
    main()
