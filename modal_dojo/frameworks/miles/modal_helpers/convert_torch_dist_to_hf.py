"""Thin wrapper around miles' convert_torch_dist_to_hf.py for Modal volumes.

The upstream script converts each saved tensor as a parameter and rejects the buffers some models
save beside their weights, such as the weight layout version Qwen3.5's linear attention records.
This skips them, as Miles's own weight sync to SGLang, which converts parameters only, does.
"""

from __future__ import annotations

import os
import runpy

_UPSTREAM = "/root/miles/tools/convert_torch_dist_to_hf.py"
_BUFFERS = (".weight_layout_version",)


def main() -> None:
    if not os.path.exists(_UPSTREAM):
        raise FileNotFoundError(f"Upstream conversion script not found: {_UPSTREAM}")
    from miles.backends.megatron_utils import megatron_to_hf

    convert = megatron_to_hf._convert_to_hf_core

    def parameters_only(args, model_name, name, param):
        return [] if name.endswith(_BUFFERS) else convert(args, model_name, name, param)

    megatron_to_hf._convert_to_hf_core = parameters_only
    runpy.run_path(_UPSTREAM, run_name="__main__")


if __name__ == "__main__":
    main()
