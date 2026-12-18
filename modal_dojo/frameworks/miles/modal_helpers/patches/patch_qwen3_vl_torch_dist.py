"""Compat shim: make miles's torch_dist->HF converter handle Qwen3-VL.

miles's ``tools/convert_torch_dist_to_hf.py`` un-stacks flattened transformer layers
by asserting each stacked layer tensor has ``shape[0] == args.num_layers`` (the LLM
depth). Qwen3-VL's frozen vision tower is also stored as stacked layers, but with
the vision depth rather than the LLM depth, so ``get_layer_param`` trips its
assertion before the ``qwen3_vl`` name-mapping ever runs.

Skip the frozen vision tower during conversion and copy it verbatim from the base
HF checkpoint. The fill only adds tensors whose HF names were not already produced
by the trained language-stack conversion, so trained weights always win.

Run at image build:  python patch_qwen3_vl_torch_dist.py
"""

import pathlib
import re

_TOOL = pathlib.Path("/root/miles/tools/convert_torch_dist_to_hf.py")

_SKIP_MARKER = "module.module.vision_model."
_FILL_MARKER = "# qwen3-vl: force origin-HF fill"

_FILL_BLOCK = """    if origin_hf_dir is not None:
        for filename in os.listdir(origin_hf_dir):
            if not filename.endswith(".safetensors"):
                continue
            with safetensors.safe_open(
                os.path.join(origin_hf_dir, filename), framework="pt", device="cpu"
            ) as f:
                for key in f.keys():
                    if key in converted_names:
                        continue
                    print(f"add {key} from origin hf checkpoint")
                    converted_param = f.get_tensor(key)
                    tensor_size = converted_param.numel() * converted_param.element_size()
                    if tensor_size + current_size > chunk_size:
                        modeltensors.append({})
                        current_size = 0
                    modeltensors[-1][key] = converted_param
                    current_size += tensor_size
                    total_size += tensor_size

"""


def _replace_once(src: str, old: str, new: str, label: str) -> tuple[str, bool]:
    if old not in src:
        print(f"compat: WARNING - {label} anchor changed; skipping")
        return src, False
    return src.replace(old, new, 1), True


def main() -> None:
    if not _TOOL.exists():
        print("compat: torch_dist converter not found at", _TOOL)
        return
    src = _TOOL.read_text()
    changed = False

    if _SKIP_MARKER not in src:
        new_src, n = re.subn(
            r"(def get_layer_param\(args, name, param\):\n)([ \t]+)",
            r'\1\2if name.startswith("module.module.vision_model."):\n'
            r"\2    return\n\2",
            src,
            count=1,
        )
        if n != 1:
            print(
                "compat: WARNING - get_layer_param shape changed; skipping vision-skip"
            )
        else:
            src = new_src
            changed = True

    if _FILL_MARKER not in src:
        replacements = [
            (
                "def save_tensors(args, model_name, state_dict, output_dir, chunk_size, vocab_size=None):",
                "def save_tensors(args, model_name, state_dict, output_dir, chunk_size, vocab_size=None, origin_hf_dir=None):",
                "save_tensors signature",
            ),
            (
                "    modeltensors = [{}]\n",
                "    modeltensors = [{}]\n    converted_names = set()\n",
                "converted-name tracking",
            ),
            (
                "        for converted_name, converted_param in converted_named_tensors:\n",
                "        for converted_name, converted_param in converted_named_tensors:\n"
                "            converted_names.add(converted_name)\n",
                "converted-name insertion",
            ),
            (
                '    metadata = {"metadata": {"total_size": total_size}, "weight_map": {}}\n',
                _FILL_BLOCK
                + '    metadata = {"metadata": {"total_size": total_size}, "weight_map": {}}\n',
                "origin-HF fill",
            ),
            (
                "    save_tensors(conversion_args, args.model_name, state_dict, args.output_dir, args.chunk_size, args.vocab_size)\n",
                "    save_tensors(\n"
                "        conversion_args,\n"
                "        args.model_name,\n"
                "        state_dict,\n"
                "        args.output_dir,\n"
                "        args.chunk_size,\n"
                "        args.vocab_size,\n"
                "        args.origin_hf_dir if args.add_missing_from_origin_hf else None,\n"
                "    )\n",
                "save_tensors call",
            ),
            (
                "    args = parser.parse_args()\n",
                "    args = parser.parse_args()\n    args.add_missing_from_origin_hf = True  "
                + _FILL_MARKER
                + "\n",
                "fill forcing",
            ),
        ]
        for old, new, label in replacements:
            src, replaced = _replace_once(src, old, new, label)
            changed = changed or replaced

    if changed:
        _TOOL.write_text(src)
        print(
            "compat: patched torch_dist converter for Qwen3-VL (vision-skip + origin-HF fill)"
        )
    else:
        print("compat: torch_dist converter already Qwen3-VL-ready")


if __name__ == "__main__":
    main()
