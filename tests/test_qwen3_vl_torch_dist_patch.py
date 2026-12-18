from __future__ import annotations

from modal_dojo.frameworks.miles.modal_helpers.patches import (
    patch_qwen3_vl_torch_dist as patcher,
)

_SOURCE = """def get_layer_param(args, name, param):
    return param


def save_tensors(args, model_name, state_dict, output_dir, chunk_size, vocab_size=None):
    modeltensors = [{}]
    for converted_named_tensors in state_dict:
        for converted_name, converted_param in converted_named_tensors:
            modeltensors[-1][converted_name] = converted_param
    metadata = {"metadata": {"total_size": total_size}, "weight_map": {}}


def main():
    args = parser.parse_args()
    save_tensors(conversion_args, args.model_name, state_dict, args.output_dir, args.chunk_size, args.vocab_size)
"""


def test_qwen3_vl_torch_dist_patch_produces_valid_python(tmp_path, monkeypatch) -> None:
    target = tmp_path / "convert_torch_dist_to_hf.py"
    target.write_text(_SOURCE)
    monkeypatch.setattr(patcher, "_TOOL", target)

    patcher.main()
    patched = target.read_text()

    assert 'if name.startswith("module.module.vision_model."):' in patched
    assert "converted_names.add(converted_name)" in patched
    assert "args.add_missing_from_origin_hf = True" in patched
    assert "args.origin_hf_dir if args.add_missing_from_origin_hf else None" in patched
    compile(patched, str(target), "exec")

    patcher.main()
    assert target.read_text() == patched
