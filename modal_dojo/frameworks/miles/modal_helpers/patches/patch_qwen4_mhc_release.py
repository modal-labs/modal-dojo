"""
image: radixark/miles:dev-202612040052
commit: https://github.com/radixark/Megatron-LM/commit/e82afba6b7ea5a4e4c0845ff1ba5d6566bfc7b37
file: megatron/core/transformer/transformer_layer.py

Port of patch_glm_5_3_flash_mhc_release to the Qwen 4 image. Release the mHC MLP
norm manager after its last use, matching TransformerLayer, so each layer does not
keep its restored checkpoint input and gradient until the next forward. With full
recompute that grows backward memory by about one residual-stream tensor per layer.
TODO: remove once the image includes https://github.com/NVIDIA/Megatron-LM/pull/6338
"""

from pathlib import Path

TARGET = Path("/root/Megatron-LM/megatron/core/transformer/transformer_layer.py")
MARKER = "PATCHED_MODAL_DOJO_QWEN4_MHC_RELEASE"
OLD = """        hidden_states = self.mlp_norm_manager.group_offload(hidden_states)

        output = make_viewless_tensor(
"""
NEW = """        hidden_states = self.mlp_norm_manager.group_offload(hidden_states)
        self.mlp_norm_manager = None

        output = make_viewless_tensor(
"""


def patch_source(source: str) -> str:
    if MARKER in source:
        return source
    if source.count(OLD) != 1:
        raise ValueError("Megatron mHC MLP manager release site changed")
    return f"# {MARKER}\n" + source.replace(OLD, NEW, 1)


def apply(target: Path = TARGET) -> None:
    target.write_text(patch_source(target.read_text()))
    print(f"Patched {target}: release the mHC MLP norm manager")


if __name__ == "__main__":
    apply()
