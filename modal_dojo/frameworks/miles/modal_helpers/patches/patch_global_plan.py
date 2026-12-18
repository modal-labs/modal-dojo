"""Patch PyTorch's DefaultSavePlanner to skip global plan validation.

MoE models with expert parallelism distribute disjoint expert parameters across
EP ranks, which trips PyTorch's whole-tensor volume check during checkpoint
save. Replace the hard error with a warning, as in the slime image.

Run at image build:  python patch_global_plan.py
"""

import importlib.util
import pathlib
import re

MARKER = "PATCHED_GLOBAL_PLAN"


def main() -> None:
    spec = importlib.util.find_spec("torch.distributed.checkpoint.default_planner")
    if spec is None or spec.origin is None:
        print("WARNING: torch default_planner.py not found, skipping patch")
        return
    path = pathlib.Path(spec.origin)
    src = path.read_text()
    if MARKER in src:
        print("default_planner.py already patched for global plan validation")
        return
    pattern = re.compile(
        r'^(?P<indent> +)raise ValueError\((?:"Failed to validate global plan"|f"Failed to validate global plan: \{error_summary\}")\)$',
        re.MULTILINE,
    )

    def replace(match: re.Match) -> str:
        indent = match.group("indent")
        return (
            f"{indent}import warnings as _w; "
            f'_w.warn("Skipped global plan validation (MoE/hybrid model)")  '
            f"# {MARKER}"
        )

    patched, count = pattern.subn(replace, src, count=1)
    if count:
        path.write_text(patched)
        print("Patched default_planner.py to skip global plan validation")
    else:
        print(
            "WARNING: Could not find global-plan validation error in default_planner.py"
        )


if __name__ == "__main__":
    main()
