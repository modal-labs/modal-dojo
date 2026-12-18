"""Use each sample's processed multimodal inputs in Miles' prompt-length filter.

After chat templating, ``Sample.prompt`` is text, so re-running
``process_vision_info`` on it drops the media already extracted into
``sample.multimodal_inputs``. Reuse those inputs when computing the prompt length.

Run at image build:  python patch_multimodal_prompt_filter.py
"""

from pathlib import Path

MARKER = "PATCHED_MULTIMODAL_PROMPT_FILTER"
TARGET = Path("/root/miles/miles/utils/data.py")
ANCHOR = "                multimodal_inputs = process_vision_info(sample.prompt, processor)\n"
REPLACEMENT = (
    f"                # {MARKER}: sample.prompt is already chat-templated text.\n"
    "                multimodal_inputs = sample.multimodal_inputs\n"
)


def _patch_file(path: Path) -> None:
    source = path.read_text()
    if MARKER in source:
        print(f"{path.name} already patched for multimodal prompt filter")
        return
    if ANCHOR not in source:
        print(f"WARNING: multimodal prompt filter anchor not found in {path}; skipped")
        return
    path.write_text(source.replace(ANCHOR, REPLACEMENT, 1))
    print(f"Patched {path} for multimodal prompt filter")


if __name__ == "__main__":
    _patch_file(TARGET)
