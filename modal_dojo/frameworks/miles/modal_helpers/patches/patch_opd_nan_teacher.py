"""Treat NaN teacher logprobs as missing OPD signal in Miles.

Cross-tokenizer distillation writes a NaN ``teacher_log_probs`` tensor when no
alignment is available for a trajectory. Without this guard the reverse KL
becomes NaN and poisons the whole advantage; zeroing it is equivalent to a
student self-reference and leaves the policy gradient intact.

Run at image build:  python patch_opd_nan_teacher.py
"""

from pathlib import Path

MARKER = "PATCHED_OPD_NAN_TEACHER"
TARGET = Path("/root/miles/miles/backends/training_utils/loss/hub/opd.py")
ANCHOR = "        reverse_kl = old_student_log_prob - teacher_log_probs[i]\n"
REPLACEMENT = f"""        # {MARKER}
        if torch.isnan(teacher_log_probs[i]).any():
            reverse_kl = torch.zeros_like(old_student_log_prob)
        else:
            reverse_kl = old_student_log_prob - teacher_log_probs[i]
"""


def _patch_file(path: Path) -> None:
    source = path.read_text()
    if MARKER in source:
        print(f"{path.name} already patched for NaN teacher logprobs")
        return
    if ANCHOR not in source:
        print(f"WARNING: OPD reverse-KL anchor not found in {path}; skipped")
        return
    path.write_text(source.replace(ANCHOR, REPLACEMENT, 1))
    print(f"Patched {path} for NaN teacher logprobs")


if __name__ == "__main__":
    _patch_file(TARGET)
