import pytest

from modal_dojo.frameworks.miles.modal_helpers.convert_hf_to_torch_dist import (
    keep_iteration_directory,
)

_TRACKER = '    f.write("release")\n'


@pytest.mark.parametrize(
    "rename_call",
    [
        "publish_as_release(args.save)",
        "publish_as_release(args.backend.save)",
        "shutil.move(source_dir, target_dir)",
    ],
)
def test_keeps_iteration_directory_for_each_converter_api(rename_call):
    out = keep_iteration_directory(f"    {rename_call}\n{_TRACKER}")

    assert rename_call not in out
    assert 'f.write("1")' in out


def test_refuses_unknown_publication_code():
    with pytest.raises(RuntimeError, match="Unknown Miles conversion publication code"):
        keep_iteration_directory(f"    publish(args.somewhere)\n{_TRACKER}")
