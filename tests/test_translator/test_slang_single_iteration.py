"""A continue in a single-pass loop must skip the remainder of its body."""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

SOURCE = """
shader ConditionalStep {
    compute {
        layout(local_size_x=1, local_size_y=1, local_size_z=1) in;
        buffer int* outp;
        void main() {
            int cgl_once = 5;
            int cgl_once_1 = 7;
            int i = 0;
            int y = 0;
            for (; true; ) {
                int step = i < 4 ? 2 : 0;
                if (step == 0) break;
                do {
                    if (i == 0) continue;
                    y += cgl_once + cgl_once_1;
                } while (false);
                i += step;
            }
            outp[0] = y;
            outp[1] = i;
        }
    }
}
"""
SKIP = "if (i == 0) continue;"


def _slang(tmp_path, source):
    path = tmp_path / "once.cgl"
    path.write_text(source)
    return crosstl.translate(str(path), backend="slang", format_output=False)


@pytest.mark.parametrize("condition", ["false", "0"])
@pytest.mark.parametrize(
    "skip", [SKIP, "switch (i) { case 0: continue; default: break; }"]
)
def test_continue_reaches_a_fresh_for_update(tmp_path, condition, skip):
    source = SOURCE.replace(SKIP, skip).replace("while (false)", f"while ({condition})")
    text = _slang(tmp_path, source)
    assert "for (bool cgl_once_2 = true; cgl_once_2; cgl_once_2 = false)" in text
    assert "continue;" in text


@pytest.mark.parametrize(
    "source",
    [
        SOURCE.replace(SKIP, "if (i == 0) break;"),
        SOURCE.replace(SKIP, "for (int j = 0; j < 2; ++j) { if (j == 0) continue; }"),
        SOURCE.replace("while (false)", "while (i < 0)"),
    ],
)
def test_other_loops_keep_their_test(tmp_path, source):
    text = _slang(tmp_path, source)
    assert "do" in text and "while (" in text
    assert "for (bool" not in text


def test_skipped_iteration_and_outer_step_on_vulkan(tmp_path):
    (result,) = kernel_values(
        tmp_path, SOURCE, "slang", [("i", [19, 31, 37, 41])], 1, suffix=".cgl"
    )
    assert list(result) == [12, 4, 37, 41]
