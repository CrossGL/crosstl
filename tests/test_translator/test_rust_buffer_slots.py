"""Automatic buffer slots belong to declarations, including those an entry never reads."""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

STORE = """shader Example {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer uint* first;
        buffer uint* second;
        buffer uint* third;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            third[i] = first[i] + 4u;
        }
    }
}"""


def test_unused_middle_buffer_stays_untouched(tmp_path):
    result = kernel_values(
        tmp_path,
        STORE,
        "rust",
        [("I", [101, 73]), ("I", [19, 7]), ("I", [0, 8])],
        1,
        suffix=".cgl",
    )
    assert result == [[101, 73], [19, 7], [105, 8]]


@pytest.mark.parametrize(
    "declaration, expected",
    [
        ("buffer uint* second;", 2),
        ("buffer uint* second @binding(7);", 1),
        ("buffer uint* second @set(1);", 1),
        ("uniform uint second;", 2),
        ("uniform uint second @push_constant;", 1),
        ("sampler2D second;", 2),
        ("sampler second;", 2),
        ("image2D second;", 2),
        ("shared uint second[4];", 1),
    ],
)
def test_only_a_resource_of_the_same_set_takes_a_slot(tmp_path, declaration, expected):
    source = STORE.replace("buffer uint* second;", declaration)
    path = tmp_path / "slots.cgl"
    path.write_text(source)
    code = crosstl.translate(path, backend="rust", format_output=False)
    slots = re.findall(r"descriptor_set = 0, binding = (\d+)\)\]\s+(\w+):", code)
    assert {name: int(slot) for slot, name in slots} == {
        "first": 0,
        "third": expected,
    }
    assert ")] second:" not in code


def test_a_helper_keeps_the_following_buffer_slot(tmp_path):
    path = tmp_path / "slots.cgl"
    path.write_text(
        STORE.replace(
            "void main()", "uint load(uint i) { return second[i]; } void main()"
        ).replace("first[i]", "load(i)")
    )
    code = crosstl.translate(path, backend="rust", format_output=False)
    assert "binding = 1)] second:" in code
    assert "binding = 2)] third:" in code
    assert "first:" not in code


def test_a_late_explicit_binding_is_reserved_before_automatic_slots(tmp_path):
    path = tmp_path / "slots.cgl"
    path.write_text(
        STORE.replace("void main()", "buffer uint* other @binding(0); void main()")
    )
    code = crosstl.translate(path, backend="rust", format_output=False)
    assert "binding = 1)] first:" in code
    assert "binding = 3)] third:" in code
    assert ")] second:" not in code
    assert ")] other:" not in code


def test_a_barrier_kernel_does_not_write_to_the_unused_input(tmp_path):
    source = """shader Probe {
        compute {
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
            buffer float* values;
            buffer uint* results;
            void main() {
                uint i = gl_GlobalInvocationID.x;
                memoryBarrier();
                results[i] = 0u;
            }
        }
    }"""
    result = kernel_values(
        tmp_path,
        source,
        "rust",
        [("f", [3.5, 0.25]), ("I", [91, 73])],
        1,
        suffix=".cgl",
    )
    assert result == [[3.5, 0.25], [0, 73]]
