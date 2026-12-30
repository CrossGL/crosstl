"""Many short Metal bodies in one kernel, each with the values it leaves in ``o``."""

import re

import pytest

from tests.kernel_value_helpers import kernel_values

CASE_TARGETS = ("directx", "opengl", "vulkan", "wgsl")
_WIDTH = 4


def case_kernel(declarations, cases):
    """The kernel that runs the bodies of ``cases``, ``name: (body, values)``, each on its own four elements."""
    bodies = []
    for number, (name, (body, _values)) in enumerate(cases.items()):
        own = re.sub(
            r"\bo\[(\d+)\]", lambda index: f"o[{_WIDTH * number + int(index[1])}]", body
        )
        bodies.append(f"    // {name}\n    {{\n        {own}\n    }}\n")
    return (
        "#include <metal_stdlib>\nusing namespace metal;\n"
        f"{declarations}\n"
        f"kernel void run(device float* o [[buffer(0)]]) {{\n{''.join(bodies)}}}\n"
    )


def check_cases(tmp_path, target, declarations, cases):
    """Run ``cases`` in ``target``'s code and compare the elements each of them writes."""
    source = case_kernel(declarations, cases)
    buffers = [("f", [0.0] * (_WIDTH * len(cases)))]
    (written,) = kernel_values(tmp_path, source, target, buffers, 1)
    found = {
        name: list(written[_WIDTH * number :][: len(values)])
        for number, (name, (_body, values)) in enumerate(cases.items())
    }
    wanted = {
        name: pytest.approx([float(value) for value in values])
        for name, (_body, values) in cases.items()
    }
    assert found == wanted
