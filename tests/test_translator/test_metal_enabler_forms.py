"""The ways in which a Metal function template states the condition that selects it."""

import itertools

import pytest

from tests.kernel_value_helpers import kernel_values

FORMS = {
    "alias value": "template <typename T, metal::enable_if_t<{0}<T>, bool> = true>\nT",
    "alias type": "template <typename T, typename = metal::enable_if_t<{0}<T>>>\nT",
    "named type": (
        "template <typename T, typename Enabled = metal::enable_if_t<{0}<T>>>\nT"
    ),
    "member value": (
        "template <typename T, typename metal::enable_if<{0}<T>, int>::type = 0>\nT"
    ),
    "member type": (
        "template <typename T, typename = typename metal::enable_if<{0}<T>>::type>\nT"
    ),
    "result": "template <typename T>\ntypename metal::enable_if<{0}<T>, T>::type",
}


@pytest.mark.parametrize("target", ("vulkan", "directx"))
def test_overloads_with_any_two_forms_of_condition_are_told_apart(tmp_path, target):
    pairs = [
        pair
        for index, pair in enumerate(itertools.product(FORMS, FORMS))
        if index % 2 == (target == "directx")
    ]
    functions, statements, expected = [], [], []
    for index, (first, second) in enumerate(pairs):
        for form, trait, factor in (
            (first, "metal::is_floating_point_v", 10),
            (second, "metal::is_integral_v", 100),
        ):
            head = FORMS[form].format(trait)
            functions.append(f"{head} scaled{index}(T a) {{ return a * {factor}; }}")
        statements.append(
            f"out[{index}] = scaled{index}(in[0]) + float(scaled{index}(int(in[1])));"
        )
        expected.append(10.0 + 200.0)
    source = "\n".join(
        [
            "#include <metal_stdlib>",
            "using namespace metal;",
            *functions,
            "kernel void k(device float* out [[buffer(0)]], const device float* in [[buffer(1)]]) {",
            *statements,
            "}",
        ]
    )
    out, _ = kernel_values(
        tmp_path,
        source,
        target,
        [("f", [0.0] * len(expected)), ("f", [1.0, 2.0])],
        groups=1,
    )
    assert list(out) == expected
