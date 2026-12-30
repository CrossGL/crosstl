"""Independent readback checks for the word-preserving Rust Mat4 probes."""

from dataclasses import replace

import numpy as np
import pytest

from tools.coverage import execution, rust_matrices
from tools.coverage.model import Feature, Param, Result, Signature, Type

V3 = Type("float", (3,))
M4 = Type("float", (4, 4))
TRANSLATION = Feature(
    "rust",
    "function",
    "Mat4::from_translation",
    Signature(M4, (Param(V3),)),
    group="mat4",
    spelling="Mat4::from_translation",
)


def test_host_requires_the_original_mat4_operation_and_native_profile():
    r = Result(TRANSLATION, "output", "supported")
    assert rust_matrices.operation(r) == "from_translation"
    assert not rust_matrices.operation(replace(r, reference="hlsl"))
    for edit in (
        {"spelling": "Mat4::from_scale"},
        {"name": "Mat4::from_rotation_y", "spelling": "Mat4::from_rotation_y"},
        {"signature": Signature(M4, (Param(Type("float", (4,))),))},
        {"signature": Signature(Type("double", (4, 4)), (Param(V3),))},
        {"language": "slang"},
        {"category": "construct"},
        {"target": "sm_6_6"},
        {"group": "mat3"},
        {"stage": "fragment"},
    ):
        assert not rust_matrices.operation(
            replace(r, feature=replace(TRANSLATION, **edit))
        )


def test_translation_preserves_the_first_three_columns_and_all_input_bits():
    values = np.arange(32, dtype=np.float32) - 3
    values[3] = -0.0
    raw, method, active, _ = rust_matrices.reference(
        "from_translation", ("fin",), (values,), 2, 17, execution._UNWRITTEN
    )
    assert method == "Mat4::from_translation" and active == 32
    assert np.all(raw[32:] == execution._UNWRITTEN)
    for i, output in enumerate(raw[:32].reshape(2, 16)):
        expected = np.eye(4, dtype=np.float32)
        expected[:3, 3] = values[i : i + 3]
        np.testing.assert_array_equal(output, expected.flatten("F").view(np.uint32))
    for buffers, inputs, capacity in (
        (("uin",), (values,), 16),
        (("fin",), (values, values), 16),
        (("fin",), (values.view(np.uint32),), 16),
        (("fin",), (values[:3],), 16),
        (("fin",), (values.reshape(4, 8),), 16),
        (("fin",), (np.full_like(values, np.inf),), 16),
        (("fin",), (np.full_like(values, np.nan),), 16),
        (("fin",), (values,), 15),
    ):
        assert (
            rust_matrices.reference("from_translation", buffers, inputs, 2, capacity, 0)
            is None
        )


@pytest.mark.parametrize(
    "method",
    [
        "from_cols",
        "from_rows",
        "from_cols_array",
        "from_cols_array_2d",
        "from_rows_array",
        "from_cols_slice",
        "from_rows_slice",
        "transpose",
        "abs",
        "from_mat3",
        "from_mat3_translation",
        "from_scale",
        "from_diagonal",
    ],
)
def test_matrix_values_match_the_host_storage_order_and_argument_offsets(method):
    source = np.arange(18, dtype=np.float32) - 5
    raw, _, active, _ = rust_matrices.reference(method, ("fin",), (source,), 3, 16, 0)
    assert active == 48
    for lane, output in enumerate(raw.reshape(3, 16)):
        start = 0 if method.endswith("slice") else lane
        values = source[start : start + 16]
        expected = np.eye(4, dtype=np.float32)
        if method in ("from_mat3", "from_mat3_translation"):
            expected[:3, :3] = values[:9].reshape(3, 3, order="F")
            if method == "from_mat3_translation":
                expected[:3, 3] = values[9:12]
        elif method == "from_scale":
            expected[:3, :3] = np.diag(values[:3])
        elif method == "from_diagonal":
            expected = np.diag(values[:4])
        elif method == "abs":
            expected = abs(values.reshape(4, 4, order="F"))
        elif "rows" in method or method == "transpose":
            expected = values.reshape(4, 4)
        else:
            expected = values.reshape(4, 4, order="F")
        np.testing.assert_array_equal(output, expected.flatten("F").view(np.uint32))
